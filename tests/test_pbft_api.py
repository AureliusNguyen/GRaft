"""The client port of a PBFT server takes a signed request over HTTP, answers with the signed reply of its replica, and reports the status of the replica."""

import http.client
import json
import random
import socket
import threading
import time

import pytest

from graft.pbft.api import PbftApi
from graft.pbft.client.client import Client
from graft.pbft.messages import Reply, Request
from graft.pbft.replica import Replica
from graft.pbft.server import PbftServer
from graft.signing import SignedMessage, Signer, Verifier, generate_private_key
from graft.store.in_memory import MemoryStore
from graft.transport.http_json.serde import deserialize, serialize
from graft.transport.memory import MemoryNetwork
from tests.pbft_fakes import FakePbftPersistence
from tests.pbft_samples import CLIENT_KEYS, CLIENT_PUBLIC_KEYS, IDS, KEYS, PUBLIC_KEYS, prepare, signed_request
from graft.raft.messages import RequestVote

HOST = "127.0.0.1"
STEP_SECONDS = 0.002
NEVER = 10**9
SET_X = {"op": "set", "key": "x", "value": [1, {"deep": None}]}
DEEP = []
for _ in range(200):
    DEEP = [DEEP]


def free_addresses():
    probes = [socket.socket() for _ in IDS]
    for probe in probes:
        probe.bind((HOST, 0))
    addresses = {replica_id: (HOST, probe.getsockname()[1]) for replica_id, probe in zip(IDS, probes)}
    for probe in probes:
        probe.close()
    return addresses


class Running:
    def __init__(self, timeout_seconds=5.0, stepping=IDS):
        self.network = MemoryNetwork(random.Random(0))
        self.servers = {
            replica_id: PbftServer(
                Replica(replica_id, KEYS[replica_id], PUBLIC_KEYS, CLIENT_PUBLIC_KEYS, view_change_timeout=NEVER),
                self.network.transport_for(replica_id),
                MemoryStore(),
                FakePbftPersistence(),
            )
            for replica_id in IDS
        }
        self.addresses = free_addresses()
        self.apis = {
            replica_id: PbftApi(server, replica_id, self.addresses, timeout_seconds=timeout_seconds) for replica_id, server in self.servers.items()
        }
        self.stepping_ids = stepping
        self.stepping = True
        self.thread = threading.Thread(target=self.step_forever, daemon=True)

    def step_forever(self):
        while self.stepping:
            self.network.advance()
            for replica_id in self.stepping_ids:
                self.servers[replica_id].step()
            time.sleep(STEP_SECONDS)

    def start(self):
        for api in self.apis.values():
            api.start()
        self.thread.start()
        return self

    def stop(self):
        self.stepping = False
        self.thread.join()
        stopping = [threading.Thread(target=api.stop) for api in self.apis.values()]
        for thread in stopping:
            thread.start()
        for thread in stopping:
            thread.join()

    def request(self, replica_id, method, path, body=None):
        connection = http.client.HTTPConnection(HOST, self.addresses[replica_id][1], timeout=10)
        connection.request(method, path, body=body)
        response = connection.getresponse()
        text = response.read().decode()
        connection.close()
        return response.status, text

    def post(self, replica_id, signed):
        self.servers[replica_id].submit(signed).cancel()
        return self.request(replica_id, "POST", "/request", serialize(signed))

    def last_applied(self):
        return {replica_id: server.store.last_applied for replica_id, server in self.servers.items()}

    def wait_until(self, condition):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if condition():
                return
            time.sleep(0.01)
        pytest.fail("the servers did not get there in time")


@pytest.fixture
def started():
    running = []

    def start(**options):
        instance = Running(**options).start()
        running.append(instance)
        return instance

    yield start
    for instance in running:
        instance.stop()


@pytest.fixture
def cluster(started):
    return started()


def refusal(text, error):
    return json.loads(text) == {"ok": False, "error": error}


@pytest.mark.parametrize("replica_id", IDS)
def test_a_signed_request_is_answered_with_the_signed_reply_of_the_replica_that_was_asked(cluster, replica_id):
    signed = signed_request(SET_X, 5, "c1")
    status, text = cluster.post(replica_id, signed)
    assert status == 200
    reply = deserialize(text)
    assert isinstance(reply, SignedMessage) and Verifier(PUBLIC_KEYS).verify(reply)
    assert reply.message == Reply(sender=replica_id, view=0, timestamp=5, client="c1", result=MemoryStore().apply(1, SET_X))


def test_the_answer_is_the_reply_in_the_form_the_replicas_send_each_other(cluster):
    status, text = cluster.post("b", signed_request(SET_X, 5, "c1"))
    reply = deserialize(text)
    assert json.loads(text) == json.loads(serialize(reply))
    assert set(json.loads(text)) == {"type", "message", "signature"}
    assert json.loads(text)["type"] == "Reply"


def test_a_request_given_to_one_replica_is_executed_by_all_of_them(cluster):
    assert cluster.post("c", signed_request(SET_X, 1, "c2"))[0] == 200
    cluster.wait_until(lambda: cluster.last_applied() == {"a": 1, "b": 1, "c": 1, "d": 1})
    assert all(server.store.snapshot() == {"x": [1, {"deep": None}]} for server in cluster.servers.values())


def test_a_client_that_asks_two_replicas_can_accept_the_result(cluster):
    client = Client("c1", CLIENT_KEYS["c1"], PUBLIC_KEYS)
    signed = client.request(SET_X)
    for replica_id in ("d", "b"):
        status, text = cluster.post(replica_id, signed)
        assert status == 200
        client.handle_reply(deserialize(text))
    assert client.accepted_result() == MemoryStore().apply(1, SET_X)


def test_the_same_request_again_gets_the_same_reply_and_is_not_executed_again(cluster):
    signed = signed_request(SET_X, 5, "c1")
    first = cluster.post("a", signed)
    cluster.wait_until(lambda: set(cluster.last_applied().values()) == {1})
    for replica_id in IDS:
        status, text = cluster.post(replica_id, signed)
        assert status == 200
        assert deserialize(text).message == Reply(sender=replica_id, view=0, timestamp=5, client="c1", result=deserialize(first[1]).message.result)
    time.sleep(0.1)
    assert set(cluster.last_applied().values()) == {1}


def test_later_requests_of_one_client_are_executed_in_turn(cluster):
    assert cluster.post("a", signed_request(SET_X, 5, "c1"))[0] == 200
    status, text = cluster.post("b", signed_request({"op": "get", "key": "x"}, 6, "c1"))
    assert status == 200
    assert deserialize(text).message.result == {"ok": True, "value": [1, {"deep": None}]}
    assert deserialize(text).message.timestamp == 6


def test_a_request_older_than_the_latest_of_its_client_is_refused(cluster):
    assert cluster.post("a", signed_request(SET_X, 5, "c1"))[0] == 200
    status, text = cluster.post("a", signed_request({"op": "delete", "key": "x"}, 4, "c1"))
    assert status == 403 and refusal(text, "refused")
    assert cluster.servers["a"].store.snapshot() == {"x": [1, {"deep": None}]}


def signed_by_a_stranger():
    return Signer("c1", generate_private_key()).sign(Request(operation=SET_X, timestamp=1, client="c1"))


def by_an_unknown_client():
    return Signer("nobody", generate_private_key()).sign(Request(operation=SET_X, timestamp=1, client="nobody"))


def with_a_changed_operation():
    signed = signed_request(SET_X, 1, "c1")
    return SignedMessage(Request(operation={"op": "delete", "key": "x"}, timestamp=1, client="c1"), signed.signature)


@pytest.mark.parametrize("forge", [signed_by_a_stranger, by_an_unknown_client, with_a_changed_operation])
@pytest.mark.parametrize("replica_id", ["a", "c"])
def test_a_request_that_no_known_client_signed_is_refused_and_not_executed(cluster, replica_id, forge):
    status, text = cluster.post(replica_id, forge())
    assert status == 403 and refusal(text, "refused")
    assert cluster.post(replica_id, signed_request(SET_X, 9, "c3"))[0] == 200
    cluster.wait_until(lambda: set(cluster.last_applied().values()) == {1})
    assert all(server.latest_replies.keys() == {"c3"} for server in cluster.servers.values())


BAD_BODIES = {
    "nothing": "",
    "not_json": "set x",
    "half_json": '{"type": "Request"',
    "a_list": "[]",
    "a_request_without_a_signature": json.dumps({"type": "Request", "message": {"operation": SET_X, "timestamp": 1, "client": "c1"}}),
    "a_bare_request": json.dumps({"operation": SET_X, "timestamp": 1, "client": "c1"}),
    "a_signed_prepare": serialize(prepare("b")),
    "a_reply": serialize(Signer("b", KEYS["b"]).sign(Reply(sender="b", view=0, timestamp=1, client="c1", result=None))),
    "a_raft_message": serialize(RequestVote(sender="a", receiver="b", term=1, last_log_index=0, last_log_term=0)),
    "a_request_with_an_extra_part": json.dumps({**json.loads(serialize(signed_request(SET_X, 1, "c1"))), "extra": 1}),
    "too_deep": json.dumps({"type": "Request", "message": {"operation": DEEP, "timestamp": 1, "client": "c1"}, "signature": "00"}),
}


@pytest.mark.parametrize("name", BAD_BODIES)
def test_a_body_that_is_not_a_signed_request_is_refused_and_nothing_is_submitted(cluster, name):
    status, text = cluster.request("a", "POST", "/request", BAD_BODIES[name])
    assert status == 400 and refusal(text, "the body must be a signed request")
    time.sleep(0.05)
    assert set(cluster.last_applied().values()) == {0}
    assert cluster.servers["a"].pending == [] and cluster.servers["a"].replica.sequence_number == 0


@pytest.mark.parametrize(
    "method, path",
    [("GET", "/request"), ("PUT", "/request"), ("DELETE", "/request"), ("POST", "/"), ("POST", "/request/"), ("POST", "/requests"), ("POST", "/status"), ("GET", "/kv/x"), ("PUT", "/kv/x"), ("PUT", "/members/e"), ("GET", "/")],
)
def test_any_other_path_or_method_is_not_found(cluster, method, path):
    status, text = cluster.request("a", method, path, serialize(signed_request(SET_X, 1, "c1")))
    assert status == 404 and refusal(text, "not_found")
    time.sleep(0.05)
    assert set(cluster.last_applied().values()) == {0}


def test_the_status_of_a_new_server_names_its_replica_the_view_and_the_primary(cluster):
    for replica_id in IDS:
        assert cluster.servers[replica_id].status == {
            "replica_id": replica_id,
            "view": 0,
            "primary": "a",
            "low_watermark": 0,
            "commit_index": 0,
            "last_applied": 0,
        }


def test_the_status_follows_the_replica_and_the_store(cluster):
    for timestamp in (1, 2, 3):
        assert cluster.post("a", signed_request(SET_X, timestamp, "c1"))[0] == 200
    cluster.wait_until(lambda: set(cluster.last_applied().values()) == {3})
    assert cluster.servers["d"].status == {"replica_id": "d", "view": 0, "primary": "a", "low_watermark": 0, "commit_index": 3, "last_applied": 3}


def test_the_status_reports_the_view_and_primary_of_the_replica_and_its_low_water_mark():
    replica = Replica("c", KEYS["c"], PUBLIC_KEYS, CLIENT_PUBLIC_KEYS)
    server = PbftServer(replica, MemoryNetwork(random.Random(0)).transport_for("c"), MemoryStore(), FakePbftPersistence())
    replica.view = 6
    replica.low_watermark = 100
    replica.commit_index = 140
    assert server.status == {"replica_id": "c", "view": 6, "primary": "c", "low_watermark": 100, "commit_index": 140, "last_applied": 0}
    replica.view = 7
    assert server.status["primary"] == "d"


@pytest.mark.parametrize("replica_id", IDS)
def test_the_status_is_served_over_http(cluster, replica_id):
    assert cluster.post("a", signed_request(SET_X, 1, "c1"))[0] == 200
    cluster.wait_until(lambda: set(cluster.last_applied().values()) == {1})
    status, text = cluster.request(replica_id, "GET", "/status")
    assert status == 200
    assert json.loads(text) == cluster.servers[replica_id].status
    assert json.loads(text)["replica_id"] == replica_id and json.loads(text)["last_applied"] == 1


def test_a_request_that_is_not_executed_in_time_is_answered_with_a_timeout_and_forgotten(started):
    alone = started(timeout_seconds=0.3, stepping=("a",))
    began = time.monotonic()
    status, text = alone.post("a", signed_request(SET_X, 1, "c1"))
    assert status == 504 and refusal(text, "timeout")
    assert 0.25 <= time.monotonic() - began < 3
    alone.wait_until(lambda: alone.servers["a"].pending == [])
    assert alone.last_applied()["a"] == 0


def test_requests_of_several_clients_at_once_are_all_answered(cluster):
    answers = {}

    def ask(client_id, replica_id):
        answers[client_id] = cluster.post(replica_id, signed_request({"op": "set", "key": client_id, "value": client_id}, 1, client_id))

    threads = [threading.Thread(target=ask, args=pair) for pair in zip(("c0", "c1", "c2", "c3"), IDS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert {client_id: status for client_id, (status, _) in answers.items()} == {"c0": 200, "c1": 200, "c2": 200, "c3": 200}
    assert {client_id: deserialize(text).message.client for client_id, (_, text) in answers.items()} == {client_id: client_id for client_id in answers}
    cluster.wait_until(lambda: all(len(server.store.snapshot()) == 4 for server in cluster.servers.values()))
    assert cluster.servers["b"].store.snapshot() == {"c0": "c0", "c1": "c1", "c2": "c2", "c3": "c3"}
