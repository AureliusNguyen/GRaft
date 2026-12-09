"""The client interface turns HTTP requests into commands and HTTP answers, including redirects to the leader."""

import http.client
import json
import random
import socket
import threading
import time

import pytest

from graft.api import ClientApi
from graft.messages import AppendEntries, RequestVoteResponse
from graft.node import RaftNode, Role
from graft.server import Server
from graft.store.in_memory import MemoryStore
from graft.transport.base import Transport
from tests.fakes import FakePersistence

HOST = "127.0.0.1"
STEP_SECONDS = 0.002
NEVER = 10**9


class SilentTransport(Transport):
    def send(self, message):
        pass

    def receive(self):
        return []


def free_addresses():
    probes = [socket.socket() for _ in range(3)]
    for probe in probes:
        probe.bind((HOST, 0))
    addresses = {node_id: (HOST, probe.getsockname()[1]) for node_id, probe in zip(("a", "b", "c"), probes)}
    for probe in probes:
        probe.close()
    return addresses


def make_node(peers):
    return RaftNode(
        node_id="a",
        peers=list(peers),
        election_timeout=NEVER,
        heartbeat_interval=3,
        rng=random.Random(0),
    )


def become_leader(node):
    node.start_election()
    for peer in node.peers:
        node.handle_request_vote_response(
            RequestVoteResponse(sender=peer, receiver="a", term=node.current_term, vote_granted=True)
        )
    assert node.role == Role.LEADER


class Running:
    def __init__(self, node, timeout_seconds=5.0):
        self.server = Server(node, SilentTransport(), MemoryStore(), FakePersistence())
        self.addresses = free_addresses()
        self.port = self.addresses["a"][1]
        self.api = ClientApi(self.server, "a", self.addresses, timeout_seconds=timeout_seconds)
        self.stepping = True
        self.thread = threading.Thread(target=self.step_forever, daemon=True)

    def step_forever(self):
        while self.stepping:
            self.server.step()
            time.sleep(STEP_SECONDS)

    def start(self):
        self.api.start()
        self.thread.start()
        return self

    def stop(self):
        self.stepping = False
        self.thread.join()
        self.api.stop()

    def request(self, method, path, body=None):
        connection = http.client.HTTPConnection(HOST, self.port, timeout=10)
        connection.request(method, path, body=body)
        response = connection.getresponse()
        text = response.read().decode()
        connection.close()
        return response.status, json.loads(text), dict(response.getheaders())

    def put(self, key, value):
        return self.request("PUT", f"/kv/{key}", json.dumps(value))


@pytest.fixture
def started():
    running = []

    def start(node, **options):
        instance = Running(node, **options).start()
        running.append(instance)
        return instance

    yield start
    for instance in running:
        instance.stop()


@pytest.fixture
def leader(started):
    node = make_node(peers=())
    node.start_election()
    assert node.role == Role.LEADER
    return started(node)


def follower_of(leader_id):
    node = make_node(peers=("b", "c"))
    if leader_id:
        node.handle_append_entries(
            AppendEntries(
                sender=leader_id, receiver="a", term=1, prev_log_index=0, prev_log_term=0,
                entries=(), leader_commit=0,
            )
        )
    return node


def test_put_stores_a_value(leader):
    status, body, _ = leader.put("x", "1")
    assert status == 200
    assert body == {"ok": True, "value": "1"}
    assert leader.server.store.snapshot() == {"x": "1"}


def test_get_returns_what_was_put(leader):
    leader.put("x", "1")
    status, body, _ = leader.request("GET", "/kv/x")
    assert status == 200
    assert body == {"ok": True, "value": "1"}


def test_get_of_a_missing_key_returns_null(leader):
    status, body, _ = leader.request("GET", "/kv/nope")
    assert status == 200
    assert body == {"ok": True, "value": None}


def test_delete_removes_a_key_and_returns_its_value(leader):
    leader.put("x", "1")
    status, body, _ = leader.request("DELETE", "/kv/x")
    assert status == 200
    assert body == {"ok": True, "value": "1"}
    assert leader.request("GET", "/kv/x")[1] == {"ok": True, "value": None}
    assert leader.server.store.snapshot() == {}


def test_put_overwrites(leader):
    leader.put("x", "1")
    leader.put("x", "2")
    assert leader.request("GET", "/kv/x")[1] == {"ok": True, "value": "2"}


@pytest.mark.parametrize("value", ["text", "", 7, 2.5, True, None, [1, "two"], {"nested": {"a": 1}}])
def test_any_json_value_can_be_stored(leader, value):
    assert leader.put("x", value)[1] == {"ok": True, "value": value}
    assert leader.request("GET", "/kv/x")[1] == {"ok": True, "value": value}


def test_keys_are_taken_from_the_path_and_decoded(leader):
    leader.put("user%20name", "ada")
    leader.put("a.b-c_d", "plain")
    assert leader.server.store.snapshot() == {"user name": "ada", "a.b-c_d": "plain"}


def test_answers_are_json(leader):
    _, _, headers = leader.put("x", "1")
    assert headers["Content-Type"].startswith("application/json")


@pytest.mark.parametrize("body", ["", "not json", "{", "'single quotes'"])
def test_put_with_a_body_that_is_not_json_is_refused(leader, body):
    status, answer, _ = leader.request("PUT", "/kv/x", body)
    assert status == 400
    assert answer["ok"] is False
    assert leader.server.store.snapshot() == {}
    assert leader.server.node.log.last_index == 0


@pytest.mark.parametrize(
    "method, path",
    [("GET", "/"), ("GET", "/kv"), ("GET", "/kv/"), ("PUT", "/kv/"), ("GET", "/other/x"),
     ("POST", "/kv/x"), ("DELETE", "/status"), ("GET", "/kv/x/y")],
)
def test_unknown_paths_and_methods_are_refused(leader, method, path):
    status, answer, _ = leader.request(method, path, "1")
    assert status in (404, 405)
    assert answer["ok"] is False
    assert leader.server.node.log.last_index == 0


def test_status_describes_the_node(leader):
    leader.put("x", "1")
    leader.put("y", "2")
    status, body, _ = leader.request("GET", "/status")
    assert status == 200
    assert body == {
        "node_id": "a",
        "role": "leader",
        "term": 1,
        "leader": "a",
        "last_index": 2,
        "commit_index": 2,
        "last_applied": 2,
    }


def test_status_does_not_go_through_the_log(leader):
    for _ in range(5):
        leader.request("GET", "/status")
    assert leader.server.node.log.last_index == 0


def test_a_follower_redirects_to_the_leader(started):
    follower = started(follower_of("c"))
    status, body, headers = follower.put("x", "1")
    host, port = follower.addresses["c"]
    assert status == 307
    assert headers["Location"] == f"http://{host}:{port}/kv/x"
    assert body == {"ok": False, "error": "not_leader", "leader": "c"}
    assert follower.server.node.log.last_index == 0


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_reads_and_deletes_are_redirected_too(started, method):
    follower = started(follower_of("b"))
    status, body, headers = follower.request(method, "/kv/some%20key")
    host, port = follower.addresses["b"]
    assert status == 307
    assert headers["Location"] == f"http://{host}:{port}/kv/some%20key"
    assert body["error"] == "not_leader"


def test_a_node_that_knows_no_leader_answers_unavailable(started):
    follower = started(follower_of(None))
    status, body, headers = follower.put("x", "1")
    assert status == 503
    assert body == {"ok": False, "error": "not_leader", "leader": None}
    assert "Location" not in headers


def test_status_works_on_a_follower(started):
    follower = started(follower_of("c"))
    status, body, _ = follower.request("GET", "/status")
    assert status == 200
    assert (body["role"], body["leader"], body["term"]) == ("follower", "c", 1)


def test_a_command_that_is_not_committed_in_time_answers_with_a_timeout(started):
    node = make_node(peers=("b", "c"))
    become_leader(node)
    waiting = started(node, timeout_seconds=0.3)
    began = time.monotonic()
    status, body, _ = waiting.put("x", "1")
    elapsed = time.monotonic() - began
    assert status == 504
    assert body == {"ok": False, "error": "timeout"}
    assert 0.25 <= elapsed < 3.0
    assert waiting.server.store.snapshot() == {}


def test_a_waiting_request_does_not_block_other_requests(started):
    node = make_node(peers=("b", "c"))
    become_leader(node)
    waiting = started(node, timeout_seconds=1.5)
    slow = threading.Thread(target=waiting.put, args=("x", "1"))
    slow.start()
    time.sleep(0.2)
    began = time.monotonic()
    status, body, _ = waiting.request("GET", "/status")
    assert status == 200
    assert time.monotonic() - began < 0.5
    assert body["last_index"] == 1
    slow.join()


def test_many_clients_at_once_each_get_their_own_answer(leader):
    answers, lock = {}, threading.Lock()

    def client(number):
        for round_number in range(10):
            key, value = f"key-{number}-{round_number}", f"value-{number}-{round_number}"
            status, body, _ = leader.put(key, value)
            with lock:
                answers[key] = (status, body, value)

    threads = [threading.Thread(target=client, args=(number,)) for number in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(answers) == 100
    for status, body, value in answers.values():
        assert status == 200
        assert body == {"ok": True, "value": value}
    assert leader.server.store.snapshot() == {key: value for key, (_, _, value) in answers.items()}


def test_stop_frees_the_port(started):
    node = make_node(peers=())
    node.start_election()
    first = Running(node).start()
    first.stop()
    with pytest.raises(OSError):
        first.request("GET", "/status")
    again = ClientApi(first.server, "a", first.addresses)
    again.start()
    again.stop()
