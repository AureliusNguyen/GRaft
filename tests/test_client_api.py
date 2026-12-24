"""The client interface turns HTTP requests into commands and HTTP answers, including redirects to the leader."""

import http.client
import json
import random
import socket
import threading
import time

import pytest

from graft.api import MAX_BODY_BYTES
from graft.raft.api import MAX_NESTING_DEPTH, MAX_REQUEST_ID_LENGTH, RaftApi
from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.server import RaftServer
from graft.store.in_memory import MemoryStore
from graft.transport.base import Transport
from tests.fakes import FakePersistence

HOST = "127.0.0.1"
STEP_SECONDS = 0.002
NEVER = 10**9


class SilentTransport(Transport):
    def send_to(self, receiver, message):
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
        Settings(
            node_id="a",
            peers=list(peers),
            election_timeout=NEVER,
            heartbeat_interval=3,
        ),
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
        self.server = RaftServer(node, SilentTransport(), MemoryStore(), FakePersistence())
        self.addresses = free_addresses()
        self.port = self.addresses["a"][1]
        self.api = RaftApi(self.server, "a", self.addresses, timeout_seconds=timeout_seconds)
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

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection(HOST, self.port, timeout=10)
        connection.request(method, path, body=body, headers=headers or {})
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


def assert_nothing_was_proposed(leader):
    assert leader.server.node.log.entries_from(1) == [LogEntry(1, None)]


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
    assert_nothing_was_proposed(leader)


@pytest.mark.parametrize(
    "method, path",
    [("GET", "/"), ("GET", "/kv"), ("GET", "/kv/"), ("PUT", "/kv/"), ("GET", "/other/x"),
     ("POST", "/kv/x"), ("DELETE", "/status"), ("GET", "/kv/x/y")],
)
def test_unknown_paths_and_methods_are_refused(leader, method, path):
    status, answer, _ = leader.request(method, path, "1")
    assert status in (404, 405)
    assert answer["ok"] is False
    assert_nothing_was_proposed(leader)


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
        "last_index": 3,
        "commit_index": 3,
        "members": ["a"],
        "last_applied": 3,
        "health": "ok",
        "failure": None,
    }


def test_status_does_not_go_through_the_log(leader):
    for _ in range(5):
        leader.request("GET", "/status")
    assert_nothing_was_proposed(leader)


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
    assert body["last_index"] == 2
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
    again = RaftApi(first.server, "a", first.addresses)
    again.start()
    again.stop()


def raw_request(port, method, path, headers, body=b""):
    head = f"{method} {path} HTTP/1.1\r\nHost: {HOST}\r\n" + "".join(f"{name}: {value}\r\n" for name, value in headers)
    with socket.create_connection((HOST, port), timeout=3) as connection:
        connection.sendall(head.encode() + b"\r\n" + body)
        received = b""
        while chunk := connection.recv(65536):
            received += chunk
    top, _, payload = received.partition(b"\r\n\r\n")
    return int(top.split()[1]), json.loads(payload)


def nested(depth, innermost=1, wrap=lambda value: [value]):
    value = innermost
    for _ in range(depth):
        value = wrap(value)
    return value


def assert_refused_and_still_working(leader, status, answer, expected_status):
    assert status == expected_status
    assert answer["ok"] is False and isinstance(answer["error"], str)
    assert_nothing_was_proposed(leader)
    assert leader.server.store.snapshot() == {}
    assert leader.request("GET", "/status")[0] == 200
    assert leader.put("after", "fine")[:2] == (200, {"ok": True, "value": "fine"})


def test_the_limits_are_sensible():
    assert 1_000 <= MAX_BODY_BYTES <= 10_000_000
    assert 4 <= MAX_NESTING_DEPTH <= 100


def test_a_body_exactly_at_the_size_limit_is_accepted(leader):
    value = "a" * (MAX_BODY_BYTES - 2)
    status, body, _ = leader.put("big", value)
    assert status == 200
    assert leader.server.store.snapshot() == {"big": value}


@pytest.mark.parametrize("declared", [MAX_BODY_BYTES + 1, 10 * MAX_BODY_BYTES, 10**15])
@pytest.mark.parametrize("method", ["PUT", "GET", "DELETE"])
def test_a_body_declared_larger_than_the_limit_is_refused_without_reading_it(leader, method, declared):
    began = time.monotonic()
    status, answer = raw_request(leader.port, method, "/kv/x", [("Content-Length", declared)])
    assert time.monotonic() - began < 2.0
    assert_refused_and_still_working(leader, status, answer, 413)


@pytest.mark.parametrize("declared", ["abc", "-1", "-999999", "1.5", ""])
def test_a_body_length_that_is_not_a_whole_number_is_refused(leader, declared):
    began = time.monotonic()
    status, answer = raw_request(leader.port, "PUT", "/kv/x", [("Content-Length", declared)], b"1")
    assert time.monotonic() - began < 2.0
    assert_refused_and_still_working(leader, status, answer, 400)


@pytest.mark.parametrize("body", [b'"\xff\xfe"', b"\x80", b'{"a": "\xc3\x28"}'])
def test_a_body_that_is_not_text_is_refused(leader, body):
    status, answer = raw_request(leader.port, "PUT", "/kv/x", [("Content-Length", len(body))], body)
    assert_refused_and_still_working(leader, status, answer, 400)


@pytest.mark.parametrize(
    "body", ["NaN", "Infinity", "-Infinity", "[1, NaN]", '{"a": Infinity}', '{"a": [{"b": -Infinity}]}', "1e999", "[-1e999]", '{"a": 1.5e400}']
)
def test_a_number_that_is_not_a_real_number_is_refused(leader, body):
    status, answer, _ = leader.request("PUT", "/kv/x", body)
    assert_refused_and_still_working(leader, status, answer, 400)


@pytest.mark.parametrize(
    "value",
    [
        nested(MAX_NESTING_DEPTH),
        nested(MAX_NESTING_DEPTH, wrap=lambda value: {"k": value}),
        nested(MAX_NESTING_DEPTH - 1, innermost=[]),
        nested(MAX_NESTING_DEPTH - 1, innermost={}),
        nested(MAX_NESTING_DEPTH // 2, wrap=lambda value: {"k": [value]}),
        [nested(MAX_NESTING_DEPTH - 1), nested(3), "flat"],
        list(range(5000)),
        {f"key{number}": [number] for number in range(2000)},
    ],
)
def test_a_value_nested_up_to_the_limit_is_accepted(leader, value):
    status, body, _ = leader.put("x", value)
    assert status == 200
    assert leader.server.store.snapshot() == {"x": value}


@pytest.mark.parametrize(
    "value",
    [
        nested(MAX_NESTING_DEPTH + 1),
        nested(MAX_NESTING_DEPTH + 1, wrap=lambda value: {"k": value}),
        nested(MAX_NESTING_DEPTH, innermost=[]),
        nested(MAX_NESTING_DEPTH, innermost={}),
        nested(MAX_NESTING_DEPTH // 2 + 1, wrap=lambda value: {"k": [value]}),
        [1, 2, nested(MAX_NESTING_DEPTH)],
        {"shallow": 1, "deep": nested(MAX_NESTING_DEPTH)},
        nested(500),
    ],
)
def test_a_value_nested_deeper_than_the_limit_is_refused(leader, value):
    status, answer, _ = leader.request("PUT", "/kv/x", json.dumps(value))
    assert_refused_and_still_working(leader, status, answer, 400)


@pytest.mark.parametrize("opening, closing", [("[", "]"), ('{"k":', "}")])
def test_a_value_nested_far_too_deep_to_parse_is_refused(leader, opening, closing):
    body = opening * 50_000 + "1" + closing * 50_000
    assert len(body) <= MAX_BODY_BYTES
    status, answer, _ = leader.request("PUT", "/kv/x", body)
    assert_refused_and_still_working(leader, status, answer, 400)


class FailingPersistence(FakePersistence):
    def save(self, *arguments):
        raise OSError("disk full")


def test_a_node_that_needs_repair_still_answers_status(started):
    node = make_node(peers=())
    node.start_election()
    broken = started(node)
    broken.server.persistence.__class__ = FailingPersistence
    status, answer, _ = broken.put("x", "1")
    assert status == 503
    assert answer["ok"] is False and answer["error"] == "repair_required"

    status, body, _ = broken.request("GET", "/status")
    assert status == 200
    assert body["health"] == "repair_required"
    assert body["failure"] == "OSError: disk full"
    assert body["node_id"] == "a"


@pytest.mark.parametrize("method", ["GET", "PUT", "DELETE"])
def test_a_node_that_needs_repair_refuses_every_request_at_once(started, method):
    node = make_node(peers=())
    node.start_election()
    broken = started(node, timeout_seconds=5.0)
    broken.server.persistence.__class__ = FailingPersistence
    broken.put("x", "1")
    began = time.monotonic()
    status, answer, headers = broken.request(method, "/kv/x", "1")
    assert time.monotonic() - began < 1.0
    assert status == 503
    assert answer["ok"] is False and answer["error"] == "repair_required"
    assert "Location" not in headers


def test_a_healthy_node_says_so_in_its_status(leader):
    _, body, _ = leader.request("GET", "/status")
    assert body["health"] == "ok"
    assert body["failure"] is None


def commands_in_the_log(running):
    return [entry.command for entry in running.server.node.log.entries_from(1) if entry.command is not None]


def put_with_id(running, key, value, request_id, header="Request-Id"):
    status, body, _ = running.request("PUT", f"/kv/{key}", json.dumps(value), {header: request_id})
    return status, body


def delete_with_id(running, key, request_id):
    status, body, _ = running.request("DELETE", f"/kv/{key}", None, {"Request-Id": request_id})
    return status, body


def test_the_longest_request_id_is_sensible():
    assert 36 <= MAX_REQUEST_ID_LENGTH <= 1000


def test_a_request_id_travels_with_the_command_into_the_log(leader):
    assert put_with_id(leader, "x", "1", "7f3a-put") == (200, {"ok": True, "value": "1"})
    assert delete_with_id(leader, "x", "7f3a-delete") == (200, {"ok": True, "value": "1"})
    assert commands_in_the_log(leader) == [
        {"op": "set", "key": "x", "value": "1", "request_id": "7f3a-put"},
        {"op": "delete", "key": "x", "request_id": "7f3a-delete"},
    ]


def test_a_write_without_a_request_id_carries_none(leader):
    leader.put("x", "1")
    leader.request("DELETE", "/kv/x")
    assert commands_in_the_log(leader) == [
        {"op": "set", "key": "x", "value": "1"},
        {"op": "delete", "key": "x"},
    ]


def test_the_header_name_is_not_case_sensitive(leader):
    put_with_id(leader, "x", "1", "abc", header="request-id")
    put_with_id(leader, "y", "2", "def", header="REQUEST-ID")
    assert [command["request_id"] for command in commands_in_the_log(leader)] == ["abc", "def"]


def test_a_read_ignores_the_request_id(leader):
    leader.put("x", "1")
    status, body, _ = leader.request("GET", "/kv/x", None, {"Request-Id": "abc"})
    assert (status, body) == (200, {"ok": True, "value": "1"})
    assert commands_in_the_log(leader) == [{"op": "set", "key": "x", "value": "1"}]


def test_a_retried_write_gets_the_first_answer_and_does_not_undo_a_later_write(leader):
    assert put_with_id(leader, "x", "mine", "retry-1") == (200, {"ok": True, "value": "mine"})
    assert leader.put("x", "someone else")[0] == 200
    assert put_with_id(leader, "x", "mine", "retry-1") == (200, {"ok": True, "value": "mine"})
    assert leader.request("GET", "/kv/x")[1] == {"ok": True, "value": "someone else"}
    assert len(commands_in_the_log(leader)) == 3


def test_a_retried_delete_reports_the_value_it_removed_the_first_time(leader):
    leader.put("x", "old")
    assert delete_with_id(leader, "x", "retry-2") == (200, {"ok": True, "value": "old"})
    leader.put("x", "new")
    assert delete_with_id(leader, "x", "retry-2") == (200, {"ok": True, "value": "old"})
    assert leader.server.store.snapshot() == {"x": "new"}


def test_many_retries_of_one_write_apply_it_once(leader):
    leader.put("x", "before")
    answers, lock = [], threading.Lock()

    def client():
        answer = put_with_id(leader, "x", "after", "same-id")
        with lock:
            answers.append(answer)

    threads = [threading.Thread(target=client) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert answers == [(200, {"ok": True, "value": "after"})] * 20
    leader.put("x", "later")
    assert put_with_id(leader, "x", "after", "same-id") == (200, {"ok": True, "value": "after"})
    assert leader.server.store.snapshot() == {"x": "later"}


def test_a_request_id_of_the_greatest_length_is_accepted(leader):
    request_id = "r" * MAX_REQUEST_ID_LENGTH
    assert put_with_id(leader, "x", "1", request_id) == (200, {"ok": True, "value": "1"})
    assert commands_in_the_log(leader)[0]["request_id"] == request_id


@pytest.mark.parametrize("method", ["PUT", "DELETE"])
@pytest.mark.parametrize("request_id", ["", "r" * (MAX_REQUEST_ID_LENGTH + 1), "r" * 5000])
def test_a_request_id_that_is_empty_or_too_long_is_refused(leader, method, request_id):
    status, answer, _ = leader.request(method, "/kv/x", "1", {"Request-Id": request_id})
    assert status == 400
    assert answer["ok"] is False and isinstance(answer["error"], str)
    assert_nothing_was_proposed(leader)
    assert leader.put("x", "fine")[0] == 200


def test_a_read_adds_nothing_to_the_log(leader):
    leader.put("x", "1")
    before = leader.server.node.log.entries_from(1)
    for _ in range(5):
        assert leader.request("GET", "/kv/x")[:2] == (200, {"ok": True, "value": "1"})
        assert leader.request("GET", "/kv/missing")[:2] == (200, {"ok": True, "value": None})
    assert leader.server.node.log.entries_from(1) == before
    assert leader.server.status["last_index"] == len(before)


def test_a_read_sees_a_write_that_was_answered_before_it(leader):
    for number in range(20):
        assert leader.put("counter", number)[0] == 200
        assert leader.request("GET", "/kv/counter")[1] == {"ok": True, "value": number}
    assert leader.request("DELETE", "/kv/counter")[0] == 200
    assert leader.request("GET", "/kv/counter")[1] == {"ok": True, "value": None}


def test_a_read_on_a_follower_is_sent_to_the_leader(started):
    follower = started(follower_of("c"))
    status, body, headers = follower.request("GET", "/kv/x")
    assert status == 307
    assert body == {"ok": False, "error": "not_leader", "leader": "c"}
    assert headers["Location"].endswith("/kv/x")


def test_a_read_on_a_leader_that_cannot_reach_a_majority_times_out_instead_of_answering(started):
    node = make_node(peers=("b", "c"))
    become_leader(node)
    cut_off = started(node, timeout_seconds=0.3)
    status, body, _ = cut_off.request("GET", "/kv/x")
    assert status == 504
    assert body == {"ok": False, "error": "timeout"}


def test_the_client_port_can_listen_on_another_host_than_the_one_it_is_known_by():
    node = make_node(peers=())
    node.start_election()
    server = RaftServer(node, SilentTransport(), MemoryStore(), FakePersistence())
    addresses = free_addresses()
    port = addresses["a"][1]
    api = RaftApi(server, "a", {**addresses, "a": ("203.0.113.9", port)}, listen_host=HOST)
    api.start()
    try:
        connection = http.client.HTTPConnection(HOST, port, timeout=5)
        connection.request("GET", "/status")
        response = connection.getresponse()
        assert response.status == 200
        assert json.loads(response.read())["node_id"] == "a"
        connection.close()
    finally:
        api.stop()


def test_a_redirect_uses_the_address_the_leader_is_known_by_not_the_one_it_listens_on(started):
    follower = started(follower_of("c"))
    follower.api.addresses["c"] = ("leader.example", 4321)
    status, _, headers = follower.request("PUT", "/kv/x", "1")
    assert status == 307
    assert headers["Location"] == "http://leader.example:4321/kv/x"
