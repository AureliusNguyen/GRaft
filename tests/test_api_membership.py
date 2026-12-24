"""The HTTP API adds a member with PUT /members/<id> and removes one with DELETE /members/<id>."""

import http.client
import json
import socket
from concurrent.futures import Future

import pytest

from graft.raft.api import RaftApi

HOST = "127.0.0.1"


class FakeServer:
    def __init__(self):
        self.status = {"node_id": "a", "members": ["a", "b", "c"]}
        self.asked = []
        self.answer = {"ok": True, "members": ["a", "b", "c", "d"]}

    def answered(self):
        future = Future()
        if self.answer is not None:
            future.set_result(self.answer)
        return future

    def add_member(self, node_id):
        self.asked.append(("add", node_id))
        return self.answered()

    def remove_member(self, node_id):
        self.asked.append(("remove", node_id))
        return self.answered()

    def submit(self, command):
        self.asked.append(("submit", command))
        return self.answered()

    def read(self, command):
        self.asked.append(("read", command))
        return self.answered()


def free_addresses():
    probes = [socket.socket() for _ in range(2)]
    for probe in probes:
        probe.bind((HOST, 0))
    addresses = {node_id: (HOST, probe.getsockname()[1]) for node_id, probe in zip(("a", "b"), probes)}
    for probe in probes:
        probe.close()
    return addresses


@pytest.fixture
def api():
    server = FakeServer()
    addresses = free_addresses()
    running = RaftApi(server, "a", addresses, timeout_seconds=0.3)
    running.start()

    def request(method, path, body=None):
        connection = http.client.HTTPConnection(HOST, addresses["a"][1], timeout=5)
        connection.request(method, path, body=body)
        response = connection.getresponse()
        text = response.read().decode()
        connection.close()
        return response.status, json.loads(text), dict(response.getheaders())

    request.server = server
    request.addresses = addresses
    yield request
    running.stop()


def test_put_adds_a_member_and_answers_with_the_new_members(api):
    status, body, _ = api("PUT", "/members/d")
    assert (status, body) == (200, {"ok": True, "members": ["a", "b", "c", "d"]})
    assert api.server.asked == [("add", "d")]


def test_delete_removes_a_member(api):
    api.server.answer = {"ok": True, "members": ["a", "b"]}
    status, body, _ = api("DELETE", "/members/c")
    assert (status, body) == (200, {"ok": True, "members": ["a", "b"]})
    assert api.server.asked == [("remove", "c")]


def test_a_node_id_in_the_path_is_decoded(api):
    api("PUT", "/members/node%2D4")
    assert api.server.asked == [("add", "node-4")]


def test_a_node_that_is_not_the_leader_sends_the_client_to_the_leader(api):
    api.server.answer = {"ok": False, "error": "not_leader", "leader": "b"}
    status, body, headers = api("PUT", "/members/d")
    host, port = api.addresses["b"]
    assert status == 307
    assert headers["Location"] == f"http://{host}:{port}/members/d"
    assert body["error"] == "not_leader"


def test_a_node_that_knows_no_leader_answers_with_503(api):
    api.server.answer = {"ok": False, "error": "not_leader", "leader": None}
    status, body, headers = api("DELETE", "/members/c")
    assert status == 503 and "Location" not in headers


def test_a_refused_change_answers_with_409_and_the_reason(api):
    api.server.answer = {"ok": False, "error": "configuration_refused", "leader": "a", "reason": "Another change is not committed yet"}
    status, body, _ = api("PUT", "/members/e")
    assert status == 409
    assert body == api.server.answer


def test_a_change_that_was_lost_answers_with_503(api):
    api.server.answer = {"ok": False, "error": "not_committed", "leader": "b"}
    assert api("PUT", "/members/d")[0] == 503


def test_a_change_that_is_not_committed_in_time_answers_with_a_timeout(api):
    api.server.answer = None
    status, body, _ = api("PUT", "/members/d")
    assert (status, body) == (504, {"ok": False, "error": "timeout"})


@pytest.mark.parametrize(
    "method, path",
    [("GET", "/members/d"), ("POST", "/members/d"), ("PUT", "/members"), ("PUT", "/members/"), ("PUT", "/members/d/e"), ("DELETE", "/member/d")],
)
def test_other_methods_and_paths_are_not_found_and_change_nothing(api, method, path):
    status, body, _ = api(method, path)
    assert status == 404
    assert api.server.asked == []


def test_the_key_value_paths_still_work_next_to_the_member_paths(api):
    api.server.answer = {"ok": True, "value": 1}
    assert api("PUT", "/kv/members", "1")[0] == 200
    assert api("GET", "/kv/members")[0] == 200
    assert api.server.asked == [("submit", {"op": "set", "key": "members", "value": 1}), ("read", {"op": "get", "key": "members"})]


def test_the_status_shows_the_members(api):
    status, body, _ = api("GET", "/status")
    assert status == 200 and body["members"] == ["a", "b", "c"]
