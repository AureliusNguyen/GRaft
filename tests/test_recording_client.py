"""A recording client tries one operation on node after node and records it once, with an answer or without."""

import socket
import time

import pytest

from graft.fault_injection.client import RecordingClient
from graft.linearizability.history import History
from tests.fake_nodes import FakeNode

GET = {"op": "get", "key": "x"}
SET = {"op": "set", "key": "x", "value": {"n": [1, None]}}
DELETE = {"op": "delete", "key": "x"}
DONE = {"ok": True, "value": "done"}


@pytest.fixture
def start():
    nodes = []

    def start_node(answer):
        nodes.append(FakeNode(answer))
        return nodes[-1]

    yield start_node
    for node in nodes:
        node.close()


def accept(*request):
    return 200, DONE


def refuse_with(status, answer=None):
    return lambda *request: (status, answer or {"ok": False, "error": "no"})


def hang(*request):
    time.sleep(1.5)
    return 200, {"ok": True, "value": "late"}


def client_of(*addresses, **settings):
    history = History()
    settings = {"attempt_seconds": 0.3, "operation_seconds": 5.0, **settings}
    return RecordingClient("c1", addresses, history, **settings), history


@pytest.mark.parametrize(
    ("command", "method", "body"),
    [(GET, "GET", ""), (SET, "PUT", '{"n": [1, null]}'), (DELETE, "DELETE", "")],
)
def test_a_command_becomes_one_request(start, command, method, body):
    node = start(accept)
    client, history = client_of(node.address)
    assert client.invoke(command) == DONE
    [request] = node.requests
    assert request[:3] == (method, "/kv/x", body)
    [operation] = history.operations()
    assert (operation.client_id, operation.command, operation.result) == ("c1", command, DONE)
    assert operation.returned_at > operation.invoked_at


def test_a_key_with_special_characters_stays_one_key(start):
    node = start(accept)
    client, _ = client_of(node.address)
    client.invoke({"op": "get", "key": "a/b c?d"})
    assert node.requests[0][1] == "/kv/a%2Fb%20c%3Fd"


@pytest.mark.parametrize("status", [307, 409, 500, 503, 504])
def test_a_refusal_is_not_an_answer_and_the_next_node_is_tried(start, status):
    first, second = start(refuse_with(status)), start(accept)
    client, history = client_of(first.address, second.address)
    assert client.invoke(SET) == DONE
    assert len(first.requests) == len(second.requests) == 1
    [operation] = history.operations()
    assert operation.result == DONE


@pytest.mark.parametrize("payload", [b"", b"{", b"\xff"])
def test_an_unreadable_answer_is_not_an_answer(start, payload):
    first, second = start(lambda *request: (200, payload)), start(accept)
    client, _ = client_of(first.address, second.address)
    assert client.invoke(GET) == DONE


def test_a_node_that_is_down_is_skipped(start):
    spare = socket.create_server(("127.0.0.1", 0))
    down = spare.getsockname()
    spare.close()
    client, _ = client_of(down, start(accept).address)
    assert client.invoke(GET) == DONE


def test_a_node_that_hangs_is_given_up_after_one_attempt(start):
    client, history = client_of(start(hang).address, start(accept).address)
    started = time.monotonic()
    assert client.invoke(SET) == DONE
    assert 0.25 < time.monotonic() - started < 1.2
    assert history.operations()[0].result == DONE


def test_every_try_of_one_operation_carries_the_same_request_id_and_the_next_operation_a_new_one(start):
    first, second = start(refuse_with(504)), start(refuse_with(503))
    third = start(accept)
    client, _ = client_of(first.address, second.address, third.address)
    client.invoke(SET)
    client.invoke(SET)
    ids = [[request[3] for request in node.requests] for node in (first, second, third)]
    assert ids[0] == ids[1] == ids[2]
    assert len(set(ids[0])) == 2
    assert all(ids[0])


def test_the_first_node_is_tried_first_for_every_operation(start):
    first, second = start(refuse_with(307)), start(accept)
    client, _ = client_of(first.address, second.address)
    for _ in range(3):
        client.invoke(GET)
    assert len(first.requests) == 3


def test_the_nodes_are_tried_again_from_the_start_until_one_answers(start):
    tries = []

    def third_time_lucky(*request):
        tries.append(request)
        return accept() if len(tries) == 3 else (503, {"ok": False})

    first, second = start(third_time_lucky), start(refuse_with(503))
    client, _ = client_of(first.address, second.address)
    assert client.invoke(SET) == DONE
    assert len(second.requests) == 2


def test_an_operation_nobody_answers_stays_without_an_answer(start):
    client, history = client_of(start(refuse_with(503)).address, operation_seconds=0.4)
    started = time.monotonic()
    assert client.invoke(SET) is None
    assert 0.35 < time.monotonic() - started < 1.5
    [operation] = history.operations()
    assert operation.command == SET
    assert (operation.returned_at, operation.result) == (None, None)


def test_the_operation_is_recorded_before_the_request_is_sent(start):
    seen = []
    history = History()

    def look(*request):
        seen.append(len(history.operations()))
        return accept()

    RecordingClient("c1", [start(look).address], history).invoke(GET)
    assert seen == [1]
