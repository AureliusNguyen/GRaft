"""The two PreVote messages survive both wire formats and both real transports unchanged."""

import json
import socket
import time

import pytest

from graft.raft.messages import PreVote, PreVoteResponse, RequestVote, RequestVoteResponse
from graft.transport.grpc_protobuf import raft_pb2
from graft.transport.grpc_protobuf.serde import from_envelope, to_envelope
from graft.transport.grpc_protobuf.transport import GrpcTransport
from graft.transport.http_json.serde import deserialize, serialize
from graft.transport.http_json.transport import HttpJsonTransport

HOST = "127.0.0.1"
WAIT = 5.0
MESSAGES = [
    PreVote(sender="a", receiver="b", term=4, last_log_index=7, last_log_term=3),
    PreVote(sender="a", receiver="b", term=1, last_log_index=0, last_log_term=0),
    PreVoteResponse(sender="b", receiver="a", term=4, vote_granted=True),
    PreVoteResponse(sender="b", receiver="a", term=9, vote_granted=False),
]


@pytest.mark.parametrize("message", MESSAGES)
def test_json_gives_back_the_same_message(message):
    assert deserialize(serialize(message)) == message
    assert type(deserialize(serialize(message))) is type(message)


def test_json_names_each_message():
    assert json.loads(serialize(MESSAGES[0])) == {
        "type": "PreVote",
        "sender": "a",
        "receiver": "b",
        "term": 4,
        "last_log_index": 7,
        "last_log_term": 3,
    }
    assert json.loads(serialize(MESSAGES[2])) == {
        "type": "PreVoteResponse",
        "sender": "b",
        "receiver": "a",
        "term": 4,
        "vote_granted": True,
    }


def test_json_keeps_a_pre_vote_apart_from_a_real_vote():
    assert deserialize(serialize(MESSAGES[0])) != RequestVote("a", "b", 4, 7, 3)
    assert deserialize(serialize(RequestVote("a", "b", 4, 7, 3))) != MESSAGES[0]
    assert deserialize(serialize(MESSAGES[2])) != RequestVoteResponse("b", "a", 4, True)


@pytest.mark.parametrize(
    "message, field, value",
    [
        (MESSAGES[0], "term", "4"),
        (MESSAGES[0], "last_log_index", None),
        (MESSAGES[0], "last_log_term", 3.0),
        (MESSAGES[0], "sender", 1),
        (MESSAGES[2], "vote_granted", 1),
        (MESSAGES[2], "vote_granted", "true"),
        (MESSAGES[2], "term", True),
    ],
)
def test_json_refuses_a_part_of_the_wrong_kind(message, field, value):
    data = json.loads(serialize(message))
    data[field] = value
    with pytest.raises(ValueError):
        deserialize(json.dumps(data))


@pytest.mark.parametrize("message", [MESSAGES[0], MESSAGES[2]])
def test_json_refuses_a_missing_or_extra_part(message):
    data = json.loads(serialize(message))
    with pytest.raises(ValueError):
        deserialize(json.dumps({**data, "extra": 1}))
    del data["term"]
    with pytest.raises(ValueError):
        deserialize(json.dumps(data))


@pytest.mark.parametrize("message", MESSAGES)
def test_protobuf_gives_back_the_same_message_after_it_was_turned_into_bytes(message):
    received = raft_pb2.Envelope()
    received.ParseFromString(to_envelope(message).SerializeToString())
    assert from_envelope(received) == message
    assert type(from_envelope(received)) is type(message)


def test_protobuf_puts_each_message_in_its_own_place_in_the_envelope():
    assert to_envelope(MESSAGES[0]).WhichOneof("message") == "pre_vote"
    assert to_envelope(MESSAGES[2]).WhichOneof("message") == "pre_vote_response"
    assert to_envelope(RequestVote("a", "b", 4, 7, 3)).WhichOneof("message") == "request_vote"


def free_addresses():
    probes = [socket.socket() for _ in range(2)]
    for probe in probes:
        probe.bind((HOST, 0))
    addresses = {node_id: (HOST, probe.getsockname()[1]) for node_id, probe in zip(("a", "b"), probes)}
    for probe in probes:
        probe.close()
    return addresses


def receive_all(transport, count):
    received = []
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline and len(received) < count:
        received.extend(transport.receive())
        time.sleep(0.01)
    return received


@pytest.mark.parametrize("transport_class", [HttpJsonTransport, GrpcTransport])
def test_a_real_transport_delivers_both_messages_unchanged(transport_class):
    addresses = free_addresses()
    first, second = transport_class("a", addresses), transport_class("b", addresses)
    first.start()
    second.start()
    try:
        first.send(MESSAGES[0])
        assert receive_all(second, 1) == [MESSAGES[0]]
        second.send(MESSAGES[2])
        assert receive_all(first, 1) == [MESSAGES[2]]
    finally:
        first.stop()
        second.stop()
