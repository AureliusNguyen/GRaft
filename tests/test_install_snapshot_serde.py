"""An InstallSnapshot message survives both wire formats and both real transports unchanged."""

import json
import socket
import time

import pytest

from graft.raft.messages import InstallSnapshot, InstallSnapshotResponse
from graft.transport.grpc_protobuf import raft_pb2
from graft.transport.grpc_protobuf.serde import from_envelope, to_envelope
from graft.transport.grpc_protobuf.transport import GrpcTransport
from graft.transport.http_json.serde import deserialize, serialize
from graft.transport.http_json.transport import HttpJsonTransport

HOST = "127.0.0.1"
WAIT = 5.0

MESSAGES = [
    InstallSnapshot("a", "b", term=3, snapshot_index=5, snapshot_term=2, offset=100, data='{"text": "caf\\u00e9 \\"', done=False, heartbeat_round=7),
    InstallSnapshot("a", "b", term=1, snapshot_index=1, snapshot_term=1, offset=0, data="", done=True),
    InstallSnapshot("a", "b", term=9, snapshot_index=2000, snapshot_term=8, offset=10**9, data="\\\"" * 500_000, done=True),
    InstallSnapshotResponse("a", "b", term=3, snapshot_index=5, offset=100, heartbeat_round=7),
    InstallSnapshotResponse("a", "b", term=3, snapshot_index=5, offset=0),
]


def as_dict(message):
    return json.loads(serialize(message))


@pytest.mark.parametrize("message", MESSAGES)
def test_json_gives_back_the_same_message(message):
    assert deserialize(serialize(message)) == message


def test_json_names_the_message_and_every_part():
    assert as_dict(MESSAGES[0]) == {
        "type": "InstallSnapshot",
        "sender": "a",
        "receiver": "b",
        "term": 3,
        "snapshot_index": 5,
        "snapshot_term": 2,
        "offset": 100,
        "data": MESSAGES[0].data,
        "done": False,
        "heartbeat_round": 7,
    }


@pytest.mark.parametrize("field", ["sender", "receiver", "term", "snapshot_index", "snapshot_term", "offset", "data", "done", "heartbeat_round"])
def test_json_refuses_a_message_with_a_part_missing(field):
    data = as_dict(MESSAGES[0])
    del data[field]
    with pytest.raises(ValueError):
        deserialize(json.dumps(data))


@pytest.mark.parametrize(
    "field, value",
    [
        ("data", {"x": 1}),
        ("data", None),
        ("offset", "0"),
        ("offset", True),
        ("done", 1),
        ("done", None),
        ("snapshot_index", "5"),
        ("snapshot_index", 5.0),
        ("snapshot_term", None),
        ("snapshot_term", True),
        ("term", "3"),
    ],
)
def test_json_refuses_a_part_of_the_wrong_kind(field, value):
    data = as_dict(MESSAGES[0])
    data[field] = value
    with pytest.raises(ValueError):
        deserialize(json.dumps(data))


def test_json_refuses_a_part_that_does_not_belong():
    data = as_dict(MESSAGES[0])
    data["entries"] = []
    with pytest.raises(ValueError):
        deserialize(json.dumps(data))


@pytest.mark.parametrize("message", MESSAGES)
def test_protobuf_gives_back_the_same_message(message):
    assert from_envelope(to_envelope(message)) == message


@pytest.mark.parametrize("message", MESSAGES)
def test_protobuf_gives_back_the_same_message_after_it_was_turned_into_bytes(message):
    received = raft_pb2.Envelope()
    received.ParseFromString(to_envelope(message).SerializeToString())
    assert from_envelope(received) == message


def test_protobuf_puts_the_message_in_its_own_place_in_the_envelope():
    envelope = to_envelope(MESSAGES[0])
    assert envelope.WhichOneof("message") == "install_snapshot"
    inner = envelope.install_snapshot
    assert (inner.sender, inner.receiver, inner.term) == ("a", "b", 3)
    assert (inner.snapshot_index, inner.snapshot_term, inner.heartbeat_round) == (5, 2, 7)
    assert (inner.offset, inner.data, inner.done) == (100, MESSAGES[0].data, False)
    assert to_envelope(MESSAGES[3]).WhichOneof("message") == "install_snapshot_response"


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
@pytest.mark.parametrize("message", MESSAGES)
def test_a_real_transport_delivers_the_message_unchanged(transport_class, message):
    addresses = free_addresses()
    sender, receiver = transport_class("a", addresses), transport_class("b", addresses)
    sender.start()
    receiver.start()
    try:
        sender.send(message)
        assert receive_all(receiver, 1) == [message]
    finally:
        sender.stop()
        receiver.stop()
