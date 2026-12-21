"""A node that learns of a member it has no address for keeps running, because a transport drops what it cannot deliver."""

import random
import socket
import time

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, RequestVote
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.server import RaftServer
from graft.store.in_memory import MemoryStore
from graft.transport.grpc_protobuf.transport import GrpcTransport
from graft.transport.http_json.transport import HttpJsonTransport
from tests.fakes import FakePersistence

HOST = "127.0.0.1"
WAIT = 5.0
TIMEOUT = 10
BOTH = [HttpJsonTransport, GrpcTransport]


def free_addresses():
    probes = [socket.socket() for _ in range(2)]
    for probe in probes:
        probe.bind((HOST, 0))
    addresses = {node_id: (HOST, probe.getsockname()[1]) for node_id, probe in zip(("a", "b"), probes)}
    for probe in probes:
        probe.close()
    return addresses


def vote_request(receiver, term=1):
    return RequestVote(sender="a", receiver=receiver, term=term, last_log_index=0, last_log_term=0)


def receive_all(transport, count):
    received = []
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline and len(received) < count:
        received.extend(transport.receive())
        time.sleep(0.01)
    return received


@pytest.fixture
def pair(request):
    addresses = free_addresses()
    first, second = request.param("a", addresses), request.param("b", addresses)
    first.start()
    second.start()
    yield first, second
    first.stop()
    second.stop()


@pytest.mark.parametrize("pair", BOTH, indirect=True)
def test_sending_to_a_node_without_an_address_neither_raises_nor_blocks(pair):
    sender, _ = pair
    started = time.monotonic()
    for term in range(50):
        assert sender.send(vote_request("z", term)) is None
    assert time.monotonic() - started < 0.5


@pytest.mark.parametrize("pair", BOTH, indirect=True)
def test_messages_to_known_nodes_still_arrive_after_one_to_an_unknown_node(pair):
    sender, receiver = pair
    sender.send(vote_request("z"))
    sender.send(vote_request("b", term=7))
    sender.send(vote_request("z"))
    assert receive_all(receiver, 1) == [vote_request("b", term=7)]
    assert receiver.receive() == []


@pytest.mark.parametrize("transport_class", BOTH)
def test_a_node_told_of_a_member_it_has_no_address_for_does_not_go_into_repair(transport_class):
    addresses = free_addresses()
    transport = transport_class("a", addresses)
    node = RaftNode(Settings(node_id="a", peers=["b"], election_timeout=TIMEOUT, heartbeat_interval=3), rng=random.Random(0))
    server = RaftServer(node, transport, MemoryStore(), FakePersistence())
    transport.start()
    try:
        added = LogEntry(1, {"op": "configuration", "members": ["a", "b", "z"]})
        transport.inbox.put(
            AppendEntries(sender="b", receiver="a", term=1, prev_log_index=0, prev_log_term=0, entries=(added,), leader_commit=0)
        )
        for _ in range(4 * TIMEOUT):
            server.step()
        assert node.members == ["a", "b", "z"]
        assert node.role != Role.FOLLOWER, "the node never tried to reach its members"
        assert server.failure is None
        assert server.status["health"] == "ok"
    finally:
        transport.stop()
