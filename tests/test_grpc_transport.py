"""Nodes exchange Raft messages over gRPC with protobuf, and an unreachable peer never blocks the sender."""

import random
import socket
import time

import grpc
import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, InstallSnapshot, RequestVote, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.server import RaftServer
from graft.store.in_memory import MemoryStore
from graft.transport.grpc_protobuf import raft_pb2, raft_pb2_grpc
from graft.transport.base import Transport
from graft.transport.grpc_protobuf.transport import GrpcTransport
from graft.transport.grpc_protobuf.serde import to_envelope
from tests.fakes import FakePersistence
from graft.signing import SignedMessage
from tests.pbft_samples import SAMPLES, SERVER_SAMPLES

HOST = "127.0.0.1"
WAIT = 5.0
FAST = 0.2


def free_addresses():
    probes = [socket.socket() for _ in range(3)]
    for probe in probes:
        probe.bind((HOST, 0))
    addresses = {node_id: (HOST, probe.getsockname()[1]) for node_id, probe in zip(("a", "b", "c"), probes)}
    for probe in probes:
        probe.close()
    return addresses


def wait_for(condition, timeout=WAIT):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def receive_all(transport, count, timeout=WAIT):
    received = []
    wait_for(lambda: received.extend(transport.receive()) or len(received) >= count, timeout)
    return received


def heartbeat(sender, receiver, term=1):
    return AppendEntries(
        sender=sender, receiver=receiver, term=term, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0
    )


def deliver_by_hand(port, envelope):
    with grpc.insecure_channel(f"{HOST}:{port}") as channel:
        return raft_pb2_grpc.RaftStub(channel).Deliver(envelope, timeout=WAIT)


@pytest.fixture
def addresses():
    return free_addresses()


@pytest.fixture
def transports(addresses):
    started = {node_id: GrpcTransport(node_id, addresses) for node_id in addresses}
    for transport in started.values():
        transport.start()
    yield started
    for transport in started.values():
        transport.stop()


def test_the_grpc_transport_is_a_transport(transports):
    assert isinstance(transports["a"], Transport)


@pytest.mark.parametrize(
    "message",
    [
        RequestVote(sender="a", receiver="b", term=3, last_log_index=7, last_log_term=2),
        RequestVoteResponse(sender="a", receiver="b", term=3, vote_granted=True),
        AppendEntries(sender="a", receiver="b", term=5, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0),
        AppendEntries(
            sender="a",
            receiver="b",
            term=5,
            prev_log_index=2,
            prev_log_term=1,
            entries=(LogEntry(4, {"op": "set", "key": "x", "value": 1}), LogEntry(5, None)),
            leader_commit=2,
            heartbeat_round=9,
        ),
        AppendEntriesResponse(sender="a", receiver="b", term=5, success=False, match_index=0, heartbeat_round=9),
    ],
)
def test_every_kind_of_message_arrives_intact(transports, message):
    transports["a"].send(message)
    assert receive_all(transports["b"], 1) == [message]


def test_send_to_carries_a_signed_pbft_message_that_names_no_receiver(transports):
    transports["a"].send_to("b", SAMPLES["pre_prepare"])
    transports["a"].send_to("c", SAMPLES["new_view"])
    assert receive_all(transports["b"], 1) == [SAMPLES["pre_prepare"]]
    assert receive_all(transports["c"], 1) == [SAMPLES["new_view"]]
    time.sleep(FAST)
    assert transports["a"].receive() == []
    assert transports["b"].receive() == []


def test_send_to_goes_to_the_named_receiver_and_not_to_the_one_inside_the_message(transports):
    transports["a"].send_to("c", heartbeat("a", "b"))
    assert receive_all(transports["c"], 1) == [heartbeat("a", "b")]
    time.sleep(FAST)
    assert transports["b"].receive() == []


def test_send_to_a_receiver_that_is_not_a_peer_does_nothing(transports):
    transports["a"].send_to("z", heartbeat("a", "b"))
    transports["a"].send_to("a", heartbeat("a", "b"))
    time.sleep(FAST)
    assert [transport.receive() for transport in transports.values()] == [[], [], []]


def test_a_message_reaches_only_its_receiver(transports):
    transports["a"].send(heartbeat("a", "b"))
    assert receive_all(transports["b"], 1) == [heartbeat("a", "b")]
    time.sleep(FAST)
    assert transports["c"].receive() == []
    assert transports["a"].receive() == []


def test_a_message_is_received_only_once(transports):
    transports["a"].send(heartbeat("a", "b"))
    assert receive_all(transports["b"], 1) == [heartbeat("a", "b")]
    time.sleep(FAST)
    assert transports["b"].receive() == []


def test_receive_returns_at_once_when_nothing_arrived(transports):
    started = time.monotonic()
    assert transports["a"].receive() == []
    assert time.monotonic() - started < FAST


def test_messages_travel_in_both_directions(transports):
    transports["a"].send(heartbeat("a", "b"))
    transports["b"].send(heartbeat("b", "a"))
    assert receive_all(transports["b"], 1) == [heartbeat("a", "b")]
    assert receive_all(transports["a"], 1) == [heartbeat("b", "a")]


def test_messages_from_one_sender_arrive_in_the_order_they_were_sent(transports):
    for term in range(100):
        transports["a"].send(heartbeat("a", "b", term))
    assert receive_all(transports["b"], 100) == [heartbeat("a", "b", term) for term in range(100)]


def test_many_messages_from_several_senders_all_arrive(transports):
    for term in range(50):
        transports["a"].send(heartbeat("a", "c", term))
        transports["b"].send(heartbeat("b", "c", term))
    received = receive_all(transports["c"], 100)
    assert sorted(received, key=lambda message: (message.sender, message.term)) == [
        heartbeat(sender, "c", term) for sender in ("a", "b") for term in range(50)
    ]


def test_a_hand_made_grpc_call_is_delivered(transports, addresses):
    message = RequestVote(sender="c", receiver="a", term=2, last_log_index=0, last_log_term=0)
    answer = deliver_by_hand(addresses["a"][1], to_envelope(message))
    assert isinstance(answer, raft_pb2.Delivered)
    assert receive_all(transports["a"], 1) == [message]


def test_a_command_nested_far_too_deep_is_refused_as_an_invalid_argument(transports, addresses):
    bad = to_envelope(heartbeat("b", "a"))
    bad.append_entries.entries.add(term=1, command="[" * 100000 + "]" * 100000)
    with pytest.raises(grpc.RpcError) as error:
        deliver_by_hand(addresses["a"][1], bad)
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert transports["a"].receive() == []


def test_an_envelope_without_a_message_is_refused_and_the_transport_keeps_working(transports, addresses):
    with pytest.raises(grpc.RpcError) as error:
        deliver_by_hand(addresses["a"][1], raft_pb2.Envelope())
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    bad = to_envelope(heartbeat("b", "a"))
    bad.append_entries.entries.add(term=1, command="{not json")
    with pytest.raises(grpc.RpcError):
        deliver_by_hand(addresses["a"][1], bad)
    assert transports["a"].receive() == []
    transports["b"].send(heartbeat("b", "a"))
    assert receive_all(transports["a"], 1) == [heartbeat("b", "a")]


def test_sending_to_a_peer_that_is_down_neither_blocks_nor_raises(addresses):
    sender = GrpcTransport("a", addresses)
    sender.start()
    try:
        started = time.monotonic()
        for term in range(50):
            sender.send(heartbeat("a", "b", term))
        assert time.monotonic() - started < FAST
    finally:
        sender.stop()


def test_a_peer_that_is_down_does_not_delay_the_others(addresses):
    sender, healthy = GrpcTransport("a", addresses), GrpcTransport("c", addresses)
    sender.start()
    healthy.start()
    try:
        for term in range(50):
            sender.send(heartbeat("a", "b", term))
        sender.send(heartbeat("a", "c"))
        assert receive_all(healthy, 1, timeout=1.0) == [heartbeat("a", "c")]
    finally:
        sender.stop()
        healthy.stop()


def test_a_peer_that_accepts_connections_but_never_answers_does_not_delay_the_others(addresses):
    silent = socket.socket()
    silent.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    silent.bind(addresses["b"])
    silent.listen(64)
    sender, healthy = GrpcTransport("a", addresses), GrpcTransport("c", addresses)
    sender.start()
    healthy.start()
    try:
        started = time.monotonic()
        for term in range(20):
            sender.send(heartbeat("a", "b", term))
        sender.send(heartbeat("a", "c"))
        assert time.monotonic() - started < FAST
        assert receive_all(healthy, 1, timeout=1.0) == [heartbeat("a", "c")]
    finally:
        sender.stop()
        healthy.stop()
        silent.close()


def test_a_peer_that_starts_late_receives_what_is_sent_afterwards(addresses):
    sender = GrpcTransport("a", addresses)
    sender.start()
    late = GrpcTransport("b", addresses)
    try:
        for term in range(5):
            sender.send(heartbeat("a", "b", term))
        time.sleep(2.0)
        late.start()
        assert wait_for(lambda: sender.send(heartbeat("a", "b", 99)) or heartbeat("a", "b", 99) in late.receive())
    finally:
        sender.stop()
        late.stop()


def test_a_peer_that_was_gone_for_a_while_is_reached_again_soon_after_it_returns(addresses):
    sender, peer = GrpcTransport("a", addresses), GrpcTransport("b", addresses)
    sender.start()
    peer.start()
    replacement = GrpcTransport("b", addresses)
    try:
        sender.send(heartbeat("a", "b"))
        assert receive_all(peer, 1) == [heartbeat("a", "b")]
        peer.stop()
        for term in range(30):
            sender.send(heartbeat("a", "b", term))
            time.sleep(0.1)
        replacement.start()
        began = time.monotonic()
        assert wait_for(
            lambda: sender.send(heartbeat("a", "b", 99)) or heartbeat("a", "b", 99) in replacement.receive(), timeout=3.0
        ), "the sender did not reach the returned peer within three seconds"
        assert time.monotonic() - began < 3.0
    finally:
        sender.stop()
        replacement.stop()


def test_stop_frees_the_port_for_a_new_transport(addresses):
    first = GrpcTransport("b", addresses)
    first.start()
    first.stop()
    second = GrpcTransport("b", addresses)
    sender = GrpcTransport("a", addresses)
    second.start()
    sender.start()
    try:
        sender.send(heartbeat("a", "b"))
        assert receive_all(second, 1) == [heartbeat("a", "b")]
    finally:
        second.stop()
        sender.stop()


def test_a_second_transport_cannot_take_a_port_that_is_in_use(addresses):
    first = GrpcTransport("b", addresses)
    first.start()
    second = GrpcTransport("b", addresses)
    try:
        with pytest.raises(Exception):
            second.start()
    finally:
        first.stop()


def test_stop_returns_quickly_even_with_undelivered_messages(addresses):
    sender = GrpcTransport("a", addresses)
    sender.start()
    for term in range(200):
        sender.send(heartbeat("a", "b", term))
    started = time.monotonic()
    sender.stop()
    assert time.monotonic() - started < 2.0


def test_a_stopped_transport_refuses_calls_and_sends_nothing(addresses):
    transport, other = GrpcTransport("b", addresses), GrpcTransport("a", addresses)
    transport.start()
    other.start()
    transport.stop()
    try:
        with pytest.raises(grpc.RpcError):
            with grpc.insecure_channel(f"{HOST}:{addresses['b'][1]}") as channel:
                raft_pb2_grpc.RaftStub(channel).Deliver(to_envelope(heartbeat("a", "b")), timeout=1.0)
        transport.send(heartbeat("b", "a"))
        time.sleep(FAST)
        assert other.receive() == []
    finally:
        other.stop()


def test_a_transport_can_listen_on_another_host_than_the_one_it_is_known_by():
    addresses = free_addresses()
    port = addresses["a"][1]
    transport = GrpcTransport("a", {**addresses, "a": ("203.0.113.9", port)}, listen_host=HOST)
    transport.start()
    try:
        message = RequestVote(sender="b", receiver="a", term=1, last_log_index=0, last_log_term=0)
        deliver_by_hand(port, to_envelope(message))
        assert receive_all(transport, 1) == [message]
    finally:
        transport.stop()


TICK_SECONDS = 0.02


def make_real_cluster(addresses, seed):
    servers = {}
    for node_id in addresses:
        node = RaftNode(
            Settings(
                node_id=node_id,
                peers=[other for other in addresses if other != node_id],
                election_timeout=10,
                heartbeat_interval=3,
            ),
            rng=random.Random(f"{seed}/{node_id}"),
        )
        servers[node_id] = RaftServer(node, GrpcTransport(node_id, addresses), MemoryStore(), FakePersistence())
        servers[node_id].transport.start()
    return servers


def run_until(servers, condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for server in servers.values():
            server.step()
        if condition():
            return True
        time.sleep(TICK_SECONDS)
    return False


def leaders(servers):
    return [node_id for node_id, server in servers.items() if server.node.role == Role.LEADER]


def is_stable(servers):
    terms = {server.node.current_term for server in servers.values()}
    return len(leaders(servers)) == 1 and len(terms) == 1


def test_three_nodes_elect_a_leader_over_grpc_commit_a_write_and_replace_the_leader(addresses):
    servers = make_real_cluster(addresses, seed=1)
    try:
        assert run_until(servers, lambda: is_stable(servers)), "no stable leader over gRPC"
        [old_leader] = leaders(servers)
        written = servers[old_leader].submit({"op": "set", "key": "x", "value": "1"})
        assert run_until(servers, written.done), "the write was not committed over gRPC"
        assert written.result(timeout=0) == {"ok": True, "value": "1"}
        read = servers[old_leader].read({"op": "get", "key": "x"})
        assert run_until(servers, read.done), "the read was not answered over gRPC"
        assert read.result(timeout=0) == {"ok": True, "value": "1"}

        servers[old_leader].transport.stop()
        rest = {node_id: server for node_id, server in servers.items() if node_id != old_leader}
        assert run_until(rest, lambda: is_stable(rest)), "no new leader after the old one stopped"
        assert leaders(rest) != [old_leader]
    finally:
        for server in servers.values():
            if server.transport.running:
                server.transport.stop()


@pytest.mark.parametrize("name", SERVER_SAMPLES)
def test_send_to_carries_a_request_a_reply_a_fetch_and_data(transports, name):
    transports["a"].send_to("b", SERVER_SAMPLES[name])
    assert receive_all(transports["b"], 1) == [SERVER_SAMPLES[name]]


def test_a_message_that_cannot_be_serialized_is_dropped_and_later_messages_still_arrive(transports):
    for junk in ("text", object(), SignedMessage("text", b""), SignedMessage(SERVER_SAMPLES["fetch"], b""), None):
        transports["a"].send_to("b", junk)
    transports["a"].send_to("b", SERVER_SAMPLES["fetch"])
    transports["a"].send_to("b", SAMPLES["prepare"])
    assert receive_all(transports["b"], 2) == [SERVER_SAMPLES["fetch"], SAMPLES["prepare"]]


def test_a_message_far_larger_than_the_default_grpc_limit_arrives(transports):
    message = InstallSnapshot("a", "b", 1, 6, 1, 0, "x" * 6_000_000, True)
    transports["a"].send(message)
    assert receive_all(transports["b"], 1) == [message]


def test_a_follower_that_missed_many_large_writes_catches_up_over_grpc(addresses):
    servers = make_real_cluster(addresses, seed=1)
    try:
        assert run_until(servers, lambda: is_stable(servers)), "no stable leader over gRPC"
        [leader] = leaders(servers)
        late = next(node_id for node_id in servers if node_id != leader)
        others = {node_id: server for node_id, server in servers.items() if node_id != late}
        servers[late].transport.stop()
        for number in range(6):
            written = servers[leader].submit({"op": "set", "key": f"k{number}", "value": "x" * 900_000})
            assert run_until(others, written.done), "a large write was not committed over gRPC"
        servers[late].transport = GrpcTransport(late, addresses)
        servers[late].transport.start()
        assert run_until(servers, lambda: len(servers[late].store.snapshot()) == 6), "the late follower never caught up"
        assert servers[late].store.snapshot() == servers[leader].store.snapshot()
    finally:
        for server in servers.values():
            if server.transport.running:
                server.transport.stop()
