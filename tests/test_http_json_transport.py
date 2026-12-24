"""The HTTP transport carries messages between real sockets without ever blocking the sender."""

import http.client
import random
import socket
import time

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import (
    AppendEntries,
    AppendEntriesResponse,
    RequestVote,
    RequestVoteResponse,
)
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.server import RaftServer
from graft.store.in_memory import MemoryStore
from graft.transport.base import Transport
from graft.transport.http_json.transport import HttpJsonTransport
from graft.transport.http_json.serde import serialize
from tests.fakes import FakePersistence
from graft.signing import SignedMessage
from tests.pbft_samples import SAMPLES, SERVER_SAMPLES

HOST = "127.0.0.1"
WAIT = 3.0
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


def post(port, body, path="/message", method="POST"):
    connection = http.client.HTTPConnection(HOST, port, timeout=WAIT)
    connection.request(method, path, body=body)
    response = connection.getresponse()
    response.read()
    connection.close()
    return response.status


def heartbeat(sender, receiver, term=1):
    return AppendEntries(sender=sender, receiver=receiver, term=term, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0)


@pytest.fixture
def addresses():
    return free_addresses()


@pytest.fixture
def transports(addresses):
    started = {node_id: HttpJsonTransport(node_id, addresses) for node_id in addresses}
    for transport in started.values():
        transport.start()
    yield started
    for transport in started.values():
        transport.stop()


def test_http_json_transport_is_a_transport(transports):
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
            entries=(LogEntry(4, "set x 1"), LogEntry(5, "set y 2")),
            leader_commit=0,
        ),
        AppendEntriesResponse(sender="a", receiver="b", term=5, success=False, match_index=0),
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
    assert transports["a"].receive() == []
    assert transports["c"].receive() == []


def test_a_message_is_received_only_once(transports):
    transports["a"].send(heartbeat("a", "b"))
    assert len(receive_all(transports["b"], 1)) == 1
    time.sleep(FAST)
    assert transports["b"].receive() == []


def test_receive_returns_at_once_when_nothing_arrived(transports):
    started = time.monotonic()
    for _ in range(100):
        assert transports["a"].receive() == []
    assert time.monotonic() - started < FAST


def test_messages_travel_in_both_directions(transports):
    transports["a"].send(heartbeat("a", "b"))
    transports["b"].send(heartbeat("b", "a"))
    assert receive_all(transports["b"], 1) == [heartbeat("a", "b")]
    assert receive_all(transports["a"], 1) == [heartbeat("b", "a")]


def test_many_messages_from_several_senders_all_arrive(transports):
    expected = set()
    for term in range(100):
        for sender in ("a", "c"):
            transports[sender].send(heartbeat(sender, "b", term))
            expected.add(heartbeat(sender, "b", term))
    received = receive_all(transports["b"], len(expected))
    assert len(received) == len(expected)
    assert set(received) == expected


def test_one_receive_call_returns_everything_that_has_arrived(transports):
    for term in range(20):
        transports["a"].send(heartbeat("a", "b", term))
    time.sleep(1.0)
    assert len(transports["b"].receive()) == 20
    assert transports["b"].receive() == []


def test_a_hand_made_http_request_is_delivered(transports, addresses):
    message = RequestVote(sender="a", receiver="b", term=3, last_log_index=7, last_log_term=2)
    status = post(addresses["b"][1], serialize(message))
    assert 200 <= status < 300
    assert receive_all(transports["b"], 1) == [message]


@pytest.mark.parametrize(
    "body",
    ["", "hello", "{}", '{"type": "Nonsense"}', '{"type": "AppendEntries", "sender": "a"}', "[1, 2]"],
)
def test_a_malformed_body_is_refused_with_400(transports, addresses, body):
    assert post(addresses["b"][1], body) == 400
    time.sleep(FAST)
    assert transports["b"].receive() == []


def test_a_body_nested_far_too_deep_is_refused_with_400(transports, addresses):
    assert post(addresses["b"][1], "[" * 100000 + "]" * 100000) == 400
    time.sleep(FAST)
    assert transports["b"].receive() == []


def test_the_transport_keeps_working_after_malformed_requests(transports, addresses):
    for _ in range(5):
        post(addresses["b"][1], "garbage")
    transports["a"].send(heartbeat("a", "b"))
    assert receive_all(transports["b"], 1) == [heartbeat("a", "b")]


@pytest.mark.parametrize("path, method", [("/", "POST"), ("/other", "POST"), ("/message", "GET")])
def test_only_post_to_message_is_accepted(transports, addresses, path, method):
    body = serialize(heartbeat("a", "b"))
    assert post(addresses["b"][1], body, path=path, method=method) >= 400
    time.sleep(FAST)
    assert transports["b"].receive() == []


def test_sending_to_a_peer_that_is_down_neither_blocks_nor_raises(addresses):
    sender = HttpJsonTransport("a", addresses)
    sender.start()
    try:
        started = time.monotonic()
        for term in range(50):
            sender.send(heartbeat("a", "b", term))
        assert time.monotonic() - started < FAST
    finally:
        sender.stop()


def test_a_peer_that_is_down_does_not_delay_the_others(addresses):
    sender, healthy = HttpJsonTransport("a", addresses), HttpJsonTransport("c", addresses)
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
    sender, healthy = HttpJsonTransport("a", addresses), HttpJsonTransport("c", addresses)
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
    sender = HttpJsonTransport("a", addresses)
    sender.start()
    late = HttpJsonTransport("b", addresses)
    try:
        for term in range(5):
            sender.send(heartbeat("a", "b", term))
        time.sleep(FAST)
        late.start()
        assert wait_for(lambda: sender.send(heartbeat("a", "b", 99)) or heartbeat("a", "b", 99) in late.receive())
    finally:
        sender.stop()
        late.stop()


def test_stop_frees_the_port_for_a_new_transport(addresses):
    first = HttpJsonTransport("b", addresses)
    first.start()
    first.stop()
    second = HttpJsonTransport("b", addresses)
    sender = HttpJsonTransport("a", addresses)
    second.start()
    sender.start()
    try:
        sender.send(heartbeat("a", "b"))
        assert receive_all(second, 1) == [heartbeat("a", "b")]
    finally:
        second.stop()
        sender.stop()


def test_stop_returns_quickly_even_with_undelivered_messages(addresses):
    sender = HttpJsonTransport("a", addresses)
    sender.start()
    for term in range(200):
        sender.send(heartbeat("a", "b", term))
    started = time.monotonic()
    sender.stop()
    assert time.monotonic() - started < 2.0


def test_a_stopped_transport_refuses_connections(addresses):
    transport = HttpJsonTransport("b", addresses)
    transport.start()
    transport.stop()
    with pytest.raises(OSError):
        post(addresses["b"][1], serialize(heartbeat("a", "b")))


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
        servers[node_id] = RaftServer(node, HttpJsonTransport(node_id, addresses), MemoryStore(), FakePersistence())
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
    followers = [s for s in servers.values() if s.node.role == Role.FOLLOWER]
    return len(leaders(servers)) == 1 and len(followers) == len(servers) - 1 and len(terms) == 1


def test_three_nodes_elect_a_leader_over_http_and_replace_it_when_it_stops(addresses):
    servers = make_real_cluster(addresses, seed=1)
    try:
        assert run_until(servers, lambda: is_stable(servers)), "no leader over HTTP"
        [old_leader] = leaders(servers)
        old_term = servers[old_leader].node.current_term

        stopped = servers.pop(old_leader)
        stopped.transport.stop()
        assert run_until(servers, lambda: is_stable(servers)), "no new leader after the old one stopped"
        [new_leader] = leaders(servers)
        assert new_leader != old_leader
        assert servers[new_leader].node.current_term > old_term
    finally:
        for server in servers.values():
            server.transport.stop()


def test_a_transport_can_listen_on_another_host_than_the_one_it_is_known_by():
    addresses = free_addresses()
    port = addresses["a"][1]
    known_as = {**addresses, "a": ("203.0.113.9", port)}
    transport = HttpJsonTransport("a", known_as, listen_host=HOST)
    transport.start()
    try:
        message = RequestVote(sender="b", receiver="a", term=1, last_log_index=0, last_log_term=0)
        connection = http.client.HTTPConnection(HOST, port, timeout=5)
        connection.request("POST", "/message", body=serialize(message))
        assert connection.getresponse().status == 200
        connection.close()
        assert wait_for(lambda: transport.receive() == [message])
    finally:
        transport.stop()


def test_a_transport_listens_on_its_own_address_unless_told_otherwise():
    addresses = free_addresses()
    transport = HttpJsonTransport("a", addresses)
    transport.start()
    try:
        assert transport.http_server.server_address == addresses["a"]
    finally:
        transport.stop()
    wide = HttpJsonTransport("a", addresses, listen_host="0.0.0.0")
    wide.start()
    try:
        assert wide.http_server.server_address == ("0.0.0.0", addresses["a"][1])
    finally:
        wide.stop()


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
