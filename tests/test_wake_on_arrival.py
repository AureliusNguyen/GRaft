"""A server works as soon as something arrives, and a leader keeps one message on its way to each follower instead of waiting for a heartbeat."""

import random

import pytest

from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.server import RaftServer
from graft.store.in_memory import MemoryStore
from graft.pbft.messages import Checkpoint, Fetch, Status
from tests.fakes import FakePersistence
from tests.pbft_samples import checkpoint
from tests.test_pbft_server import FIRST, FakeTransport, make_server

GET = {"op": "get", "key": "x"}


def write(number):
    return {"op": "set", "key": "x", "value": number}


def answer(server, message):
    server.transport.arriving.append(
        AppendEntriesResponse(message.receiver, "a", message.term, True, message.prev_log_index + len(message.entries), message.heartbeat_round)
    )


def make_leader(**settings):
    node = RaftNode(Settings(node_id="a", peers=["b", "c"], election_timeout=10, heartbeat_interval=3, **settings), rng=random.Random(0))
    server = RaftServer(node, FakeTransport(), MemoryStore(), FakePersistence())
    while node.role == Role.FOLLOWER:
        server.step()
    server.transport.take_sent()
    server.transport.arriving.append(RequestVoteResponse("b", "a", node.current_term, True))
    server.step(time_passed=False)
    assert node.role == Role.LEADER
    for message in sent_by(server).values():
        answer(server, message)
    server.step(time_passed=False)
    assert node.commit_index == node.log.last_index and sent_by(server) == {}
    server.work_arrived.clear()
    return server


def sent_by(server):
    sent = server.transport.take_sent()
    assert len({receiver for receiver, _ in sent}) == len(sent)
    return dict(sent)


def commands(message):
    return [entry.command for entry in message.entries]


@pytest.mark.parametrize(
    "hand_over",
    [
        lambda server: server.submit(write(1)),
        lambda server: server.read(GET),
        lambda server: server.add_member("d"),
        lambda server: server.remove_member("c"),
        lambda server: server.transport.on_arrival(),
    ],
)
def test_whatever_arrives_at_a_raft_server_wakes_it(hand_over):
    server = make_leader()
    assert not server.work_arrived.is_set()
    hand_over(server)
    assert server.work_arrived.is_set()


@pytest.mark.parametrize("hand_over", [lambda server: server.submit(FIRST), lambda server: server.transport.on_arrival()])
def test_whatever_arrives_at_a_pbft_server_wakes_it(hand_over):
    server = make_server("b")
    assert not server.work_arrived.is_set()
    hand_over(server)
    assert server.work_arrived.is_set()


def test_working_without_time_passing_starts_no_election():
    node = RaftNode(Settings(node_id="a", peers=["b", "c"], election_timeout=10, heartbeat_interval=3), rng=random.Random(0))
    server = RaftServer(node, FakeTransport(), MemoryStore(), FakePersistence())
    for _ in range(100):
        server.step(time_passed=False)
    assert node.role == Role.FOLLOWER and node.current_term == 0
    for _ in range(100):
        server.step()
    assert node.current_term > 0


def test_a_write_goes_out_in_the_step_that_takes_it_and_is_saved_before_that():
    server = make_leader()
    saved_when_sent = []
    send_to = server.transport.send_to
    server.transport.send_to = lambda receiver, message: (saved_when_sent.append(server.persistence.state.entries[-1].command), send_to(receiver, message))
    server.submit(write(1))
    server.step(time_passed=False)
    assert {receiver: commands(message) for receiver, message in sent_by(server).items()} == {"b": [write(1)], "c": [write(1)]}
    assert saved_when_sent == [write(1), write(1)]


def test_a_write_is_answered_without_any_time_passing():
    server = make_leader()
    future = server.submit(write(1))
    server.step(time_passed=False)
    answer(server, sent_by(server)["b"])
    server.step(time_passed=False)
    assert future.result(timeout=0)["ok"]


def test_a_read_is_answered_without_any_time_passing():
    server = make_leader()
    future = server.read(GET)
    server.step(time_passed=False)
    answer(server, sent_by(server)["c"])
    server.step(time_passed=False)
    assert future.result(timeout=0) == {"ok": True, "value": None}


def test_writes_that_arrive_while_a_follower_is_busy_go_out_together_when_it_answers():
    server = make_leader()
    server.submit(write(1))
    server.step(time_passed=False)
    first = sent_by(server)
    for number in (2, 3):
        server.submit(write(number))
        server.step(time_passed=False)
        assert sent_by(server) == {}
    answer(server, first["b"])
    server.step(time_passed=False)
    sent = sent_by(server)
    assert list(sent) == ["b"] and commands(sent["b"]) == [write(2), write(3)]


def test_a_read_that_arrives_while_a_follower_is_busy_goes_out_when_it_answers():
    server = make_leader()
    server.read(GET)
    server.step(time_passed=False)
    first = sent_by(server)
    late = server.read(GET)
    server.step(time_passed=False)
    answer(server, first["b"])
    server.step(time_passed=False)
    assert not late.done()
    answer(server, sent_by(server)["b"])
    server.step(time_passed=False)
    assert late.done()


def test_a_follower_that_never_answers_gets_one_message_and_then_only_heartbeats():
    server = make_leader()
    to_c = 0
    for number in range(20):
        server.submit(write(number))
        server.step(time_passed=False)
        sent = sent_by(server)
        to_c += "c" in sent
        answer(server, sent["b"])
        server.step(time_passed=False)
        assert sent_by(server) == {}
    assert to_c == 1
    heartbeats = []
    for _ in range(3):
        server.step()
        heartbeats += [message for receiver, message in server.transport.take_sent() if receiver == "c"]
    assert len(heartbeats) == 1 and len(heartbeats[0].entries) == 20


def test_a_follower_far_behind_catches_up_without_waiting_for_heartbeats():
    server = make_leader(max_entries_bytes=100)
    for number in range(10):
        server.submit(write(number))
    server.step(time_passed=False)
    received, messages = [], 0
    while sent := sent_by(server):
        messages += 1
        received += commands(sent["b"])
        answer(server, sent["b"])
        server.step(time_passed=False)
    assert received == [write(number) for number in range(10)] and messages > 2


def test_a_leader_with_nothing_new_sends_nothing_between_heartbeats():
    server = make_leader()
    for _ in range(50):
        server.step(time_passed=False)
    assert sent_by(server) == {}


def test_a_follower_sends_no_entries():
    server = make_leader()
    server.submit(write(1))
    server.transport.arriving.append(AppendEntries("b", "a", server.node.current_term + 1, 0, 0, (), 0))
    server.step(time_passed=False)
    server.transport.take_sent()
    server.step(time_passed=False)
    assert sent_by(server) == {}


def test_a_pbft_replica_that_works_without_time_passing_sends_no_status_and_changes_no_view():
    server = make_server("b", timeout=3, resend_interval=2)
    server.submit(FIRST)
    for _ in range(50):
        server.step(time_passed=False)
    assert server.replica.view == 0
    assert not any(isinstance(message.message, Status) for _, message in server.transport.take_sent())
    for _ in range(3):
        server.step()
    assert server.replica.view == 1


def test_a_replica_that_waits_for_a_state_asks_again_only_as_time_passes():
    server = make_server("b", fetch_interval=3)
    server.transport.arriving += [checkpoint(sender, 100, "a state") for sender in ("a", "c", "d")]
    fetches = []

    def step(time_passed):
        server.step(time_passed)
        fetches.append(sum(isinstance(message.message, Fetch) for _, message in server.transport.take_sent()))

    for _ in range(20):
        step(False)
    assert fetches == [1] + [0] * 19
    for _ in range(3):
        step(True)
    assert sum(fetches) == 2
