"""A node ignores messages that cannot be meant for it or cannot be true, so one bad message never disables it."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVote, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.server import RaftServer
from graft.store.in_memory import MemoryStore
from graft.transport.base import Transport
from tests.cluster import ELECTION_TIMEOUT, Cluster
from tests.fakes import FakePersistence

TIMEOUT = 10
HEARTBEAT = 3


def make_node(peers=("b", "c")):
    return RaftNode(
        Settings(
            node_id="a",
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
        ),
        rng=random.Random(0),
    )


def make_leader(peers=("b", "c")):
    node = make_node(peers)
    while node.role == Role.FOLLOWER:
        node.tick()
    node.handle(RequestVoteResponse(sender=peers[0], receiver="a", term=node.current_term, vote_granted=True))
    assert node.role == Role.LEADER
    return node


def make_candidate():
    node = make_node()
    while node.role == Role.FOLLOWER:
        node.tick()
    assert node.role == Role.CANDIDATE
    return node


def snapshot(node):
    return (
        node.role,
        node.current_term,
        node.voted_for,
        node.leader_id,
        tuple(node.log.entries_from(1)),
        node.commit_index,
        dict(node.next_index),
        dict(node.match_index),
        set(node.votes_received),
    )


def four_kinds(sender, receiver, term):
    return [
        RequestVote(sender=sender, receiver=receiver, term=term, last_log_index=50, last_log_term=term),
        RequestVoteResponse(sender=sender, receiver=receiver, term=term, vote_granted=True),
        AppendEntries(
            sender=sender,
            receiver=receiver,
            term=term,
            prev_log_index=0,
            prev_log_term=0,
            entries=(LogEntry(term, "forged"),),
            leader_commit=1,
        ),
        AppendEntriesResponse(sender=sender, receiver=receiver, term=term, success=True, match_index=1),
    ]


BUILDERS = {"follower": make_node, "candidate": make_candidate, "leader": make_leader}


@pytest.mark.parametrize("role", list(BUILDERS))
@pytest.mark.parametrize("kind", range(4))
@pytest.mark.parametrize("term", [0, 1, 99])
def test_a_message_from_a_node_outside_the_cluster_is_ignored(role, kind, term):
    node = BUILDERS[role]()
    before = snapshot(node)
    assert node.handle(four_kinds("zzz", "a", term)[kind]) == []
    assert snapshot(node) == before


@pytest.mark.parametrize("role", list(BUILDERS))
@pytest.mark.parametrize("kind", range(4))
@pytest.mark.parametrize("receiver", ["b", "zzz", ""])
def test_a_message_addressed_to_another_node_is_ignored(role, kind, receiver):
    node = BUILDERS[role]()
    before = snapshot(node)
    assert node.handle(four_kinds("b", receiver, 99)[kind]) == []
    assert snapshot(node) == before


@pytest.mark.parametrize("role", list(BUILDERS))
@pytest.mark.parametrize("kind", range(4))
def test_a_message_that_claims_to_come_from_the_node_itself_is_ignored(role, kind):
    node = BUILDERS[role]()
    before = snapshot(node)
    assert node.handle(four_kinds("a", "a", 99)[kind]) == []
    assert snapshot(node) == before


def test_a_stranger_with_a_high_term_cannot_push_a_leader_out():
    node = make_leader()
    for kind in range(4):
        node.handle(four_kinds("zzz", "a", 1000)[kind])
    assert node.role == Role.LEADER
    assert node.current_term == 1


def test_a_stranger_cannot_reset_a_followers_election_timer():
    node = make_node()
    elected_after = None
    for tick in range(1, 3 * TIMEOUT):
        node.handle(four_kinds("zzz", "a", 5)[2])
        if node.tick():
            elected_after = tick
            break
    assert elected_after is not None and elected_after <= 2 * TIMEOUT
    assert node.current_term == 1


def test_a_stranger_cannot_win_an_election_for_a_candidate():
    node = make_candidate()
    for sender in ("x", "y", "z", "zzz"):
        node.handle(RequestVoteResponse(sender=sender, receiver="a", term=node.current_term, vote_granted=True))
    assert node.role == Role.CANDIDATE


def test_messages_from_real_peers_are_still_handled():
    node = make_node()
    answer = node.handle(RequestVote(sender="c", receiver="a", term=1, last_log_index=0, last_log_term=0))
    assert answer == [RequestVoteResponse(sender="a", receiver="c", term=1, vote_granted=True)]


@pytest.mark.parametrize("claimed", [2, 3, 50, 10**9])
def test_a_confirmation_of_entries_the_leader_does_not_have_is_ignored(claimed):
    node = make_leader()
    assert node.log.last_index == 1
    before = snapshot(node)
    answer = node.handle(
        AppendEntriesResponse(sender="b", receiver="a", term=1, success=True, match_index=claimed)
    )
    assert answer == []
    assert snapshot(node) == before


def test_a_leader_keeps_working_after_an_impossible_confirmation():
    node = make_leader()
    node.handle(AppendEntriesResponse(sender="b", receiver="a", term=1, success=True, match_index=10**9))
    sent = []
    for _ in range(4 * HEARTBEAT):
        sent += node.tick()
        node.handle(AppendEntriesResponse(sender="b", receiver="a", term=1, success=True, match_index=0))
    assert len(sent) == 8
    assert all(message.entries == (LogEntry(1, None),) for message in sent)
    node.handle(AppendEntriesResponse(sender="b", receiver="a", term=1, success=True, match_index=1))
    assert node.commit_index == 1


def test_a_confirmation_of_exactly_the_last_entry_is_accepted():
    node = make_leader()
    assert node.propose("x") == 2
    node.handle(AppendEntriesResponse(sender="b", receiver="a", term=1, success=True, match_index=2))
    assert node.match_index["b"] == 2
    assert node.commit_index == 2


def test_a_refusal_is_handled_whatever_number_it_carries():
    node = make_leader()
    answer = node.handle(
        AppendEntriesResponse(sender="b", receiver="a", term=1, success=False, match_index=10**9)
    )
    assert len(answer) == 1 and answer[0].receiver == "b"
    assert answer[0].entries == (LogEntry(1, None),)


def test_something_that_is_not_a_message_at_all_is_still_an_error():
    node = make_node()
    for garbage in ("text", None, 5, {"sender": "b", "receiver": "a"}):
        with pytest.raises(TypeError):
            node.handle(garbage)


class ScriptedTransport(Transport):
    def __init__(self):
        self.arriving = []
        self.sent = []

    def send_to(self, receiver, message):
        self.sent.append(message)

    def receive(self):
        arrived, self.arriving = self.arriving, []
        return arrived


def test_forged_messages_do_not_put_a_server_into_repair():
    node = make_leader()
    persistence = FakePersistence()
    server = RaftServer(node, ScriptedTransport(), MemoryStore(), persistence)
    server.step()
    saves = len(persistence.saves)
    server.transport.sent.clear()
    for _ in range(4 * HEARTBEAT):
        server.transport.arriving += four_kinds("zzz", "a", 99) + four_kinds("b", "c", 99)
        server.transport.arriving.append(
            AppendEntriesResponse(sender="b", receiver="a", term=1, success=True, match_index=10**9)
        )
        server.transport.arriving.append(
            AppendEntriesResponse(sender="b", receiver="a", term=1, success=True, match_index=0)
        )
        server.step()
    assert server.failure is None
    assert server.status["health"] == "ok"
    assert server.node.role == Role.LEADER and server.node.current_term == 1
    assert len(persistence.saves) == saves
    assert len(server.transport.sent) == 16
    assert {message.receiver for message in server.transport.sent} == {"b", "c"}


def forged_for(cluster, rng):
    node_ids = list(cluster.node_ids)
    receiver = rng.choice(node_ids)
    term = rng.choice([0, 1, 5, 500])
    choice = rng.random()
    if choice < 0.4:
        return rng.choice(four_kinds("intruder", receiver, term))
    if choice < 0.7:
        return rng.choice(four_kinds(rng.choice(node_ids), "nobody", term))
    sender = rng.choice([node_id for node_id in node_ids if node_id != receiver])
    return AppendEntriesResponse(
        sender=sender,
        receiver=receiver,
        term=cluster.nodes[receiver].current_term,
        success=True,
        match_index=rng.choice([10**6, 10**9]),
    )


@pytest.mark.parametrize("node_ids", [("a", "b", "c"), ("a", "b", "c", "d", "e")])
def test_a_cluster_flooded_with_forged_messages_stays_healthy_and_correct(node_ids):
    for seed in range(15):
        cluster = Cluster(node_ids, seed)
        rng = random.Random(seed)
        try:
            for step in range(40 * ELECTION_TIMEOUT):
                for _ in range(3):
                    forged = forged_for(cluster, rng)
                    cluster.network.send(forged.sender, forged.receiver, forged)
                if step % 5 == 0:
                    cluster.propose({"op": "set", "key": "x", "value": step})
                cluster.step()
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: {error}") from error
        assert cluster.failed == set(), f"seed {seed}: {cluster.failed} went into repair"
        assert max(node.current_term for node in cluster.nodes.values()) < 500, f"seed {seed}"
        final = None
        for _ in range(50 * ELECTION_TIMEOUT):
            final = final or cluster.propose({"op": "set", "key": "x", "value": "final"})
            cluster.step()
            if final and cluster.everyone_applied(final):
                break
        assert final and cluster.everyone_applied(final), f"seed {seed}: the cluster made no progress"
        assert cluster.data() == {node_id: {"x": "final"} for node_id in node_ids}, f"seed {seed}"
