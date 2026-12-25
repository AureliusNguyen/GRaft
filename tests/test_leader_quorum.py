"""A leader that has not heard from a majority for one election timeout steps down, and any other leader stays."""

import random

import pytest

from graft.raft.messages import AppendEntriesResponse, PreVote, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.server import RaftServer
from graft.store.in_memory import MemoryStore
from graft.transport.base import Transport
from tests.cluster import Cluster
from tests.fakes import FakePersistence

TIMEOUT = 10
HEARTBEAT = 3
THREE = ("b", "c")
FIVE = ("b", "c", "d", "e")


class SilentTransport(Transport):
    def __init__(self):
        self.arriving = []

    def send_to(self, receiver, message):
        pass

    def receive(self):
        arrived, self.arriving = self.arriving, []
        return arrived


def make_leader(peers=THREE, pre_vote=False, seed=0, heartbeat=HEARTBEAT):
    settings = Settings("a", list(peers), election_timeout=TIMEOUT, heartbeat_interval=heartbeat, pre_vote=pre_vote)
    node = RaftNode(settings, random.Random(seed))
    return lead(node)


def lead(node):
    node.start_election()
    for peer in node.peers:
        node.handle(RequestVoteResponse(peer, "a", node.current_term, True))
    assert node.role == Role.LEADER
    return node


def answer(node, sender, success=True, match_index=0, term=None, heartbeat_round=0):
    term = node.current_term if term is None else term
    node.handle(AppendEntriesResponse(sender, "a", term, success, match_index, heartbeat_round))


def ticks_as_leader(node, limit=20 * TIMEOUT, before_tick=lambda tick: None):
    for tick in range(1, limit + 1):
        before_tick(tick)
        node.tick()
        if node.role != Role.LEADER:
            return tick
    return None


@pytest.mark.parametrize("peers", [("b",), THREE, FIVE])
def test_a_leader_nobody_answers_steps_down_after_one_election_timeout(peers):
    node = make_leader(peers)
    assert ticks_as_leader(node) == TIMEOUT
    assert node.role == Role.FOLLOWER
    assert node.leader_id is None
    assert node.current_term == 1
    assert node.voted_for == "a"


def test_stepping_down_keeps_the_log():
    node = make_leader()
    node.propose("one")
    before = node.log.entries_from(1)
    ticks_as_leader(node)
    assert node.log.entries_from(1) == before


def test_a_leader_that_steps_down_takes_no_more_work():
    node = make_leader()
    answer(node, "b", match_index=1)
    ticks_as_leader(node)
    assert node.propose("late") is None
    assert node.start_read() is None


@pytest.mark.parametrize("heartbeat", [HEARTBEAT, TIMEOUT // 2])
def test_a_leader_that_steps_down_sends_nothing_on_that_tick(heartbeat):
    node = make_leader(heartbeat=heartbeat)
    sent = [node.tick() for _ in range(TIMEOUT)]
    assert node.role == Role.FOLLOWER
    assert sent[-1] == []


@pytest.mark.parametrize("success", [True, False])
def test_one_answer_of_two_peers_in_every_timeout_is_enough(success):
    node = make_leader()
    assert ticks_as_leader(node, before_tick=lambda tick: tick % TIMEOUT == 5 and answer(node, "b", success)) is None


def test_different_peers_can_make_up_the_majority_each_time():
    node = make_leader()
    peers = iter("bcbcbcbcbcbcbcbcbcbcbcbc")
    assert ticks_as_leader(node, before_tick=lambda tick: tick % TIMEOUT == 5 and answer(node, next(peers))) is None


def test_one_peer_of_four_is_not_enough_however_often_it_answers():
    node = make_leader(FIVE)
    assert ticks_as_leader(node, before_tick=lambda tick: answer(node, "b")) == TIMEOUT


def test_two_peers_of_four_are_enough_and_need_not_answer_together():
    node = make_leader(FIVE)

    def before_tick(tick):
        if tick % TIMEOUT == 2:
            answer(node, "b")
        if tick % TIMEOUT == 9:
            answer(node, "e")

    assert ticks_as_leader(node, before_tick=before_tick) is None


def test_an_answer_counts_for_one_timeout_only():
    node = make_leader()
    assert ticks_as_leader(node, before_tick=lambda tick: tick == 5 and answer(node, "b")) == 2 * TIMEOUT


@pytest.mark.parametrize(
    "fields",
    [{"term": 0}, {"match_index": 10**9}, {"heartbeat_round": 10**9}, {"sender": "stranger"}],
)
def test_an_answer_that_is_not_believed_does_not_count(fields):
    node = make_leader()
    fields = {"sender": "b", **fields}
    assert ticks_as_leader(node, before_tick=lambda tick: answer(node, **fields)) == TIMEOUT


def test_answers_from_an_earlier_time_as_leader_do_not_count():
    node = make_leader()
    ticks_as_leader(node, limit=TIMEOUT - 1)
    answer(node, "b")
    node.catch_up(5)
    lead(node)
    assert ticks_as_leader(node) == TIMEOUT


def test_a_node_that_is_alone_leads_forever():
    assert ticks_as_leader(make_leader(())) is None


def test_a_removed_member_does_not_count_even_if_it_answered_before():
    node = make_leader(FIVE)
    for peer in ("b", "c"):
        answer(node, peer, match_index=1)
    assert ticks_as_leader(node, limit=TIMEOUT) is None
    for peer in ("b", "e"):
        answer(node, peer, match_index=1)
    assert node.propose_configuration(["a", "b", "c", "d"]) == 2
    assert ticks_as_leader(node) == TIMEOUT


def test_a_leader_that_steps_down_waits_a_full_timeout_before_it_runs_again():
    waits = set()
    for seed in range(40):
        node = make_leader(seed=seed)
        ticks_as_leader(node)
        ticks = 0
        while node.role == Role.FOLLOWER:
            node.tick()
            ticks += 1
        waits.add(ticks)
    assert min(waits) >= TIMEOUT and max(waits) <= 2 * TIMEOUT and len(waits) > 3


def test_with_pre_vote_a_cut_off_leader_never_raises_its_term():
    node = make_leader(pre_vote=True)
    for _ in range(20 * TIMEOUT):
        node.tick()
    assert node.role == Role.PRE_CANDIDATE
    assert node.current_term == 1


def test_a_leader_that_stepped_down_helps_another_node_to_lead():
    node = make_leader(pre_vote=True)
    request = PreVote("b", "a", 2, node.log.last_index, node.log.last_term)
    [refused] = node.handle(request)
    ticks_as_leader(node)
    [granted] = node.handle(request)
    assert (refused.vote_granted, granted.vote_granted) == (False, True)


def make_server():
    server = RaftServer(make_leader(), SilentTransport(), MemoryStore(), FakePersistence())
    server.transport.arriving.append(AppendEntriesResponse("b", "a", 1, True, 1))
    server.step()
    assert server.node.commit_index == 1
    return server


def test_a_server_cut_off_refuses_its_reads_and_every_later_request():
    server = make_server()
    waiting_read = server.read({"op": "get", "key": "x"})
    waiting_write = server.submit({"op": "set", "key": "x", "value": 1})
    for _ in range(2 * TIMEOUT):
        server.step()
    assert waiting_read.result(timeout=0)["error"] == "not_leader"
    assert not waiting_write.done()
    later = [server.read({"op": "get", "key": "x"}), server.submit({"op": "delete", "key": "x"})]
    server.step()
    assert [future.result(timeout=0) for future in later] == [{"ok": False, "error": "not_leader", "leader": None}] * 2
    assert server.status["role"] != "leader"


@pytest.mark.parametrize("node_ids", [("a", "b", "c"), ("a", "b", "c", "d", "e")])
def test_a_cluster_drops_a_cut_off_leader_and_takes_it_back_quietly(node_ids):
    for seed in range(15):
        cluster = Cluster(node_ids, seed, pre_vote=True)
        assert cluster.run_until(cluster.is_stable, 40 * TIMEOUT), f"seed {seed}"
        [old] = cluster.leaders()
        old_term = cluster.nodes[old].current_term
        cluster.partition((old,), tuple(node_id for node_id in node_ids if node_id != old))
        replaced = lambda: len(cluster.leaders()) == 1 and cluster.leaders() != [old]
        assert cluster.run_until(replaced, 20 * TIMEOUT), f"seed {seed}"
        cluster.run(5 * TIMEOUT)
        [new] = cluster.leaders()
        new_term = cluster.nodes[new].current_term
        assert cluster.nodes[old].current_term == old_term
        cluster.heal()
        assert cluster.run_until(cluster.is_stable, 20 * TIMEOUT), f"seed {seed}"
        assert cluster.leaders() == [new] and cluster.nodes[new].current_term == new_term, f"seed {seed}"


def test_a_healthy_cluster_keeps_its_leader():
    for seed in range(10):
        cluster = Cluster(("a", "b", "c"), seed, drop_rate=0.1, max_delay=2, pre_vote=True)
        assert cluster.run_until(cluster.is_stable, 40 * TIMEOUT), f"seed {seed}"
        [leader] = cluster.leaders()
        cluster.run(20 * TIMEOUT)
        assert cluster.leaders() == [leader], f"seed {seed}"
