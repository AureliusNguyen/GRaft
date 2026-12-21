"""Whole clusters with PreVote still elect and replace leaders, and a node that was cut off comes back without forcing an election."""

import pytest

from graft.raft.messages import PreVote, RequestVote
from graft.raft.node import Role
from tests.cluster import ELECTION_TIMEOUT, Cluster
from tests.test_cluster_snapshots import apply_everywhere, new_cluster, run_with_trouble, set_command, settle, the_leader, write

THREE = ("a", "b", "c")
FIVE = ("a", "b", "c", "d", "e")
SETTLE = 50 * ELECTION_TIMEOUT
AWAY = 30 * ELECTION_TIMEOUT


def a_follower(cluster):
    leader = the_leader(cluster)
    return next(node_id for node_id in cluster.node_ids if node_id != leader)


def cut_off(cluster, node_id):
    cluster.partition((node_id,), tuple(other for other in cluster.node_ids if other != node_id))


@pytest.mark.parametrize("node_ids", [THREE, FIVE])
def test_a_cluster_with_pre_vote_elects_one_leader(node_ids):
    for seed in range(20):
        cluster = Cluster(node_ids, seed, pre_vote=True)
        settle(cluster, seed)
        assert all(node.pre_vote for node in cluster.nodes.values())
        write(cluster, seed, set_command("x", seed))
        assert cluster.data() == {node_id: {"x": seed} for node_id in node_ids}


@pytest.mark.parametrize("node_ids", [THREE, FIVE])
def test_a_cluster_with_pre_vote_replaces_a_leader_that_stopped(node_ids):
    for seed in range(15):
        cluster = Cluster(node_ids, seed, pre_vote=True)
        settle(cluster, seed)
        old_leader = the_leader(cluster)
        old_term = cluster.nodes[old_leader].current_term
        cluster.stop(old_leader)
        settle(cluster, seed)
        new_leader = the_leader(cluster)
        assert new_leader != old_leader
        assert cluster.nodes[new_leader].current_term > old_term
        write(cluster, seed, set_command("x", seed))


@pytest.mark.parametrize("node_ids", [THREE, FIVE])
def test_a_node_that_was_cut_off_keeps_its_term_and_does_not_unseat_the_leader(node_ids):
    for seed in range(15):
        cluster = Cluster(node_ids, seed, pre_vote=True)
        settle(cluster, seed)
        write(cluster, seed, set_command("x", "before"))
        leader, away = the_leader(cluster), a_follower(cluster)
        term = cluster.nodes[leader].current_term

        cut_off(cluster, away)
        cluster.run(AWAY)
        assert cluster.nodes[away].current_term == term, f"seed {seed}: the cut off node raised its term"
        assert cluster.nodes[away].role in (Role.FOLLOWER, Role.PRE_CANDIDATE)
        last = cluster.propose(set_command("x", "during"))

        cluster.heal()
        cluster.run(AWAY)
        assert the_leader(cluster) == leader, f"seed {seed}: the leader was unseated"
        assert all(node.current_term == term for node in cluster.nodes.values()), f"seed {seed}: the term changed"
        apply_everywhere(cluster, last, seed)
        assert cluster.data() == {node_id: {"x": "during"} for node_id in node_ids}


def test_without_pre_vote_the_same_node_comes_back_with_a_higher_term_and_forces_an_election():
    disturbed = 0
    for seed in range(15):
        cluster = Cluster(THREE, seed)
        settle(cluster, seed)
        leader, away = the_leader(cluster), a_follower(cluster)
        term = cluster.nodes[leader].current_term
        cut_off(cluster, away)
        cluster.run(AWAY)
        assert cluster.nodes[away].current_term > term + 5
        cluster.heal()
        cluster.run(AWAY)
        settle(cluster, seed)
        disturbed += cluster.nodes[the_leader(cluster)].current_term > term
    assert disturbed == 15


def test_a_leader_that_was_cut_off_is_replaced_and_follows_when_it_comes_back():
    for seed in range(15):
        cluster = Cluster(THREE, seed, pre_vote=True)
        settle(cluster, seed)
        old_leader = the_leader(cluster)
        cut_off(cluster, old_leader)
        rest = [node_id for node_id in THREE if node_id != old_leader]
        assert cluster.run_until(lambda: any(cluster.nodes[node_id].role == Role.LEADER for node_id in rest), SETTLE), f"seed {seed}"
        cluster.heal()
        settle(cluster, seed)
        assert the_leader(cluster) != old_leader
        write(cluster, seed, set_command("x", seed))


def test_no_node_raises_its_term_while_no_majority_can_be_reached(tmp_path):
    for seed in range(8):
        cluster = new_cluster(tmp_path, THREE, seed, threshold=None, pre_vote=True)
        settle(cluster, seed)
        term = max(node.current_term for node in cluster.nodes.values())
        cluster.partition(("a",), ("b",), ("c",))
        cluster.run(AWAY)
        assert all(node.current_term == term for node in cluster.nodes.values()), f"seed {seed}"
        asked = [message for step, message in cluster.sent_log if isinstance(message, PreVote)]
        assert len(asked) > 10
        real = [message for step, message in cluster.sent_log if isinstance(message, RequestVote) and message.term > term]
        assert real == []
        cluster.heal()
        settle(cluster, seed)
        write(cluster, seed, set_command("x", seed))


@pytest.mark.parametrize(
    "node_ids, max_delay, threshold, seeds",
    [(THREE, 3, None, 12), (THREE, 3, 4, 10), (FIVE, 3, 5, 8), (FIVE, 2 * ELECTION_TIMEOUT, None, 6)],
)
def test_no_write_is_lost_or_changed_under_network_trouble_with_pre_vote(node_ids, max_delay, threshold, seeds):
    for seed in range(seeds):
        cluster = Cluster(node_ids, seed, drop_rate=0.1, max_delay=max_delay, snapshot_threshold=threshold, pre_vote=True)
        run_with_trouble(cluster, seed, crashes=False)


@pytest.mark.parametrize("node_ids, max_delay, threshold, seeds", [(THREE, 3, 4, 8), (FIVE, 3, None, 6)])
def test_no_promise_is_broken_under_random_crashes_with_pre_vote(tmp_path, node_ids, max_delay, threshold, seeds):
    for seed in range(seeds):
        cluster = new_cluster(tmp_path, node_ids, seed, threshold=threshold, drop_rate=0.1, max_delay=max_delay, pre_vote=True)
        run_with_trouble(cluster, seed, crashes=True)
