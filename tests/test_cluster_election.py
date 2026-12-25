"""Whole clusters elect exactly one leader per term, also when nodes stop and the network fails."""

import random

import pytest

from graft.raft.node import Role
from tests.cluster import ELECTION_TIMEOUT, Cluster

THREE = ("a", "b", "c")
FIVE = ("a", "b", "c", "d", "e")
SETTLE = 50 * ELECTION_TIMEOUT


def settled_cluster(node_ids, seed, **network):
    cluster = Cluster(node_ids, seed, **network)
    assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}: no stable leader"
    return cluster


def the_leader(cluster):
    [leader] = cluster.leaders()
    return leader


def the_term(cluster):
    return cluster.nodes[the_leader(cluster)].current_term


@pytest.mark.parametrize("node_ids", [THREE, FIVE, ("a", "b"), ("a", "b", "c", "d")])
def test_a_healthy_cluster_elects_one_leader(node_ids):
    for seed in range(100):
        cluster = settled_cluster(node_ids, seed)
        assert len(cluster.leaders()) == 1


def test_a_single_node_elects_itself():
    cluster = settled_cluster(("a",), seed=0)
    assert cluster.leaders() == ["a"]


def test_different_seeds_elect_different_leaders():
    winners = {the_leader(settled_cluster(THREE, seed)) for seed in range(60)}
    assert winners == set(THREE)


def test_the_same_seed_replays_the_same_election():
    for seed in range(10):
        first, second = settled_cluster(FIVE, seed), settled_cluster(FIVE, seed)
        assert the_leader(first) == the_leader(second)
        assert the_term(first) == the_term(second)
        assert first.network.now == second.network.now


@pytest.mark.parametrize("node_ids", [THREE, FIVE])
def test_a_leader_keeps_its_cluster_quiet(node_ids):
    for seed in range(30):
        cluster = settled_cluster(node_ids, seed)
        leader, term = the_leader(cluster), the_term(cluster)
        for _ in range(30 * ELECTION_TIMEOUT):
            cluster.step()
            assert cluster.leaders() == [leader], f"seed {seed}"
            assert the_term(cluster) == term, f"seed {seed}"
        assert cluster.is_stable()


@pytest.mark.parametrize("node_ids", [THREE, FIVE])
def test_a_new_leader_takes_over_when_the_leader_stops(node_ids):
    for seed in range(60):
        cluster = settled_cluster(node_ids, seed)
        old_leader, old_term = the_leader(cluster), the_term(cluster)
        cluster.stop(old_leader)
        assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}"
        assert the_leader(cluster) != old_leader
        assert the_term(cluster) > old_term


def test_a_returning_old_leader_becomes_a_follower():
    for seed in range(60):
        cluster = settled_cluster(THREE, seed)
        old_leader = the_leader(cluster)
        cluster.stop(old_leader)
        assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}"
        new_leader, new_term = the_leader(cluster), the_term(cluster)

        cluster.start(old_leader)
        assert cluster.nodes[old_leader].role == Role.LEADER
        assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}"
        assert cluster.nodes[old_leader].role == Role.FOLLOWER
        assert the_leader(cluster) == new_leader
        assert the_term(cluster) == new_term


def test_leaders_can_be_lost_again_and_again():
    for seed in range(20):
        cluster = settled_cluster(FIVE, seed)
        for _ in range(6):
            stopped = the_leader(cluster)
            cluster.stop(stopped)
            assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}"
            cluster.start(stopped)
            assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}"


@pytest.mark.parametrize("node_ids, stopped", [(THREE, ("b", "c")), (FIVE, ("c", "d", "e"))])
def test_a_minority_never_elects_a_leader(node_ids, stopped):
    for seed in range(20):
        cluster = Cluster(node_ids, seed)
        for node_id in stopped:
            cluster.stop(node_id)
        for _ in range(100 * ELECTION_TIMEOUT):
            cluster.step()
            assert cluster.leaders() == [], f"seed {seed}"


def test_a_leader_appears_once_a_majority_is_back():
    for seed in range(20):
        cluster = Cluster(FIVE, seed)
        for node_id in ("c", "d", "e"):
            cluster.stop(node_id)
        cluster.run(20 * ELECTION_TIMEOUT)
        assert cluster.leaders() == []
        cluster.start("c")
        assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}"


def test_exactly_half_is_not_a_majority():
    for seed in range(20):
        cluster = Cluster(("a", "b", "c", "d"), seed)
        cluster.partition(("a", "b"), ("c", "d"))
        for _ in range(100 * ELECTION_TIMEOUT):
            cluster.step()
            assert cluster.leaders() == [], f"seed {seed}"


def test_an_isolated_follower_never_becomes_leader():
    for seed in range(40):
        cluster = settled_cluster(THREE, seed)
        leader, term = the_leader(cluster), the_term(cluster)
        isolated = next(node_id for node_id in THREE if node_id != leader)
        rest = tuple(node_id for node_id in THREE if node_id != isolated)
        cluster.partition((isolated,), rest)
        for _ in range(30 * ELECTION_TIMEOUT):
            cluster.step()
            assert cluster.leaders() == [leader], f"seed {seed}"
        assert cluster.nodes[leader].current_term == term
        assert cluster.nodes[isolated].current_term > term


def test_the_cluster_settles_again_after_an_isolated_follower_returns():
    for seed in range(40):
        cluster = settled_cluster(THREE, seed)
        leader, term = the_leader(cluster), the_term(cluster)
        isolated = next(node_id for node_id in THREE if node_id != leader)
        rest = tuple(node_id for node_id in THREE if node_id != isolated)
        cluster.partition((isolated,), rest)
        cluster.run(10 * ELECTION_TIMEOUT)
        cluster.heal()
        assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}"
        assert the_term(cluster) > term


def test_the_majority_replaces_an_isolated_leader():
    for seed in range(40):
        cluster = settled_cluster(FIVE, seed)
        old_leader, old_term = the_leader(cluster), the_term(cluster)
        rest = tuple(node_id for node_id in FIVE if node_id != old_leader)
        cluster.partition((old_leader,), rest)

        def majority_has_a_new_leader():
            return any(leader != old_leader for leader in cluster.leaders())

        assert cluster.run_until(majority_has_a_new_leader, SETTLE), f"seed {seed}"
        [new_leader] = [leader for leader in cluster.leaders() if leader != old_leader]
        assert cluster.nodes[new_leader].current_term > old_term
        assert cluster.run_until(lambda: cluster.leaders() == [new_leader], SETTLE), f"seed {seed}"

        cluster.heal()
        assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}"
        assert cluster.nodes[old_leader].role == Role.FOLLOWER


def test_a_leader_is_elected_although_messages_get_lost():
    for seed in range(40):
        cluster = Cluster(FIVE, seed, drop_rate=0.3)
        assert cluster.run_until(cluster.is_stable, 20 * SETTLE), f"seed {seed}"


def test_a_leader_is_elected_although_messages_arrive_late_and_out_of_order():
    for seed in range(40):
        cluster = Cluster(FIVE, seed, max_delay=4)
        assert cluster.run_until(cluster.is_stable, 20 * SETTLE), f"seed {seed}"


@pytest.mark.parametrize("node_ids", [THREE, FIVE])
def test_safety_holds_when_messages_take_longer_than_an_election(node_ids):
    for seed in range(150):
        cluster = Cluster(node_ids, seed, drop_rate=0.2, max_delay=3 * ELECTION_TIMEOUT)
        try:
            cluster.run(60 * ELECTION_TIMEOUT)
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: {error}") from error


def cause_trouble(cluster, rng):
    node_ids = list(cluster.nodes)
    action = rng.choice(["stop", "start", "partition", "heal"])
    if action == "stop":
        cluster.stop(rng.choice(node_ids))
    elif action == "start":
        cluster.start(rng.choice(node_ids))
    elif action == "partition":
        rng.shuffle(node_ids)
        cut = rng.randint(1, len(node_ids) - 1)
        cluster.partition(tuple(node_ids[:cut]), tuple(node_ids[cut:]))
    else:
        cluster.heal()


def test_safety_holds_under_random_failures_and_the_cluster_recovers():
    for seed in range(40):
        cluster = Cluster(FIVE, seed, drop_rate=0.1, max_delay=3)
        rng = random.Random(seed)
        try:
            for step in range(150 * ELECTION_TIMEOUT):
                if step % (2 * ELECTION_TIMEOUT) == 0:
                    cause_trouble(cluster, rng)
                cluster.step()
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: {error}") from error

        cluster.heal()
        for node_id in FIVE:
            cluster.start(node_id)
        cluster.network.drop_rate = 0.0
        assert cluster.run_until(cluster.is_stable, 20 * SETTLE), f"seed {seed}: did not recover"
