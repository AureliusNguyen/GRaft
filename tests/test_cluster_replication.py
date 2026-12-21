"""Whole clusters bring every log in line with the leader's, also when nodes stop and the network fails."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.node import Role
from tests.cluster import ELECTION_TIMEOUT, Cluster

THREE = ("a", "b", "c")
FIVE = ("a", "b", "c", "d", "e")
SETTLE = 50 * ELECTION_TIMEOUT


def settled_cluster(node_ids, seed, **network):
    cluster = Cluster(node_ids, seed, **network)
    assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}: no stable leader"
    catch_up(cluster, seed)
    return cluster


def the_leader(cluster):
    [leader] = cluster.leaders()
    return leader


def last_index(cluster):
    return cluster.nodes[the_leader(cluster)].log.last_index


def propose_all(cluster, commands):
    for command in commands:
        assert cluster.propose(command) is not None


def converge(cluster, seed, limit=SETTLE):
    assert cluster.run_until(cluster.has_converged, limit), (
        f"seed {seed}: logs did not converge: {cluster.logs()}"
    )


def catch_up(cluster, seed, limit=SETTLE):
    assert cluster.run_until(cluster.followers_hold_the_leaders_log, limit), (
        f"seed {seed}: followers did not catch up: {cluster.logs()}"
    )


def converge_after_a_fresh_command(cluster, seed, limit=SETTLE):
    catch_up(cluster, seed, limit)
    assert cluster.propose("fresh") is not None
    converge(cluster, seed, limit)


def commands_in(log):
    return [entry.command for entry in log if entry.command is not None]


@pytest.mark.parametrize("node_ids", [THREE, FIVE])
def test_every_node_ends_up_with_the_leaders_log(node_ids):
    for seed in range(60):
        cluster = settled_cluster(node_ids, seed)
        leader = the_leader(cluster)
        term = cluster.nodes[leader].current_term
        empty = cluster.nodes[leader].log.entries_from(1)
        assert empty[-1] == LogEntry(term, None) and commands_in(empty) == [], f"seed {seed}"
        propose_all(cluster, ["one", "two", "three"])
        converge(cluster, seed)
        expected = empty + [LogEntry(term, "one"), LogEntry(term, "two"), LogEntry(term, "three")]
        assert cluster.logs() == {node_id: expected for node_id in node_ids}, f"seed {seed}"


def test_commands_proposed_over_time_arrive_in_order():
    for seed in range(30):
        cluster = settled_cluster(FIVE, seed)
        first = last_index(cluster) + 1
        for number in range(20):
            assert cluster.propose(f"cmd{number}") == first + number
            cluster.run(2)
        converge(cluster, seed)
        for log in cluster.logs().values():
            assert commands_in(log) == [f"cmd{number}" for number in range(20)], f"seed {seed}"


def test_replication_does_not_cause_elections():
    for seed in range(30):
        cluster = settled_cluster(THREE, seed)
        leader, term = the_leader(cluster), cluster.nodes[the_leader(cluster)].current_term
        for number in range(30):
            cluster.propose(f"cmd{number}")
            cluster.step()
            assert cluster.leaders() == [leader], f"seed {seed}"
        assert cluster.nodes[leader].current_term == term


def test_only_the_leader_accepts_commands():
    cluster = settled_cluster(THREE, seed=0)
    leader = the_leader(cluster)
    before = cluster.logs()
    for node_id, node in cluster.nodes.items():
        if node_id != leader:
            assert node.propose("ignored") is None
    cluster.run(5 * ELECTION_TIMEOUT)
    assert cluster.logs() == before
    assert all(commands_in(log) == [] for log in cluster.logs().values())


def test_a_cluster_with_no_leader_accepts_nothing():
    cluster = Cluster(THREE, seed=0)
    assert cluster.propose("too early") is None


@pytest.mark.parametrize("node_ids", [THREE, FIVE])
def test_a_stopped_follower_catches_up_when_it_returns(node_ids):
    for seed in range(40):
        cluster = settled_cluster(node_ids, seed)
        leader = the_leader(cluster)
        behind = next(node_id for node_id in node_ids if node_id != leader)
        cluster.stop(behind)
        before = last_index(cluster)
        propose_all(cluster, [f"cmd{number}" for number in range(10)])
        cluster.run(3 * ELECTION_TIMEOUT)
        assert cluster.nodes[behind].log.last_index == before

        cluster.start(behind)
        converge(cluster, seed)
        assert cluster.nodes[behind].log.last_index == before + 10, f"seed {seed}"
        assert the_leader(cluster) == leader, f"seed {seed}"


def test_a_follower_that_missed_several_rounds_catches_up():
    for seed in range(40):
        cluster = settled_cluster(FIVE, seed)
        leader = the_leader(cluster)
        behind = next(node_id for node_id in FIVE if node_id != leader)
        before = last_index(cluster)
        for round_number in range(4):
            cluster.stop(behind)
            propose_all(cluster, [f"round{round_number}-{number}" for number in range(3)])
            cluster.run(2 * ELECTION_TIMEOUT)
            cluster.start(behind)
            propose_all(cluster, [f"round{round_number}-live"])
            converge(cluster, seed)
        assert cluster.nodes[behind].log.last_index == before + 16, f"seed {seed}"


def test_a_new_leader_repairs_a_follower_that_missed_entries():
    for seed in range(40):
        cluster = settled_cluster(FIVE, seed)
        first_leader = the_leader(cluster)
        behind = next(node_id for node_id in FIVE if node_id != first_leader)
        cluster.stop(behind)
        before = last_index(cluster)
        propose_all(cluster, [f"cmd{number}" for number in range(6)])
        converge(cluster, seed)

        cluster.stop(first_leader)
        assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}"
        elected = cluster.nodes[the_leader(cluster)].log.entries_from(before + 7)
        assert elected and commands_in(elected) == [], f"seed {seed}"
        cluster.start(behind)
        converge(cluster, seed)
        assert cluster.nodes[behind].log.last_index == before + 6 + len(elected), f"seed {seed}"
        missed = cluster.nodes[behind].log.entries_from(before + 1)[:6]
        assert commands_in(missed) == [f"cmd{number}" for number in range(6)], f"seed {seed}"


def test_logs_converge_after_the_leader_is_replaced():
    for seed in range(40):
        cluster = settled_cluster(FIVE, seed)
        propose_all(cluster, ["one", "two"])
        converge(cluster, seed)

        old_leader = the_leader(cluster)
        cluster.stop(old_leader)
        assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}"
        propose_all(cluster, ["three", "four"])
        converge(cluster, seed)

        cluster.start(old_leader)
        converge(cluster, seed)
        for log in cluster.logs().values():
            assert commands_in(log) == ["one", "two", "three", "four"], f"seed {seed}"


def test_entries_only_an_isolated_leader_holds_are_replaced_when_it_returns():
    for seed in range(40):
        cluster = settled_cluster(FIVE, seed)
        propose_all(cluster, ["shared"])
        converge(cluster, seed)

        old_leader = the_leader(cluster)
        rest = tuple(node_id for node_id in FIVE if node_id != old_leader)
        cluster.partition((old_leader,), rest)
        for command in ("lost1", "lost2", "lost3"):
            assert cluster.nodes[old_leader].propose(command) is not None

        def majority_has_a_new_leader():
            return any(leader != old_leader for leader in cluster.leaders())

        assert cluster.run_until(majority_has_a_new_leader, SETTLE), f"seed {seed}"
        propose_all(cluster, ["kept1", "kept2"])
        cluster.run(3 * ELECTION_TIMEOUT)
        assert commands_in(cluster.nodes[old_leader].log.entries_from(1)) == [
            "shared", "lost1", "lost2", "lost3",
        ]

        cluster.heal()
        converge(cluster, seed)
        for log in cluster.logs().values():
            assert commands_in(log) == ["shared", "kept1", "kept2"], f"seed {seed}"


def test_logs_converge_through_repeated_leader_changes():
    for seed in range(20):
        cluster = settled_cluster(FIVE, seed)
        for round_number in range(5):
            propose_all(cluster, [f"round{round_number}-a", f"round{round_number}-b"])
            cluster.run(rng_steps(seed, round_number))
            stopped = the_leader(cluster) if cluster.leaders() else None
            if stopped:
                cluster.stop(stopped)
            assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}"
            if stopped:
                cluster.start(stopped)
            catch_up(cluster, seed)
        converge_after_a_fresh_command(cluster, seed)


def rng_steps(seed, round_number):
    return random.Random(f"{seed}/{round_number}").randint(0, 6)


def test_logs_converge_although_messages_get_lost():
    for seed in range(30):
        cluster = Cluster(FIVE, seed, drop_rate=0.3)
        assert cluster.run_until(cluster.is_stable, 20 * SETTLE), f"seed {seed}"
        for number in range(10):
            cluster.propose(f"cmd{number}")
            cluster.run(3)
        cluster.network.drop_rate = 0.0
        converge_after_a_fresh_command(cluster, seed, limit=20 * SETTLE)


def test_logs_converge_although_messages_arrive_late_and_out_of_order():
    for seed in range(30):
        cluster = Cluster(FIVE, seed, max_delay=4)
        assert cluster.run_until(cluster.is_stable, 20 * SETTLE), f"seed {seed}"
        for number in range(10):
            cluster.propose(f"cmd{number}")
            cluster.run(2)
        converge_after_a_fresh_command(cluster, seed, limit=20 * SETTLE)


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


@pytest.mark.parametrize("max_delay", [3, 2 * ELECTION_TIMEOUT])
def test_safety_holds_under_random_failures_and_the_logs_converge_afterwards(max_delay):
    for seed in range(40):
        cluster = Cluster(FIVE, seed, drop_rate=0.1, max_delay=max_delay)
        rng = random.Random(seed)
        try:
            for step in range(150 * ELECTION_TIMEOUT):
                if step % (2 * ELECTION_TIMEOUT) == 0:
                    cause_trouble(cluster, rng)
                if step % 3 == 0:
                    for node in cluster.running_nodes():
                        node.propose(f"cmd{step}")
                cluster.step()
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: {error}") from error

        cluster.heal()
        for node_id in FIVE:
            cluster.start(node_id)
        cluster.network.drop_rate = 0.0
        cluster.network.max_delay = 1
        converge_after_a_fresh_command(cluster, seed, limit=40 * SETTLE)
