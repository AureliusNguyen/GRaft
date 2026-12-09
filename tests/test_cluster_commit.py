"""Whole clusters commit entries on a majority and never lose or change a committed entry."""

import random

import pytest

from tests.cluster import ELECTION_TIMEOUT, Cluster

THREE = ("a", "b", "c")
FIVE = ("a", "b", "c", "d", "e")
SETTLE = 50 * ELECTION_TIMEOUT


def settled_cluster(node_ids, seed, **network):
    cluster = Cluster(node_ids, seed, **network)
    assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}: no stable leader"
    commit_everywhere(cluster, last_index(cluster), seed)
    return cluster


def the_leader(cluster):
    [leader] = cluster.leaders()
    return leader


def last_index(cluster):
    return cluster.nodes[the_leader(cluster)].log.last_index


def propose_all(cluster, commands):
    return [cluster.propose(command) for command in commands]


def commit_everywhere(cluster, index, seed, limit=SETTLE):
    assert cluster.run_until(lambda: cluster.everyone_committed(index), limit), (
        f"seed {seed}: index {index} not committed everywhere: {cluster.commit_indexes()}"
    )


def committed_commands(node):
    committed = node.log.entries_from(1)[: node.commit_index]
    return [entry.command for entry in committed if entry.command is not None]


@pytest.mark.parametrize("node_ids", [THREE, FIVE, ("a",), ("a", "b")])
def test_every_node_commits_what_the_leader_was_given(node_ids):
    for seed in range(40):
        cluster = settled_cluster(node_ids, seed)
        first = last_index(cluster) + 1
        assert propose_all(cluster, ["one", "two", "three"]) == [first, first + 1, first + 2]
        commit_everywhere(cluster, first + 2, seed)
        for node in cluster.running_nodes():
            assert committed_commands(node) == ["one", "two", "three"], f"seed {seed}"


def test_nothing_is_committed_before_a_command_arrives():
    for seed in range(20):
        cluster = settled_cluster(FIVE, seed)
        empty_entries = last_index(cluster)
        cluster.run(10 * ELECTION_TIMEOUT)
        assert set(cluster.commit_indexes().values()) == {empty_entries}
        for node in cluster.running_nodes():
            assert committed_commands(node) == [], f"seed {seed}"


def test_commands_commit_in_the_order_they_were_given():
    for seed in range(20):
        cluster = settled_cluster(FIVE, seed)
        first = last_index(cluster) + 1
        for number in range(30):
            assert cluster.propose(f"cmd{number}") == first + number
            cluster.run(2)
        commit_everywhere(cluster, first + 29, seed)
        for node in cluster.running_nodes():
            assert committed_commands(node) == [f"cmd{number}" for number in range(30)]


@pytest.mark.parametrize("node_ids, stopped_followers", [(THREE, 1), (FIVE, 2)])
def test_a_majority_is_enough_to_commit(node_ids, stopped_followers):
    for seed in range(30):
        cluster = settled_cluster(node_ids, seed)
        leader = the_leader(cluster)
        followers = [node_id for node_id in node_ids if node_id != leader]
        for node_id in followers[:stopped_followers]:
            cluster.stop(node_id)
        [one, two] = propose_all(cluster, ["one", "two"])
        commit_everywhere(cluster, two, seed)


@pytest.mark.parametrize("node_ids, stopped_followers", [(THREE, 2), (FIVE, 3), (("a", "b"), 1)])
def test_without_a_majority_nothing_is_committed(node_ids, stopped_followers):
    for seed in range(20):
        cluster = settled_cluster(node_ids, seed)
        leader = the_leader(cluster)
        followers = [node_id for node_id in node_ids if node_id != leader]
        for node_id in followers[:stopped_followers]:
            cluster.stop(node_id)
        stuck = cluster.nodes[leader].propose("stuck")
        for _ in range(30 * ELECTION_TIMEOUT):
            cluster.step()
            assert set(cluster.commit_indexes().values()) == {stuck - 1}, f"seed {seed}"


def test_a_stopped_follower_learns_the_commit_point_when_it_returns():
    for seed in range(30):
        cluster = settled_cluster(FIVE, seed)
        leader = the_leader(cluster)
        behind = next(node_id for node_id in FIVE if node_id != leader)
        cluster.stop(behind)
        proposed = propose_all(cluster, [f"cmd{number}" for number in range(8)])
        commit_everywhere(cluster, proposed[-1], seed)
        assert cluster.nodes[behind].commit_index == proposed[0] - 1
        cluster.start(behind)
        commit_everywhere(cluster, proposed[-1], seed)
        assert committed_commands(cluster.nodes[behind]) == [f"cmd{number}" for number in range(8)]


def test_an_isolated_leader_commits_nothing():
    for seed in range(30):
        cluster = settled_cluster(FIVE, seed)
        [shared] = propose_all(cluster, ["shared"])
        commit_everywhere(cluster, shared, seed)

        old_leader = the_leader(cluster)
        rest = tuple(node_id for node_id in FIVE if node_id != old_leader)
        cluster.partition((old_leader,), rest)
        for command in ("lost1", "lost2"):
            assert cluster.nodes[old_leader].propose(command) is not None
        cluster.run(20 * ELECTION_TIMEOUT)
        assert cluster.nodes[old_leader].commit_index == shared, f"seed {seed}"
        assert cluster.nodes[old_leader].log.last_index == shared + 2


def test_committed_entries_survive_a_change_of_leader():
    for seed in range(30):
        cluster = settled_cluster(FIVE, seed)
        [one, two, three] = propose_all(cluster, ["one", "two", "three"])
        commit_everywhere(cluster, three, seed)

        old_leader = the_leader(cluster)
        cluster.stop(old_leader)
        assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}"
        [four] = propose_all(cluster, ["four"])
        assert four > three + 1, f"seed {seed}"
        commit_everywhere(cluster, four, seed)
        for node in cluster.running_nodes():
            assert committed_commands(node) == ["one", "two", "three", "four"], f"seed {seed}"

        cluster.start(old_leader)
        commit_everywhere(cluster, four, seed)
        assert committed_commands(cluster.nodes[old_leader]) == ["one", "two", "three", "four"]


def test_the_majority_side_of_a_partition_keeps_committing():
    for seed in range(30):
        cluster = settled_cluster(FIVE, seed)
        [shared] = propose_all(cluster, ["shared"])
        commit_everywhere(cluster, shared, seed)

        old_leader = the_leader(cluster)
        rest = tuple(node_id for node_id in FIVE if node_id != old_leader)
        cluster.partition((old_leader,), rest)
        cluster.nodes[old_leader].propose("lost")

        def majority_has_a_new_leader():
            return any(leader != old_leader for leader in cluster.leaders())

        assert cluster.run_until(majority_has_a_new_leader, SETTLE), f"seed {seed}"
        [kept1, kept2] = propose_all(cluster, ["kept1", "kept2"])
        majority = [cluster.nodes[node_id] for node_id in rest]
        assert cluster.run_until(lambda: all(node.commit_index >= kept2 for node in majority), SETTLE), (
            f"seed {seed}"
        )

        cluster.heal()
        commit_everywhere(cluster, kept2, seed)
        for node in cluster.running_nodes():
            assert committed_commands(node) == ["shared", "kept1", "kept2"], f"seed {seed}"


def test_commits_happen_although_messages_get_lost():
    for seed in range(30):
        cluster = Cluster(FIVE, seed, drop_rate=0.3)
        assert cluster.run_until(cluster.is_stable, 20 * SETTLE), f"seed {seed}"
        proposed = [cluster.propose(f"cmd{number}") for number in range(5)]
        cluster.network.drop_rate = 0.0
        assert cluster.run_until(cluster.is_stable, 20 * SETTLE), f"seed {seed}"
        final = cluster.propose("fresh")
        commit_everywhere(cluster, final, seed, limit=20 * SETTLE)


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


@pytest.mark.parametrize("node_ids, max_delay", [(THREE, 3), (FIVE, 3), (FIVE, 2 * ELECTION_TIMEOUT)])
def test_no_committed_entry_is_ever_lost_under_random_failures(node_ids, max_delay):
    for seed in range(60):
        cluster = Cluster(node_ids, seed, drop_rate=0.1, max_delay=max_delay)
        rng = random.Random(seed)
        try:
            for step in range(150 * ELECTION_TIMEOUT):
                if step % (2 * ELECTION_TIMEOUT) == 0:
                    cause_trouble(cluster, rng)
                if step % 5 == 0:
                    for node in cluster.running_nodes():
                        node.propose(f"cmd{step}")
                cluster.step()
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: {error}") from error

        cluster.heal()
        for node_id in node_ids:
            cluster.start(node_id)
        cluster.network.drop_rate = 0.0
        cluster.network.max_delay = 1
        assert cluster.run_until(cluster.is_stable, 40 * SETTLE), f"seed {seed}: no leader after healing"
        final = cluster.propose("fresh")
        commit_everywhere(cluster, final, seed, limit=40 * SETTLE)
        assert cluster.logs_agree(), f"seed {seed}"
