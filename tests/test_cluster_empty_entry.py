"""Whole clusters commit and apply what they hold after an election without waiting for a client command."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.node import Role
from tests.cluster import ELECTION_TIMEOUT, Cluster

THREE = ("a", "b", "c")
FIVE = ("a", "b", "c", "d", "e")
SETTLE = 50 * ELECTION_TIMEOUT


def set_command(key, value):
    return {"op": "set", "key": key, "value": value}


def new_cluster(tmp_path, node_ids, seed, **network):
    folder = tmp_path / f"{len(node_ids)}-nodes-seed-{seed}"
    folder.mkdir()
    return Cluster(node_ids, seed, folder=folder, **network)


def the_leader(cluster):
    [leader] = cluster.leaders()
    return leader


def everything_is_committed_and_applied(cluster):
    if not cluster.is_stable() or not cluster.logs_agree():
        return False
    last = cluster.nodes[the_leader(cluster)].log.last_index
    return cluster.everyone_committed(last) and cluster.everyone_applied(last)


def settle_completely(cluster, seed, limit=SETTLE):
    assert cluster.run_until(lambda: everything_is_committed_and_applied(cluster), limit), (
        f"seed {seed}: the cluster did not commit and apply everything by itself: "
        f"commits {cluster.commit_indexes()}, data {cluster.data()}"
    )


def check_every_leader_started_its_term_with_an_empty_entry(cluster):
    for node in cluster.running_nodes():
        if node.role != Role.LEADER:
            continue
        of_this_term = [entry for entry in node.log.entries_from(1) if entry.term == node.current_term]
        assert of_this_term and of_this_term[0] == LogEntry(node.current_term, None), (
            f"leader {node.node_id} of term {node.current_term} holds {of_this_term[:1]} as its first entry of that term"
        )


@pytest.mark.parametrize("node_ids", [THREE, FIVE, ("a",)])
def test_a_new_cluster_commits_one_empty_entry_without_any_command(node_ids):
    for seed in range(20):
        cluster = Cluster(node_ids, seed)
        settle_completely(cluster, seed)
        leader = cluster.nodes[the_leader(cluster)]
        log = leader.log.entries_from(1)
        assert log[-1] == LogEntry(leader.current_term, None), f"seed {seed}"
        assert all(entry.command is None for entry in log)
        assert cluster.data() == {node_id: {} for node_id in node_ids}


@pytest.mark.parametrize("node_ids", [THREE, FIVE, ("a",)])
def test_the_first_command_lands_right_after_the_leaders_empty_entry(node_ids):
    for seed in range(20):
        cluster = Cluster(node_ids, seed)
        settle_completely(cluster, seed)
        leader = cluster.nodes[the_leader(cluster)]
        before = leader.log.last_index
        assert leader.log.entry_at(before) == LogEntry(leader.current_term, None)
        assert cluster.propose(set_command("x", "1")) == before + 1, f"seed {seed}"
        settle_completely(cluster, seed)
        assert cluster.data() == {node_id: {"x": "1"} for node_id in node_ids}


@pytest.mark.parametrize("node_ids", [THREE, FIVE, ("a",)])
def test_an_idle_cluster_serves_everything_again_after_every_node_restarts(tmp_path, node_ids):
    for seed in range(6):
        cluster = new_cluster(tmp_path, node_ids, seed)
        settle_completely(cluster, seed)
        for number in range(5):
            last = cluster.propose(set_command(f"key{number}", number))
        settle_completely(cluster, seed)
        old_term = cluster.nodes[the_leader(cluster)].current_term

        for node_id in node_ids:
            cluster.crash(node_id)
        for node_id in node_ids:
            cluster.restart(node_id)
        assert cluster.data() == {node_id: {} for node_id in node_ids}
        assert set(cluster.commit_indexes().values()) == {0}

        settle_completely(cluster, seed)
        leader = cluster.nodes[the_leader(cluster)]
        assert leader.current_term > old_term
        assert leader.log.entry_at(last + 1).command is None and leader.log.entry_at(last + 1).term > old_term
        expected = {f"key{number}": number for number in range(5)}
        assert cluster.data() == {node_id: expected for node_id in node_ids}, f"seed {seed}"


def test_a_new_leader_commits_what_the_crashed_leader_left_behind_without_a_command(tmp_path):
    for seed in range(8):
        cluster = new_cluster(tmp_path, FIVE, seed)
        settle_completely(cluster, seed)
        old_leader = the_leader(cluster)
        cluster.propose(set_command("x", "kept"))
        settle_completely(cluster, seed)
        left_behind = cluster.propose(set_command("y", "left behind"))
        assert cluster.run_until(
            lambda: all(node.log.last_index >= left_behind for node in cluster.running_nodes()), SETTLE
        ), f"seed {seed}"
        cluster.crash(old_leader)

        settle_completely(cluster, seed)
        assert the_leader(cluster) != old_leader
        survivors = [node_id for node_id in FIVE if node_id != old_leader]
        assert cluster.data() == {node_id: {"x": "kept", "y": "left behind"} for node_id in survivors}, f"seed {seed}"


def test_a_returning_follower_is_brought_up_to_date_without_a_command(tmp_path):
    for seed in range(8):
        cluster = new_cluster(tmp_path, THREE, seed)
        settle_completely(cluster, seed)
        leader = the_leader(cluster)
        follower = next(node_id for node_id in THREE if node_id != leader)
        cluster.crash(follower)
        for number in range(4):
            cluster.propose(set_command(f"key{number}", number))
        settle_completely(cluster, seed)

        cluster.restart(follower)
        settle_completely(cluster, seed)
        expected = {f"key{number}": number for number in range(4)}
        assert cluster.stores[follower].snapshot() == expected, f"seed {seed}"


@pytest.mark.parametrize("node_ids, max_delay", [(THREE, 3), (FIVE, 3), (FIVE, 2 * ELECTION_TIMEOUT)])
def test_every_leader_starts_its_term_with_an_empty_entry_under_random_failures(node_ids, max_delay):
    for seed in range(30):
        cluster = Cluster(node_ids, seed, drop_rate=0.1, max_delay=max_delay)
        rng = random.Random(seed)
        try:
            for step in range(80 * ELECTION_TIMEOUT):
                if step % (2 * ELECTION_TIMEOUT) == 0:
                    shuffled = list(node_ids)
                    rng.shuffle(shuffled)
                    action = rng.choice(["stop", "start", "partition", "heal"])
                    if action == "stop":
                        cluster.stop(shuffled[0])
                    elif action == "start":
                        cluster.start(shuffled[0])
                    elif action == "partition":
                        cut = rng.randint(1, len(shuffled) - 1)
                        cluster.partition(tuple(shuffled[:cut]), tuple(shuffled[cut:]))
                    else:
                        cluster.heal()
                if step % 7 == 0:
                    for node in cluster.running_nodes():
                        node.propose(set_command("x", step))
                cluster.step()
                check_every_leader_started_its_term_with_an_empty_entry(cluster)
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: {error}") from error

        cluster.heal()
        for node_id in node_ids:
            cluster.start(node_id)
        cluster.network.drop_rate = 0.0
        cluster.network.max_delay = 1
        settle_completely(cluster, seed, limit=40 * SETTLE)
