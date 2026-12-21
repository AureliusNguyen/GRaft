"""Whole clusters keep working and keep every promise when the disk of a node stops accepting writes."""

import pytest

from graft.raft.node import Role
from tests.cluster import ELECTION_TIMEOUT, Cluster

THREE = ("a", "b", "c")
FIVE = ("a", "b", "c", "d", "e")
SETTLE = 50 * ELECTION_TIMEOUT


def set_command(key, value):
    return {"op": "set", "key": key, "value": value}


def settled_cluster(tmp_path, node_ids, seed):
    folder = tmp_path / f"{len(node_ids)}-nodes-seed-{seed}"
    folder.mkdir()
    cluster = Cluster(node_ids, seed, folder=folder)
    settle(cluster, seed)
    return cluster


def the_leader(cluster):
    [leader] = cluster.leaders()
    return leader


def a_follower(cluster):
    leader = the_leader(cluster)
    return next(node_id for node_id in cluster.node_ids if node_id != leader)


def everything_is_applied(cluster):
    if not cluster.is_stable() or not cluster.logs_agree():
        return False
    return cluster.everyone_applied(cluster.nodes[the_leader(cluster)].log.last_index)


def settle(cluster, seed, limit=SETTLE):
    assert cluster.run_until(lambda: everything_is_applied(cluster), limit), (
        f"seed {seed}: the cluster did not settle: commits {cluster.commit_indexes()}, failed {cluster.failed}"
    )


def write(cluster, seed, *commands):
    for command in commands:
        assert cluster.propose(command) is not None, f"seed {seed}: no leader took the command"
    settle(cluster, seed)


def test_a_follower_whose_disk_breaks_reports_it_and_the_others_carry_on(tmp_path):
    for seed in range(8):
        cluster = settled_cluster(tmp_path, THREE, seed)
        write(cluster, seed, set_command("x", "before"))
        victim = a_follower(cluster)
        cluster.break_disk(victim)
        cluster.propose(set_command("y", "after"))
        assert cluster.run_until(lambda: victim in cluster.failed, SETTLE), f"seed {seed}: {victim} never noticed"
        assert cluster.servers[victim].status["health"] == "repair_required"

        settle(cluster, seed)
        healthy = [node_id for node_id in THREE if node_id != victim]
        assert cluster.data() == {node_id: {"x": "before", "y": "after"} for node_id in healthy}, f"seed {seed}"
        assert cluster.stores[victim].snapshot() == {"x": "before"}


def test_a_leader_whose_disk_breaks_is_replaced_and_no_acknowledged_write_is_lost(tmp_path):
    for seed in range(8):
        cluster = settled_cluster(tmp_path, THREE, seed)
        write(cluster, seed, set_command("x", "before"))
        old_leader = the_leader(cluster)
        old_term = cluster.nodes[old_leader].current_term
        cluster.break_disk(old_leader)
        cluster.propose(set_command("y", "never saved"))
        assert cluster.run_until(lambda: old_leader in cluster.failed, SETTLE), f"seed {seed}"

        settle(cluster, seed)
        new_leader = the_leader(cluster)
        assert new_leader != old_leader
        assert cluster.nodes[new_leader].current_term > old_term
        write(cluster, seed, set_command("z", "after"))
        healthy = [node_id for node_id in THREE if node_id != old_leader]
        assert cluster.data() == {node_id: {"x": "before", "z": "after"} for node_id in healthy}, f"seed {seed}"


def test_a_failed_node_sends_nothing_from_the_moment_it_failed(tmp_path):
    for seed in range(8):
        cluster = settled_cluster(tmp_path, THREE, seed)
        victim = the_leader(cluster)
        cluster.break_disk(victim)
        cluster.propose(set_command("x", "1"))
        assert cluster.run_until(lambda: victim in cluster.failed, SETTLE), f"seed {seed}"
        cluster.run(2)
        silent_from = cluster.steps
        cluster.run(20 * ELECTION_TIMEOUT)
        late = [message for sent_at, message in cluster.sent_log if sent_at > silent_from and message.sender == victim]
        assert late == [], f"seed {seed}: {victim} still sent {late[:2]}"


def test_a_failed_node_works_again_after_a_restart_on_its_intact_file(tmp_path):
    for seed in range(8):
        cluster = settled_cluster(tmp_path, THREE, seed)
        write(cluster, seed, set_command("x", "1"))
        victim = a_follower(cluster)
        cluster.break_disk(victim)
        cluster.propose(set_command("y", "2"))
        assert cluster.run_until(lambda: victim in cluster.failed, SETTLE), f"seed {seed}"
        settle(cluster, seed)

        cluster.crash(victim)
        cluster.restart(victim)
        assert cluster.servers[victim].failure is None
        assert cluster.servers[victim].status["health"] == "ok"
        settle(cluster, seed)
        assert cluster.nodes[victim].role == Role.FOLLOWER
        assert cluster.data() == {node_id: {"x": "1", "y": "2"} for node_id in THREE}, f"seed {seed}"


def test_a_cluster_that_lost_the_disks_of_a_majority_stops_and_continues_after_repair(tmp_path):
    for seed in range(6):
        cluster = settled_cluster(tmp_path, FIVE, seed)
        write(cluster, seed, set_command("x", "1"))
        leader = the_leader(cluster)
        victims = [node_id for node_id in FIVE if node_id != leader][:3]
        for victim in victims:
            cluster.break_disk(victim)
        stuck = cluster.propose(set_command("y", "stuck"))
        cluster.run(10 * ELECTION_TIMEOUT)
        assert set(victims) <= cluster.failed, f"seed {seed}: failed {cluster.failed}"
        assert all(node.commit_index < stuck for node in cluster.running_nodes()), f"seed {seed}"

        for victim in victims:
            cluster.crash(victim)
            cluster.restart(victim)
        settle(cluster, seed)
        write(cluster, seed, set_command("z", "3"))
        assert all(data["x"] == "1" and data["z"] == "3" for data in cluster.data().values()), f"seed {seed}"
        assert len(cluster.data()) == 5


@pytest.mark.parametrize("node_ids", [THREE, FIVE])
def test_disks_breaking_one_after_another_never_break_a_promise(tmp_path, node_ids):
    for seed in range(6):
        cluster = settled_cluster(tmp_path, node_ids, seed)
        for round_number, victim in enumerate(node_ids):
            write(cluster, seed, set_command("round", round_number))
            cluster.break_disk(victim)
            cluster.propose(set_command("during", round_number))
            cluster.run(4 * ELECTION_TIMEOUT)
            assert victim in cluster.failed, f"seed {seed}: {victim} never noticed its broken disk"
            cluster.crash(victim)
            cluster.restart(victim)
            settle(cluster, seed)
        write(cluster, seed, set_command("done", True))
        assert all(data["round"] == len(node_ids) - 1 and data["done"] is True for data in cluster.data().values())
        assert cluster.failed == set()
