"""Whole clusters apply committed commands to their stores, and every store ends up with the same data."""

import random

import pytest

from tests.cluster import ELECTION_TIMEOUT, Cluster

THREE = ("a", "b", "c")
FIVE = ("a", "b", "c", "d", "e")
SETTLE = 50 * ELECTION_TIMEOUT
KEYS = ("x", "y", "z")


def set_command(key, value):
    return {"op": "set", "key": key, "value": value}


def delete_command(key):
    return {"op": "delete", "key": key}


def settled_cluster(node_ids, seed, **network):
    cluster = Cluster(node_ids, seed, **network)
    assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}: no stable leader"
    apply_everywhere(cluster, cluster.nodes[the_leader(cluster)].log.last_index, seed)
    return cluster


def the_leader(cluster):
    [leader] = cluster.leaders()
    return leader


def apply_everywhere(cluster, index, seed, limit=SETTLE):
    assert cluster.run_until(lambda: cluster.everyone_applied(index), limit), (
        f"seed {seed}: index {index} not applied everywhere: {cluster.data()}"
    )


def replay(entries):
    data = {}
    for entry in entries:
        command = entry.command
        if isinstance(command, dict) and command.get("op") == "set":
            data[command["key"]] = command["value"]
        elif isinstance(command, dict) and command.get("op") == "delete":
            data.pop(command["key"], None)
    return data


@pytest.mark.parametrize("node_ids", [THREE, FIVE, ("a",)])
def test_every_store_holds_what_was_written(node_ids):
    for seed in range(40):
        cluster = settled_cluster(node_ids, seed)
        cluster.propose(set_command("x", "1"))
        cluster.propose(set_command("y", "2"))
        last = cluster.propose(delete_command("x"))
        apply_everywhere(cluster, last, seed)
        assert cluster.data() == {node_id: {"y": "2"} for node_id in node_ids}, f"seed {seed}"


def test_the_last_write_to_a_key_wins_on_every_node():
    for seed in range(20):
        cluster = settled_cluster(FIVE, seed)
        for number in range(30):
            last = cluster.propose(set_command("counter", number))
            cluster.run(1)
        apply_everywhere(cluster, last, seed)
        assert cluster.data() == {node_id: {"counter": 29} for node_id in FIVE}, f"seed {seed}"


def test_nothing_is_applied_before_it_is_committed():
    for seed in range(20):
        cluster = settled_cluster(FIVE, seed)
        leader = the_leader(cluster)
        for node_id in FIVE:
            if node_id != leader:
                cluster.stop(node_id)
        stuck = cluster.nodes[leader].propose(set_command("x", "1"))
        cluster.run(10 * ELECTION_TIMEOUT)
        assert cluster.stores[leader].snapshot() == {}, f"seed {seed}"
        assert cluster.stores[leader].last_applied == stuck - 1


def test_a_stopped_follower_applies_everything_when_it_returns():
    for seed in range(30):
        cluster = settled_cluster(FIVE, seed)
        leader = the_leader(cluster)
        behind = next(node_id for node_id in FIVE if node_id != leader)
        cluster.stop(behind)
        for number in range(6):
            last = cluster.propose(set_command(f"key{number}", number))
        apply_everywhere(cluster, last, seed)
        assert cluster.stores[behind].snapshot() == {}

        cluster.start(behind)
        apply_everywhere(cluster, last, seed)
        assert cluster.stores[behind].snapshot() == {f"key{number}": number for number in range(6)}


def test_writes_only_an_isolated_leader_saw_never_reach_any_store():
    for seed in range(30):
        cluster = settled_cluster(FIVE, seed)
        first = cluster.propose(set_command("x", "shared"))
        apply_everywhere(cluster, first, seed)

        old_leader = the_leader(cluster)
        rest = tuple(node_id for node_id in FIVE if node_id != old_leader)
        cluster.partition((old_leader,), rest)
        cluster.nodes[old_leader].propose(set_command("x", "lost"))

        def majority_has_a_new_leader():
            return any(leader != old_leader for leader in cluster.leaders())

        assert cluster.run_until(majority_has_a_new_leader, SETTLE), f"seed {seed}"
        kept = cluster.propose(set_command("y", "kept"))
        cluster.run(5 * ELECTION_TIMEOUT)
        assert cluster.stores[old_leader].snapshot() == {"x": "shared"}, f"seed {seed}"

        cluster.heal()
        apply_everywhere(cluster, kept, seed)
        expected = {"x": "shared", "y": "kept"}
        assert cluster.data() == {node_id: expected for node_id in FIVE}, f"seed {seed}"


def test_stores_agree_after_the_leader_is_replaced():
    for seed in range(30):
        cluster = settled_cluster(FIVE, seed)
        cluster.propose(set_command("x", "1"))
        cluster.run(2 * ELECTION_TIMEOUT)
        old_leader = the_leader(cluster)
        cluster.stop(old_leader)
        assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}"
        last = cluster.propose(set_command("y", "2"))
        apply_everywhere(cluster, last, seed)
        cluster.start(old_leader)
        apply_everywhere(cluster, last, seed)
        assert cluster.data() == {node_id: {"x": "1", "y": "2"} for node_id in FIVE}, f"seed {seed}"


def test_a_malformed_command_does_not_stop_the_cluster():
    for seed in range(20):
        cluster = settled_cluster(THREE, seed)
        cluster.propose({"op": "explode"})
        cluster.propose("garbage")
        cluster.propose(None)
        last = cluster.propose(set_command("x", "1"))
        apply_everywhere(cluster, last, seed)
        assert cluster.data() == {node_id: {"x": "1"} for node_id in THREE}, f"seed {seed}"
        assert cluster.is_stable()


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


def random_write(rng):
    key = rng.choice(KEYS)
    if rng.random() < 0.8:
        return set_command(key, rng.randint(0, 999))
    return delete_command(key)


@pytest.mark.parametrize("node_ids, max_delay", [(THREE, 3), (FIVE, 3), (FIVE, 2 * ELECTION_TIMEOUT)])
def test_stores_never_disagree_under_random_failures(node_ids, max_delay):
    for seed in range(60):
        cluster = Cluster(node_ids, seed, drop_rate=0.1, max_delay=max_delay)
        rng = random.Random(seed)
        try:
            for step in range(150 * ELECTION_TIMEOUT):
                if step % (2 * ELECTION_TIMEOUT) == 0:
                    cause_trouble(cluster, rng)
                if step % 5 == 0:
                    for node in cluster.running_nodes():
                        node.propose(random_write(rng))
                cluster.step()
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: {error}") from error

        cluster.heal()
        for node_id in node_ids:
            cluster.start(node_id)
        cluster.network.drop_rate = 0.0
        cluster.network.max_delay = 1
        assert cluster.run_until(cluster.is_stable, 40 * SETTLE), f"seed {seed}: no leader after healing"
        final = cluster.propose(set_command("final", seed))
        apply_everywhere(cluster, final, seed, limit=40 * SETTLE)

        leader_log = cluster.nodes[the_leader(cluster)].log.entries_from(1)
        expected = replay(leader_log[:final])
        assert cluster.data() == {node_id: expected for node_id in node_ids}, f"seed {seed}"
