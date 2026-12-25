"""Whole clusters answer reads that are never stale, also while leaders change and the network is cut."""

import random

import pytest

from tests.cluster import ELECTION_TIMEOUT, Cluster

THREE = ("a", "b", "c")
FIVE = ("a", "b", "c", "d", "e")
SETTLE = 50 * ELECTION_TIMEOUT
KEYS = ("x", "y")


def set_command(key, value):
    return {"op": "set", "key": key, "value": value}


def get_command(key):
    return {"op": "get", "key": key}


def the_leader(cluster):
    [leader] = cluster.leaders()
    return leader


def everything_is_applied(cluster):
    if not cluster.is_stable() or not cluster.logs_agree():
        return False
    return cluster.everyone_applied(cluster.nodes[the_leader(cluster)].log.last_index)


def settle(cluster, seed, limit=SETTLE):
    assert cluster.run_until(lambda: everything_is_applied(cluster), limit), f"seed {seed}: the cluster did not settle"


def settled_cluster(node_ids, seed, **network):
    cluster = Cluster(node_ids, seed, **network)
    settle(cluster, seed)
    return cluster


def write(cluster, seed, key, value):
    future = cluster.servers[the_leader(cluster)].submit(set_command(key, value))
    assert cluster.run_until(future.done, SETTLE), f"seed {seed}: the write got no answer"
    assert future.result(timeout=0) == {"ok": True, "value": value}


def read(cluster, seed, key, node_id=None):
    future = cluster.servers[node_id or the_leader(cluster)].read(get_command(key))
    assert cluster.run_until(future.done, SETTLE), f"seed {seed}: the read got no answer"
    return future.result(timeout=0)


@pytest.mark.parametrize("node_ids", [THREE, FIVE, ("a",), ("a", "b")])
def test_a_read_returns_the_last_acknowledged_write(node_ids):
    for seed in range(15):
        cluster = settled_cluster(node_ids, seed)
        for number in range(5):
            write(cluster, seed, "x", number)
            assert read(cluster, seed, "x") == {"ok": True, "value": number}, f"seed {seed}"


def test_reads_leave_the_logs_as_they_are():
    for seed in range(10):
        cluster = settled_cluster(FIVE, seed)
        write(cluster, seed, "x", "1")
        settle(cluster, seed)
        logs = cluster.logs()
        for _ in range(10):
            assert read(cluster, seed, "x") == {"ok": True, "value": "1"}
        cluster.run(2 * ELECTION_TIMEOUT)
        assert cluster.logs() == logs, f"seed {seed}"


def test_a_follower_refuses_a_read_and_names_the_leader():
    for seed in range(10):
        cluster = settled_cluster(THREE, seed)
        leader = the_leader(cluster)
        follower = next(node_id for node_id in THREE if node_id != leader)
        assert read(cluster, seed, "x", follower) == {"ok": False, "error": "not_leader", "leader": leader}


def test_a_leader_cut_off_from_the_others_never_answers_with_old_data():
    for seed in range(15):
        cluster = settled_cluster(FIVE, seed)
        write(cluster, seed, "x", "old")
        settle(cluster, seed)
        old_leader = the_leader(cluster)
        others = tuple(node_id for node_id in FIVE if node_id != old_leader)
        cluster.partition((old_leader,), others)

        def others_have_a_leader():
            return any(leader != old_leader for leader in cluster.leaders())

        assert cluster.run_until(others_have_a_leader, SETTLE), f"seed {seed}"
        new_leader = next(leader for leader in cluster.leaders() if leader != old_leader)
        new_write = cluster.servers[new_leader].submit(set_command("x", "new"))
        assert cluster.run_until(new_write.done, SETTLE), f"seed {seed}"

        stale = [cluster.servers[old_leader].read(get_command("x")) for _ in range(3)]
        cluster.run(10 * ELECTION_TIMEOUT)
        for future in stale:
            assert not future.done() or future.result(timeout=0)["ok"] is False, (
                f"seed {seed}: the cut off leader answered {future.result(timeout=0)}"
            )

        cluster.heal()
        assert cluster.run_until(lambda: all(future.done() for future in stale), SETTLE), f"seed {seed}"
        for future in stale:
            assert future.result(timeout=0)["error"] == "not_leader", f"seed {seed}"
        settle(cluster, seed)
        assert read(cluster, seed, "x") == {"ok": True, "value": "new"}


def test_a_new_leader_answers_reads_with_everything_the_old_leader_acknowledged():
    for seed in range(15):
        cluster = settled_cluster(FIVE, seed)
        for number in range(4):
            write(cluster, seed, "x", number)
        old_leader = the_leader(cluster)
        cluster.stop(old_leader)
        assert cluster.run_until(
            lambda: cluster.is_stable() and the_leader(cluster) != old_leader, SETTLE
        ), f"seed {seed}"
        assert read(cluster, seed, "x") == {"ok": True, "value": 3}, f"seed {seed}"


def value_after(committed, length, key):
    value = None
    for index in range(1, length + 1):
        command = committed[index].command
        if isinstance(command, dict) and command.get("key") == key:
            value = command["value"] if command["op"] == "set" else None
    return value


def highest_commit(cluster):
    return max(cluster.highest_commit.values())


def cause_trouble(cluster, rng):
    node_ids = list(cluster.node_ids)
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


@pytest.mark.parametrize("node_ids, max_delay", [(THREE, 3), (FIVE, 3), (FIVE, ELECTION_TIMEOUT // 2)])
def test_every_answered_read_is_linearizable_under_random_failures(node_ids, max_delay):
    answered = 0
    for seed in range(30):
        cluster = Cluster(node_ids, seed, drop_rate=0.05, max_delay=max_delay)
        rng = random.Random(seed)
        waiting = []
        try:
            for step in range(100 * ELECTION_TIMEOUT):
                if step % (3 * ELECTION_TIMEOUT) == 0:
                    cause_trouble(cluster, rng)
                if step % 3 == 0:
                    for node in cluster.running_nodes():
                        node.propose(set_command(rng.choice(KEYS), rng.randint(0, 999)))
                if step % 2 == 0:
                    key = rng.choice(KEYS)
                    node_id = rng.choice(node_ids)
                    if node_id not in cluster.stopped:
                        future = cluster.servers[node_id].read(get_command(key))
                        waiting.append((future, key, node_id, highest_commit(cluster)))
                cluster.step()
                still_waiting = []
                for future, key, node_id, committed_at_start in waiting:
                    if not future.done():
                        still_waiting.append((future, key, node_id, committed_at_start))
                        continue
                    answer = future.result(timeout=0)
                    if not answer["ok"]:
                        continue
                    answered += 1
                    committed_at_end = highest_commit(cluster)
                    allowed = {
                        repr(value_after(cluster.committed, length, key))
                        for length in range(committed_at_start, committed_at_end + 1)
                    }
                    assert repr(answer["value"]) in allowed, (
                        f"{node_id} answered {key} = {answer['value']!r}, but between commit point "
                        f"{committed_at_start} and {committed_at_end} it was only ever {sorted(allowed)}"
                    )
                waiting = still_waiting
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: {error}") from error
    assert answered > 500, f"only {answered} reads were answered, the test proves too little"
