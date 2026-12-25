"""Whole clusters apply a retried write once, whichever leader receives the retry and however often it is sent."""

import random

import pytest

from tests.cluster import ELECTION_TIMEOUT, Cluster

THREE = ("a", "b", "c")
FIVE = ("a", "b", "c", "d", "e")
SETTLE = 50 * ELECTION_TIMEOUT
KEYS = ("x", "y", "z")


def set_command(key, value, request_id=None):
    command = {"op": "set", "key": key, "value": value}
    return command if request_id is None else {**command, "request_id": request_id}


def delete_command(key, request_id=None):
    command = {"op": "delete", "key": key}
    return command if request_id is None else {**command, "request_id": request_id}


def the_leader(cluster):
    [leader] = cluster.leaders()
    return leader


def everything_is_applied(cluster):
    if not cluster.is_stable() or not cluster.logs_agree():
        return False
    return cluster.everyone_applied(cluster.nodes[the_leader(cluster)].log.last_index)


def settle(cluster, seed, limit=SETTLE):
    assert cluster.run_until(lambda: everything_is_applied(cluster), limit), (
        f"seed {seed}: the cluster did not settle: commits {cluster.commit_indexes()}"
    )


def settled_cluster(node_ids, seed, **network):
    cluster = Cluster(node_ids, seed, **network)
    settle(cluster, seed)
    return cluster


def write(cluster, seed, *commands):
    for command in commands:
        assert cluster.propose(command) is not None, f"seed {seed}: no leader took the command"
    settle(cluster, seed)


def ask(cluster, seed, command):
    future = cluster.servers[the_leader(cluster)].submit(command)
    assert cluster.run_until(future.done, SETTLE), f"seed {seed}: no answer for {command}"
    return future.result(timeout=0)


def replay_once(entries):
    data, seen = {}, set()
    for entry in entries:
        command = entry.command
        if not isinstance(command, dict):
            continue
        request_id = command.get("request_id")
        if request_id is not None:
            if request_id in seen:
                continue
            seen.add(request_id)
        if command["op"] == "set":
            data[command["key"]] = command["value"]
        elif command["op"] == "delete":
            data.pop(command["key"], None)
    return data


@pytest.mark.parametrize("node_ids", [THREE, FIVE, ("a",)])
def test_a_write_sent_twice_is_applied_once_on_every_node(node_ids):
    for seed in range(15):
        cluster = settled_cluster(node_ids, seed)
        write(cluster, seed, set_command("x", "mine", "r1"), set_command("x", "theirs"), set_command("x", "mine", "r1"))
        assert cluster.data() == {node_id: {"x": "theirs"} for node_id in node_ids}, f"seed {seed}"


def test_both_sends_of_a_write_get_the_same_answer(tmp_path):
    for seed in range(10):
        cluster = settled_cluster(THREE, seed)
        write(cluster, seed, set_command("x", "old"))
        first = ask(cluster, seed, delete_command("x", "r1"))
        write(cluster, seed, set_command("x", "new"))
        second = ask(cluster, seed, delete_command("x", "r1"))
        assert first == second == {"ok": True, "value": "old"}, f"seed {seed}"
        assert cluster.data() == {node_id: {"x": "new"} for node_id in THREE}


def test_a_retry_sent_before_the_first_try_is_committed_is_still_applied_once():
    for seed in range(15):
        cluster = settled_cluster(FIVE, seed)
        write(cluster, seed, set_command("x", "old"))
        server = cluster.servers[the_leader(cluster)]
        futures = [server.submit(delete_command("x", "r1")) for _ in range(4)]
        assert cluster.run_until(lambda: all(future.done() for future in futures), SETTLE), f"seed {seed}"
        assert [future.result(timeout=0) for future in futures] == [{"ok": True, "value": "old"}] * 4, f"seed {seed}"
        settle(cluster, seed)
        assert cluster.data() == {node_id: {} for node_id in FIVE}


def test_a_retry_to_the_new_leader_after_the_old_one_stopped_is_applied_once():
    for seed in range(15):
        cluster = settled_cluster(FIVE, seed)
        old_leader = the_leader(cluster)
        write(cluster, seed, set_command("x", "mine", "r1"))
        cluster.stop(old_leader)
        assert cluster.run_until(
            lambda: cluster.is_stable() and the_leader(cluster) != old_leader, SETTLE
        ), f"seed {seed}"
        write(cluster, seed, set_command("x", "theirs"))
        assert ask(cluster, seed, set_command("x", "mine", "r1")) == {"ok": True, "value": "mine"}, f"seed {seed}"
        cluster.start(old_leader)
        settle(cluster, seed)
        assert cluster.data() == {node_id: {"x": "theirs"} for node_id in FIVE}, f"seed {seed}"


def test_a_retry_after_every_node_restarted_is_still_recognized(tmp_path):
    for seed in range(6):
        folder = tmp_path / f"seed-{seed}"
        folder.mkdir()
        cluster = Cluster(THREE, seed, folder=folder)
        settle(cluster, seed)
        write(cluster, seed, set_command("x", "mine", "r1"), set_command("x", "theirs"))
        for node_id in THREE:
            cluster.crash(node_id)
        for node_id in THREE:
            cluster.restart(node_id)
        settle(cluster, seed)
        assert ask(cluster, seed, set_command("x", "mine", "r1")) == {"ok": True, "value": "mine"}, f"seed {seed}"
        settle(cluster, seed)
        assert cluster.data() == {node_id: {"x": "theirs"} for node_id in THREE}, f"seed {seed}"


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
def test_writes_retried_at_random_under_failures_are_each_applied_once(node_ids, max_delay):
    repeats = 0
    for seed in range(30):
        cluster = Cluster(node_ids, seed, drop_rate=0.1, max_delay=max_delay)
        rng = random.Random(seed)
        sent = []
        try:
            for step in range(100 * ELECTION_TIMEOUT):
                if step % (2 * ELECTION_TIMEOUT) == 0:
                    cause_trouble(cluster, rng)
                if step % 4 == 0:
                    if sent and rng.random() < 0.5:
                        command = rng.choice(sent)
                    else:
                        key = rng.choice(KEYS)
                        request_id = f"request-{len(sent)}"
                        if rng.random() < 0.8:
                            command = set_command(key, rng.randint(0, 999), request_id)
                        else:
                            command = delete_command(key, request_id)
                        sent.append(command)
                    for node in cluster.running_nodes():
                        node.propose(command)
                cluster.step()
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: {error}") from error

        cluster.heal()
        for node_id in node_ids:
            cluster.start(node_id)
        cluster.network.drop_rate = 0.0
        cluster.network.max_delay = 1
        settle(cluster, seed, limit=40 * SETTLE)
        log = cluster.nodes[the_leader(cluster)].log.entries_from(1)
        writes = [entry.command["request_id"] for entry in log if entry.command is not None]
        repeats += len(writes) - len(set(writes))
        assert cluster.data() == {node_id: replay_once(log) for node_id in node_ids}, f"seed {seed}"
    assert repeats > 10, f"only {repeats} repeated writes reached a log, the test proves too little"
