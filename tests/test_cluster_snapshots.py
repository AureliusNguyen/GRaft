"""Whole clusters that take snapshots keep short logs, bring nodes back with a snapshot, and lose nothing through crashes and network trouble."""

import random

import pytest

from graft.raft.messages import InstallSnapshot
from tests.cluster import ELECTION_TIMEOUT, Cluster

THREE = ("a", "b", "c")
FIVE = ("a", "b", "c", "d", "e")
SETTLE = 50 * ELECTION_TIMEOUT
KEYS = ("x", "y", "z")
THRESHOLD = 5


def set_command(key, value, request_id=None):
    command = {"op": "set", "key": key, "value": value}
    return command if request_id is None else {**command, "request_id": request_id}


def delete_command(key):
    return {"op": "delete", "key": key}


def new_cluster(tmp_path, node_ids, seed, threshold=THRESHOLD, **network):
    folder = tmp_path / f"{len(node_ids)}-nodes-seed-{seed}"
    folder.mkdir()
    return Cluster(node_ids, seed, folder=folder, snapshot_threshold=threshold, **network)


def settle(cluster, seed, limit=SETTLE):
    assert cluster.run_until(cluster.is_stable, limit), f"seed {seed}: no stable leader"


def the_leader(cluster):
    [leader] = cluster.leaders()
    return leader


def a_follower(cluster):
    leader = the_leader(cluster)
    return next(node_id for node_id in cluster.node_ids if node_id != leader)


def apply_everywhere(cluster, index, seed, limit=SETTLE):
    assert cluster.run_until(lambda: cluster.everyone_applied(index), limit), (
        f"seed {seed}: index {index} not applied everywhere: {cluster.data()}"
    )
    assert not cluster.failed, f"seed {seed}: {cluster.failed} stopped with a failure"


def write(cluster, seed, *commands):
    for command in commands:
        last = cluster.propose(command)
        assert last is not None, f"seed {seed}: no leader took the command"
        cluster.step()
    apply_everywhere(cluster, last, seed)
    return last


def numbered(count, prefix="k"):
    return [set_command(f"{prefix}{number}", number) for number in range(count)]


def replay(applied, upto):
    data = {}
    for index in range(1, upto + 1):
        command = applied[index]
        if isinstance(command, dict) and command.get("op") == "set":
            data[command["key"]] = command["value"]
        elif isinstance(command, dict) and command.get("op") == "delete":
            data.pop(command["key"], None)
    return data


def snapshots_sent_to(cluster, node_id):
    return [message for step, message in cluster.sent_log if isinstance(message, InstallSnapshot) and message.receiver == node_id]


@pytest.mark.parametrize("node_ids", [THREE, FIVE])
def test_every_node_takes_snapshots_and_keeps_a_short_log(node_ids):
    for seed in range(6):
        cluster = Cluster(node_ids, seed, snapshot_threshold=THRESHOLD)
        settle(cluster, seed)
        last = write(cluster, seed, *numbered(30))
        for node_id in node_ids:
            log = cluster.nodes[node_id].log
            assert log.snapshot_index > 0, f"seed {seed}: {node_id} never took a snapshot"
            assert log.last_index - log.snapshot_index < THRESHOLD, f"seed {seed}: {node_id} keeps a long log"
            assert log.last_index == last
        expected = {f"k{number}": number for number in range(30)}
        assert cluster.data() == {node_id: expected for node_id in node_ids}, f"seed {seed}"
        assert cluster.logs_agree()


def test_a_cluster_without_a_threshold_takes_no_snapshots():
    cluster = Cluster(THREE, 0)
    settle(cluster, 0)
    write(cluster, 0, *numbered(30))
    assert all(node.log.snapshot_index == 0 for node in cluster.nodes.values())


def test_each_node_saves_the_snapshot_it_took(tmp_path):
    cluster = new_cluster(tmp_path, THREE, 0)
    settle(cluster, 0)
    write(cluster, 0, *numbered(12))
    for node_id in THREE:
        node, saved = cluster.nodes[node_id], cluster.saved_state(node_id)
        assert saved.snapshot_index == node.log.snapshot_index > 0
        assert saved.snapshot == node.snapshot
        assert saved.snapshot["last_applied"] == saved.snapshot_index
        assert saved.entries == tuple(node.log.entries_from(node.log.snapshot_index + 1))


@pytest.mark.parametrize("node_ids", [THREE, FIVE])
def test_a_follower_that_was_away_is_brought_back_with_a_snapshot(tmp_path, node_ids):
    for seed in range(6):
        cluster = new_cluster(tmp_path, node_ids, seed)
        settle(cluster, seed)
        write(cluster, seed, set_command("before", 1))
        follower = a_follower(cluster)
        behind_at = cluster.nodes[follower].log.last_index
        cluster.stop(follower)
        last = write(cluster, seed, *numbered(20))
        leader_log = cluster.nodes[the_leader(cluster)].log
        assert leader_log.snapshot_index > behind_at, f"seed {seed}: the leader still holds what the follower needs"

        cluster.start(follower)
        apply_everywhere(cluster, last, seed)
        settle(cluster, seed)
        assert snapshots_sent_to(cluster, follower), f"seed {seed}: no snapshot was sent to {follower}"
        assert cluster.nodes[follower].log.snapshot_index > behind_at
        expected = {"before": 1, **{f"k{number}": number for number in range(20)}}
        assert cluster.data() == {node_id: expected for node_id in node_ids}, f"seed {seed}"
        assert cluster.logs_agree()
        more = write(cluster, seed, set_command("after", 2))
        assert cluster.data()[follower] == {**expected, "after": 2}
        assert cluster.nodes[follower].log.last_index == more


def test_a_follower_that_is_only_a_little_behind_gets_entries_and_no_snapshot(tmp_path):
    for seed in range(6):
        cluster = new_cluster(tmp_path, THREE, seed, threshold=50)
        settle(cluster, seed)
        follower = a_follower(cluster)
        cluster.stop(follower)
        last = write(cluster, seed, *numbered(10))
        cluster.start(follower)
        apply_everywhere(cluster, last, seed)
        assert snapshots_sent_to(cluster, follower) == [], f"seed {seed}"


def test_a_follower_that_crashes_while_being_brought_back_still_ends_up_with_everything(tmp_path):
    for seed in range(8):
        cluster = new_cluster(tmp_path, THREE, seed)
        settle(cluster, seed)
        follower = a_follower(cluster)
        cluster.stop(follower)
        last = write(cluster, seed, *numbered(20))
        cluster.start(follower)
        cluster.crash_after_sends(follower, 1 + seed % 3)
        assert cluster.run_until(lambda: follower in cluster.crashed, SETTLE), f"seed {seed}: {follower} sent nothing"
        cluster.restart(follower)
        apply_everywhere(cluster, last, seed)
        expected = {f"k{number}": number for number in range(20)}
        assert cluster.data() == {node_id: expected for node_id in THREE}, f"seed {seed}"


@pytest.mark.parametrize("node_ids", [THREE, FIVE])
def test_a_cluster_restarted_with_empty_stores_gets_its_data_back_from_snapshots(tmp_path, node_ids):
    for seed in range(5):
        cluster = new_cluster(tmp_path, node_ids, seed)
        settle(cluster, seed)
        write(cluster, seed, *numbered(23), delete_command("k0"))
        expected = {f"k{number}": number for number in range(1, 23)}
        for node_id in node_ids:
            cluster.crash(node_id)
        for node_id in node_ids:
            assert cluster.saved_state(node_id).snapshot_index > 0
            cluster.restart(node_id)
            assert cluster.stores[node_id].snapshot() == {}
        settle(cluster, seed)
        write(cluster, seed, set_command("final", seed))
        assert cluster.data() == {node_id: {**expected, "final": seed} for node_id in node_ids}, f"seed {seed}"


def test_a_retried_write_is_recognized_after_every_node_restarted_from_a_snapshot(tmp_path):
    for seed in range(5):
        cluster = new_cluster(tmp_path, THREE, seed)
        settle(cluster, seed)
        write(cluster, seed, set_command("x", "first", request_id="r1"), set_command("x", "second"), *numbered(15))
        assert all(node.log.snapshot_index > 3 for node in cluster.nodes.values())
        for node_id in THREE:
            cluster.crash(node_id)
        for node_id in THREE:
            cluster.restart(node_id)
        settle(cluster, seed)
        write(cluster, seed, set_command("x", "first", request_id="r1"))
        assert all(data["x"] == "second" for data in cluster.data().values()), f"seed {seed}: {cluster.data()}"


def test_a_retried_write_is_recognized_by_a_node_that_got_its_state_from_a_snapshot(tmp_path):
    for seed in range(5):
        cluster = new_cluster(tmp_path, THREE, seed)
        settle(cluster, seed)
        follower = a_follower(cluster)
        cluster.stop(follower)
        last = write(cluster, seed, set_command("x", "first", request_id="r1"), set_command("x", "second"), *numbered(15))
        cluster.start(follower)
        apply_everywhere(cluster, last, seed)
        assert snapshots_sent_to(cluster, follower)
        old_leader = the_leader(cluster)
        cluster.stop(old_leader)
        settle(cluster, seed)
        write(cluster, seed, set_command("x", "first", request_id="r1"))
        assert cluster.data()[follower]["x"] == "second", f"seed {seed}"


def cause_trouble(cluster, rng, crashes):
    node_ids = list(cluster.node_ids)
    node_id = rng.choice(node_ids)
    actions = ["stop", "stop", "start", "start", "partition", "heal"]
    if crashes:
        actions += ["crash", "crash", "crash later", "restart", "restart"]
    action = rng.choice(actions)
    if action == "crash" and node_id not in cluster.crashed:
        cluster.crash(node_id)
    elif action == "crash later" and node_id not in cluster.crashed:
        cluster.crash_after_sends(node_id, rng.randint(1, 6))
    elif action == "restart" and node_id in cluster.crashed:
        cluster.restart(node_id, keep_store=rng.random() < 0.5)
    elif action == "stop":
        cluster.stop(node_id)
    elif action == "start" and node_id not in cluster.crashed:
        cluster.start(node_id)
    elif action == "partition":
        rng.shuffle(node_ids)
        cut = rng.randint(1, len(node_ids) - 1)
        cluster.partition(tuple(node_ids[:cut]), tuple(node_ids[cut:]))
    elif action == "heal":
        cluster.heal()


def random_write(rng):
    key = rng.choice(KEYS)
    if rng.random() < 0.8:
        return set_command(key, rng.randint(0, 999))
    return delete_command(key)


def run_with_trouble(cluster, seed, crashes):
    rng = random.Random(seed)
    node_ids = cluster.node_ids
    try:
        for step in range(60 * ELECTION_TIMEOUT):
            if step % ELECTION_TIMEOUT == 0:
                cause_trouble(cluster, rng, crashes)
            if step % 5 == 0:
                for node in cluster.running_nodes():
                    node.propose(random_write(rng))
            cluster.step()

        cluster.heal()
        cluster.sends_until_crash.clear()
        for node_id in node_ids:
            if node_id in cluster.crashed:
                cluster.restart(node_id)
            cluster.start(node_id)
        cluster.network.drop_rate = 0.0
        cluster.network.max_delay = 1
        assert cluster.run_until(cluster.is_stable, 40 * SETTLE), "no leader after healing"
        final = cluster.propose(set_command("final", seed))
        apply_everywhere(cluster, final, seed, limit=40 * SETTLE)
    except AssertionError as error:
        raise AssertionError(f"seed {seed}: {error}") from error

    assert not cluster.failed, f"seed {seed}: {cluster.failed} stopped with a failure"
    assert set(range(1, final + 1)) <= set(cluster.applied), f"seed {seed}: some index was never applied by any node"
    expected = replay(cluster.applied, final)
    assert expected["final"] == seed
    assert cluster.data() == {node_id: expected for node_id in node_ids}, f"seed {seed}"
    return final


@pytest.mark.parametrize(
    "node_ids, max_delay, threshold, seeds",
    [(THREE, 3, 3, 15), (THREE, 3, 8, 10), (FIVE, 3, 5, 10), (FIVE, 2 * ELECTION_TIMEOUT, 4, 8)],
)
def test_no_write_is_lost_or_changed_under_network_trouble_while_snapshots_are_taken(node_ids, max_delay, threshold, seeds):
    compacted = 0
    for seed in range(seeds):
        cluster = Cluster(node_ids, seed, drop_rate=0.1, max_delay=max_delay, snapshot_threshold=threshold)
        final = run_with_trouble(cluster, seed, crashes=False)
        compacted += sum(node.log.snapshot_index > 0 for node in cluster.nodes.values())
        for node in cluster.nodes.values():
            assert node.log.last_index - node.log.snapshot_index < threshold + (node.log.last_index - final)
    assert compacted > seeds or max_delay >= ELECTION_TIMEOUT


@pytest.mark.parametrize(
    "node_ids, max_delay, threshold, seeds",
    [(THREE, 3, 3, 10), (FIVE, 3, 5, 6), (FIVE, 2 * ELECTION_TIMEOUT, 4, 5)],
)
def test_no_promise_is_broken_under_random_crashes_while_snapshots_are_taken(tmp_path, node_ids, max_delay, threshold, seeds):
    snapshots_sent = 0
    for seed in range(seeds):
        cluster = new_cluster(tmp_path, node_ids, seed, threshold=threshold, drop_rate=0.1, max_delay=max_delay)
        run_with_trouble(cluster, seed, crashes=True)
        snapshots_sent += sum(isinstance(message, InstallSnapshot) for step, message in cluster.sent_log)
        for node_id in node_ids:
            saved, node = cluster.saved_state(node_id), cluster.nodes[node_id]
            assert (saved.snapshot_index, saved.snapshot) == (node.log.snapshot_index, node.snapshot), f"seed {seed}: {node_id}"
    assert snapshots_sent > 10 or max_delay >= ELECTION_TIMEOUT
