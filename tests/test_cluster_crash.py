"""Whole clusters on real files keep every promise and every acknowledged write when nodes crash and restart."""

import random

import pytest

from graft.raft.node import Role
from tests.cluster import ELECTION_TIMEOUT, Cluster

THREE = ("a", "b", "c")
FIVE = ("a", "b", "c", "d", "e")
SETTLE = 50 * ELECTION_TIMEOUT
KEYS = ("x", "y", "z")


def set_command(key, value):
    return {"op": "set", "key": key, "value": value}


def delete_command(key):
    return {"op": "delete", "key": key}


def new_cluster(tmp_path, node_ids, seed, **network):
    folder = tmp_path / f"{len(node_ids)}-nodes-seed-{seed}"
    folder.mkdir()
    return Cluster(node_ids, seed, folder=folder, **network)


def settled_cluster(tmp_path, node_ids, seed, **network):
    cluster = new_cluster(tmp_path, node_ids, seed, **network)
    assert cluster.run_until(cluster.is_stable, SETTLE), f"seed {seed}: no stable leader"
    return cluster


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


def write(cluster, seed, *commands):
    for command in commands:
        last = cluster.propose(command)
        assert last is not None, f"seed {seed}: no leader took the command"
    apply_everywhere(cluster, last, seed)
    return last


def replay(entries):
    data = {}
    for entry in entries:
        command = entry.command
        if isinstance(command, dict) and command.get("op") == "set":
            data[command["key"]] = command["value"]
        elif isinstance(command, dict) and command.get("op") == "delete":
            data.pop(command["key"], None)
    return data


def test_each_node_keeps_its_own_file(tmp_path):
    cluster = settled_cluster(tmp_path, THREE, 0)
    write(cluster, 0, set_command("x", "1"))
    files = sorted(path.name for path in cluster.folder.iterdir() if path.suffix == ".db")
    assert files == ["a.db", "b.db", "c.db"]
    for node_id in THREE:
        assert cluster.saved_state(node_id).entries == tuple(cluster.nodes[node_id].log.entries_from(1))


def test_a_crashed_follower_restarts_with_its_term_vote_and_log(tmp_path):
    for seed in range(8):
        cluster = settled_cluster(tmp_path, THREE, seed)
        write(cluster, seed, set_command("x", "1"), set_command("y", "2"))
        follower = a_follower(cluster)
        before = cluster.nodes[follower]
        term, vote, log = before.current_term, before.voted_for, before.log.entries_from(1)

        cluster.crash(follower)
        cluster.restart(follower)
        after = cluster.nodes[follower]
        assert after is not before
        assert (after.current_term, after.voted_for, after.log.entries_from(1)) == (term, vote, log), f"seed {seed}"
        assert after.role == Role.FOLLOWER
        assert after.commit_index == 0
        assert cluster.stores[follower].snapshot() == {}


def test_a_restarted_follower_rebuilds_its_store_from_its_log(tmp_path):
    for seed in range(8):
        cluster = settled_cluster(tmp_path, THREE, seed)
        last = write(cluster, seed, set_command("x", "1"), set_command("y", "2"), delete_command("x"))
        follower = a_follower(cluster)
        cluster.crash(follower)
        cluster.restart(follower)
        apply_everywhere(cluster, last, seed)
        assert cluster.data() == {node_id: {"y": "2"} for node_id in THREE}, f"seed {seed}"


def test_a_restarted_follower_catches_up_with_what_it_missed(tmp_path):
    for seed in range(8):
        cluster = settled_cluster(tmp_path, FIVE, seed)
        before = write(cluster, seed, set_command("before", 1))
        follower = a_follower(cluster)
        cluster.crash(follower)
        last = write(cluster, seed, *[set_command(f"missed{number}", number) for number in range(5)])
        assert cluster.saved_state(follower).entries == tuple(cluster.nodes[follower].log.entries_from(1))
        assert len(cluster.saved_state(follower).entries) == before

        cluster.restart(follower)
        apply_everywhere(cluster, last, seed)
        expected = {"before": 1, **{f"missed{number}": number for number in range(5)}}
        assert cluster.data() == {node_id: expected for node_id in FIVE}, f"seed {seed}"
        assert cluster.logs_agree()


def test_a_crashed_leader_is_replaced_and_rejoins_as_a_follower(tmp_path):
    for seed in range(8):
        cluster = settled_cluster(tmp_path, THREE, seed)
        write(cluster, seed, set_command("x", "old"))
        old_leader = the_leader(cluster)
        old_term = cluster.nodes[old_leader].current_term
        cluster.crash(old_leader)
        settle(cluster, seed)
        new_leader = the_leader(cluster)
        assert new_leader != old_leader
        last = write(cluster, seed, set_command("x", "new"))

        cluster.restart(old_leader)
        assert cluster.nodes[old_leader].role == Role.FOLLOWER
        assert cluster.nodes[old_leader].current_term == old_term
        apply_everywhere(cluster, last, seed)
        settle(cluster, seed)
        assert cluster.nodes[old_leader].role == Role.FOLLOWER
        assert cluster.data() == {node_id: {"x": "new"} for node_id in THREE}, f"seed {seed}"


def test_a_command_given_to_a_leader_that_crashes_at_once_is_never_half_applied(tmp_path):
    for seed in range(8):
        cluster = settled_cluster(tmp_path, THREE, seed)
        kept = write(cluster, seed, set_command("x", "kept"))
        old_leader = the_leader(cluster)
        cluster.nodes[old_leader].propose(set_command("x", "never saved"))
        cluster.crash(old_leader)
        assert len(cluster.saved_state(old_leader).entries) == kept, f"seed {seed}"

        settle(cluster, seed)
        last = write(cluster, seed, set_command("y", "after"))
        cluster.restart(old_leader)
        apply_everywhere(cluster, last, seed)
        assert cluster.data() == {node_id: {"x": "kept", "y": "after"} for node_id in THREE}, f"seed {seed}"


@pytest.mark.parametrize("node_ids", [THREE, FIVE, ("a",)])
def test_acknowledged_writes_survive_a_crash_of_every_node(tmp_path, node_ids):
    for seed in range(6):
        cluster = settled_cluster(tmp_path, node_ids, seed)
        last = write(cluster, seed, *[set_command(f"key{number}", number) for number in range(6)])
        old_term = max(node.current_term for node in cluster.nodes.values())

        for node_id in node_ids:
            cluster.crash(node_id)
        cluster.run(3 * ELECTION_TIMEOUT)
        for node_id in node_ids:
            cluster.restart(node_id)
        assert cluster.data() == {node_id: {} for node_id in node_ids}
        for node_id in node_ids:
            assert cluster.nodes[node_id].log.last_index == last, f"seed {seed}: {node_id} lost entries"

        settle(cluster, seed)
        assert cluster.nodes[the_leader(cluster)].current_term > old_term
        elected = cluster.nodes[the_leader(cluster)].log.entries_from(last + 1)
        assert elected, f"seed {seed}: the new leader added no entry of its own"
        assert all(entry.command is None and entry.term > old_term for entry in elected), f"seed {seed}"
        final = write(cluster, seed, set_command("after", "restart"))
        assert final == last + len(elected) + 1
        expected = {**{f"key{number}": number for number in range(6)}, "after": "restart"}
        assert cluster.data() == {node_id: expected for node_id in node_ids}, f"seed {seed}"


def test_a_cluster_that_lost_its_majority_continues_when_the_nodes_return(tmp_path):
    for seed in range(6):
        cluster = settled_cluster(tmp_path, FIVE, seed)
        first = write(cluster, seed, set_command("x", "1"))
        leader = the_leader(cluster)
        down = [node_id for node_id in FIVE if node_id != leader][:3]
        for node_id in down:
            cluster.crash(node_id)
        cluster.propose(set_command("y", "waiting"))
        cluster.run(10 * ELECTION_TIMEOUT)
        assert all(commit == first for commit in cluster.commit_indexes().values()), f"seed {seed}"

        for node_id in down:
            cluster.restart(node_id)
        settle(cluster, seed)
        last = write(cluster, seed, set_command("z", "3"))
        assert all(store["x"] == "1" and store["z"] == "3" for store in cluster.data().values()), f"seed {seed}"
        assert cluster.logs_agree()
        assert last >= first + 2


def test_a_node_that_crashes_again_and_again_never_forgets(tmp_path):
    for seed in range(4):
        cluster = settled_cluster(tmp_path, THREE, seed)
        unlucky = "b"
        for round_number in range(8):
            settle(cluster, seed)
            last = write(cluster, seed, set_command("round", round_number))
            cluster.crash(unlucky)
            cluster.run(rng_steps(seed, round_number))
            cluster.restart(unlucky)
        settle(cluster, seed)
        last = write(cluster, seed, set_command("done", True))
        assert cluster.data() == {node_id: {"round": 7, "done": True} for node_id in THREE}, f"seed {seed}"
        assert cluster.restarts[unlucky] == 8


def rng_steps(seed, round_number):
    return random.Random(f"{seed}/{round_number}").randint(0, 3 * ELECTION_TIMEOUT)


def test_a_node_that_keeps_its_store_does_not_apply_anything_twice(tmp_path):
    for seed in range(6):
        cluster = settled_cluster(tmp_path, THREE, seed)
        applied = write(cluster, seed, set_command("x", "1"), set_command("y", "2"))
        follower = a_follower(cluster)
        store = cluster.stores[follower]
        cluster.crash(follower)
        cluster.restart(follower, keep_store=True)
        assert cluster.stores[follower] is store
        assert store.last_applied == applied and cluster.nodes[follower].commit_index == 0

        last = write(cluster, seed, set_command("z", "3"))
        assert store.last_applied == last
        assert store.snapshot() == {"x": "1", "y": "2", "z": "3"}, f"seed {seed}"


@pytest.mark.parametrize("sends", [1, 2, 3])
def test_a_node_that_crashes_right_after_sending_has_already_saved_what_it_sent(tmp_path, sends):
    for seed in range(6):
        cluster = settled_cluster(tmp_path, THREE, seed)
        first = write(cluster, seed, set_command("x", "1"))
        for victim in THREE:
            cluster.crash_after_sends(victim, sends)
            cluster.propose(set_command("y", victim))
            assert cluster.run_until(lambda: victim in cluster.crashed, SETTLE), f"seed {seed}: {victim} sent nothing"
            cluster.restart(victim)
            settle(cluster, seed)
        last = write(cluster, seed, set_command("z", "end"))
        assert cluster.logs_agree(), f"seed {seed}"
        assert all(store["x"] == "1" and store["z"] == "end" for store in cluster.data().values())
        assert last >= first + 2


def test_a_candidate_that_crashes_after_asking_for_one_vote_keeps_its_own_vote(tmp_path):
    for seed in range(6):
        cluster = new_cluster(tmp_path, THREE, seed)
        for node_id in THREE:
            cluster.crash_after_sends(node_id, 1)
        assert cluster.run_until(lambda: len(cluster.crashed) > 0, SETTLE), f"seed {seed}"
        [first, *_] = sorted(cluster.crashed)
        saved = cluster.saved_state(first)
        assert saved.current_term >= 1
        assert saved.voted_for is not None, f"seed {seed}: {first} sent a message in term {saved.current_term} without a saved vote"
        for node_id in THREE:
            cluster.sends_until_crash.pop(node_id, None)
        for node_id in sorted(cluster.crashed):
            cluster.restart(node_id)
        settle(cluster, seed)
        write(cluster, seed, set_command("x", "1"))


def cause_trouble(cluster, rng):
    node_ids = list(cluster.node_ids)
    node_id = rng.choice(node_ids)
    action = rng.choice(["crash", "crash", "crash later", "restart", "restart", "stop", "start", "partition", "heal"])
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


@pytest.mark.parametrize("node_ids, max_delay, seeds", [(THREE, 3, 12), (FIVE, 3, 8), (FIVE, 2 * ELECTION_TIMEOUT, 6)])
def test_no_promise_is_broken_under_random_crashes_and_network_trouble(tmp_path, node_ids, max_delay, seeds):
    for seed in range(seeds):
        cluster = new_cluster(tmp_path, node_ids, seed, drop_rate=0.1, max_delay=max_delay)
        rng = random.Random(seed)
        try:
            for step in range(60 * ELECTION_TIMEOUT):
                if step % ELECTION_TIMEOUT == 0:
                    cause_trouble(cluster, rng)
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
            committed_before = dict(cluster.committed)
            assert cluster.run_until(cluster.is_stable, 40 * SETTLE), "no leader after healing"
            final = cluster.propose(set_command("final", seed))
            apply_everywhere(cluster, final, seed, limit=40 * SETTLE)
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: {error}") from error

        leader_log = cluster.nodes[the_leader(cluster)].log.entries_from(1)
        for index, entry in committed_before.items():
            assert leader_log[index - 1] == entry, f"seed {seed}: committed index {index} was lost"
        expected = replay(leader_log[:final])
        assert cluster.data() == {node_id: expected for node_id in node_ids}, f"seed {seed}"
        for node_id in node_ids:
            assert cluster.saved_state(node_id).entries[:final] == tuple(leader_log[:final]), f"seed {seed}: {node_id}"
