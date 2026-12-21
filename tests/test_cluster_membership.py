"""Whole clusters grow, shrink and replace nodes one at a time while they keep taking writes and lose nothing."""

import random

import pytest

from graft.raft.messages import InstallSnapshot
from graft.raft.node import Role
from tests.cluster import ELECTION_TIMEOUT, Cluster

THREE = ("a", "b", "c")
ALL = ("a", "b", "c", "d", "e")
SETTLE = 50 * ELECTION_TIMEOUT
KEYS = ("x", "y", "z")


def set_command(key, value):
    return {"op": "set", "key": key, "value": value}


def new_cluster(seed, tmp_path=None, **options):
    folder = None
    if tmp_path is not None:
        folder = tmp_path / f"seed-{seed}"
        folder.mkdir()
    cluster = Cluster(ALL, seed, folder=folder, joining=("d", "e"), **options)
    settle(cluster, seed)
    return cluster


def settle(cluster, seed, limit=SETTLE):
    assert cluster.run_until(cluster.is_stable, limit), f"seed {seed}: no stable leader among {cluster.members()}"


def the_leader(cluster):
    [leader] = cluster.leaders()
    return leader


def write(cluster, seed, *commands):
    for command in commands:
        last = cluster.propose(command)
        assert last is not None, f"seed {seed}: no leader took the command"
        cluster.step()
    assert cluster.run_until(lambda: cluster.members_applied(last), SETTLE), f"seed {seed}: index {last} not applied by {cluster.members()}"
    assert not cluster.failed, f"seed {seed}: {cluster.failed} stopped with a failure"
    return last


def change(cluster, seed, members):
    members = list(members)
    for node_id in members:
        if node_id in cluster.stopped and node_id not in cluster.crashed:
            cluster.start(node_id)
    index = None
    for _ in range(SETTLE):
        if cluster.leaders():
            try:
                index = cluster.propose_configuration(members)
            except ValueError:
                index = None
        if index is not None:
            break
        cluster.step()
    assert index is not None, f"seed {seed}: no leader took the change to {members}"

    def done():
        nodes = [cluster.nodes[node_id] for node_id in members if node_id not in cluster.stopped]
        return cluster.is_stable() and all(sorted(node.members) == sorted(members) and node.commit_index >= index for node in nodes)

    assert cluster.run_until(done, SETTLE), f"seed {seed}: the change to {members} did not settle"
    assert not cluster.failed, f"seed {seed}: {cluster.failed} stopped with a failure"
    return index


def member_data(cluster):
    return {node.node_id: cluster.stores[node.node_id].snapshot() for node in cluster.member_nodes()}


def replay(applied, upto):
    data = {}
    for index in range(1, upto + 1):
        command = applied[index]
        assert not (isinstance(command, dict) and command.get("op") == "configuration"), f"a store was handed the configuration entry at index {index}"
        if isinstance(command, dict) and command.get("op") == "set":
            data[command["key"]] = command["value"]
    return data


def test_a_node_that_has_not_joined_yet_takes_no_part():
    cluster = new_cluster(0)
    cluster.start("d")
    write(cluster, 0, set_command("x", 1))
    cluster.run(20 * ELECTION_TIMEOUT)
    assert cluster.nodes["d"].log.last_index == 0
    assert cluster.nodes["d"].current_term == 0
    assert cluster.members() is not None and sorted(cluster.members()) == list(THREE)
    assert the_leader(cluster) in THREE


def test_a_fourth_node_is_added_and_receives_everything():
    for seed in range(10):
        cluster = new_cluster(seed)
        write(cluster, seed, *[set_command(f"k{number}", number) for number in range(5)])
        change(cluster, seed, ["a", "b", "c", "d"])
        last = write(cluster, seed, set_command("after", seed))
        expected = {**{f"k{number}": number for number in range(5)}, "after": seed}
        assert member_data(cluster) == {node_id: expected for node_id in ("a", "b", "c", "d")}, f"seed {seed}"
        assert cluster.nodes["d"].log.last_index == last
        assert all(sorted(cluster.nodes[node_id].members) == ["a", "b", "c", "d"] for node_id in ("a", "b", "c", "d"))


def test_a_cluster_of_four_keeps_working_with_one_node_down_and_stops_with_two_down():
    for seed in range(8):
        cluster = new_cluster(seed)
        change(cluster, seed, ["a", "b", "c", "d"])
        leader = the_leader(cluster)
        others = [node_id for node_id in ("a", "b", "c", "d") if node_id != leader]
        cluster.stop(others[0])
        last = write(cluster, seed, set_command("x", "three of four"))
        cluster.stop(others[1])
        stuck = cluster.propose(set_command("x", "two of four"))
        cluster.run(10 * ELECTION_TIMEOUT)
        assert all(node.commit_index < stuck for node in cluster.nodes.values()), f"seed {seed}: two of four committed"
        assert cluster.nodes[leader].commit_index == last


def test_a_cluster_grows_to_five_one_node_at_a_time():
    for seed in range(8):
        cluster = new_cluster(seed)
        write(cluster, seed, set_command("x", 1))
        change(cluster, seed, ["a", "b", "c", "d"])
        write(cluster, seed, set_command("y", 2))
        change(cluster, seed, ["a", "b", "c", "d", "e"])
        write(cluster, seed, set_command("z", 3))
        assert member_data(cluster) == {node_id: {"x": 1, "y": 2, "z": 3} for node_id in ALL}, f"seed {seed}"
        leader = the_leader(cluster)
        down = [node_id for node_id in ALL if node_id != leader][:2]
        for node_id in down:
            cluster.stop(node_id)
        write(cluster, seed, set_command("x", "three of five"))


def test_a_follower_is_removed_and_the_rest_carry_on():
    for seed in range(10):
        cluster = new_cluster(seed, pre_vote=True)
        write(cluster, seed, set_command("x", 1))
        leader = the_leader(cluster)
        term = cluster.nodes[leader].current_term
        removed = next(node_id for node_id in THREE if node_id != leader)
        rest = [node_id for node_id in THREE if node_id != removed]
        change(cluster, seed, rest)
        write(cluster, seed, set_command("x", 2))
        cluster.run(20 * ELECTION_TIMEOUT)
        assert the_leader(cluster) == leader, f"seed {seed}: the removed node disturbed the leader"
        assert cluster.nodes[leader].current_term == term
        assert member_data(cluster) == {node_id: {"x": 2} for node_id in rest}
        assert cluster.nodes[removed].role in (Role.FOLLOWER, Role.PRE_CANDIDATE)
        assert cluster.nodes[removed].current_term == term


def test_without_pre_vote_a_removed_node_can_force_elections_but_no_write_is_lost():
    for seed in range(10):
        cluster = new_cluster(seed)
        write(cluster, seed, set_command("x", 1))
        leader = the_leader(cluster)
        removed = next(node_id for node_id in THREE if node_id != leader)
        rest = [node_id for node_id in THREE if node_id != removed]
        change(cluster, seed, rest)
        cluster.run(20 * ELECTION_TIMEOUT)
        assert cluster.nodes[removed].role != Role.LEADER
        cluster.stop(removed)
        settle(cluster, seed)
        write(cluster, seed, set_command("x", 2))
        assert member_data(cluster) == {node_id: {"x": 2} for node_id in rest}


def test_a_removed_node_that_never_heard_of_its_removal_cannot_disturb_the_cluster():
    for seed in range(10):
        cluster = new_cluster(seed, pre_vote=True)
        leader = the_leader(cluster)
        removed = next(node_id for node_id in THREE if node_id != leader)
        rest = [node_id for node_id in THREE if node_id != removed]
        cluster.stop(removed)
        change(cluster, seed, rest)
        term = cluster.nodes[leader].current_term
        cluster.start(removed)
        assert sorted(cluster.nodes[removed].members) == list(THREE)
        cluster.run(30 * ELECTION_TIMEOUT)
        assert the_leader(cluster) == leader, f"seed {seed}"
        assert cluster.nodes[leader].current_term == term, f"seed {seed}: the term was raised"
        write(cluster, seed, set_command("x", seed))


def test_the_leader_removes_itself_and_another_node_takes_over():
    for seed in range(10):
        cluster = new_cluster(seed)
        write(cluster, seed, set_command("x", 1))
        old_leader = the_leader(cluster)
        rest = [node_id for node_id in THREE if node_id != old_leader]
        change(cluster, seed, rest)
        assert the_leader(cluster) in rest, f"seed {seed}"
        assert cluster.nodes[old_leader].role == Role.FOLLOWER
        write(cluster, seed, set_command("x", 2))
        cluster.run(20 * ELECTION_TIMEOUT)
        assert cluster.nodes[old_leader].role == Role.FOLLOWER
        assert the_leader(cluster) in rest
        assert member_data(cluster) == {node_id: {"x": 2} for node_id in rest}


def test_every_founding_node_is_replaced_one_at_a_time():
    for seed in range(6):
        cluster = new_cluster(seed)
        write(cluster, seed, set_command("x", "old"))
        change(cluster, seed, ["a", "b", "c", "d"])
        change(cluster, seed, ["b", "c", "d"])
        cluster.stop("a")
        change(cluster, seed, ["b", "c", "d", "e"])
        change(cluster, seed, ["c", "d", "e"])
        cluster.stop("b")
        write(cluster, seed, set_command("y", "new"))
        assert member_data(cluster) == {node_id: {"x": "old", "y": "new"} for node_id in ("c", "d", "e")}, f"seed {seed}"
        assert the_leader(cluster) in ("c", "d", "e")


def test_a_cluster_shrinks_to_one_node_and_grows_back():
    for seed in range(6):
        cluster = new_cluster(seed)
        write(cluster, seed, set_command("x", 1))
        leader = the_leader(cluster)
        first, second = [node_id for node_id in THREE if node_id != leader]
        change(cluster, seed, [leader, first])
        change(cluster, seed, [leader])
        cluster.stop(first)
        cluster.stop(second)
        write(cluster, seed, set_command("x", "alone"))
        change(cluster, seed, [leader, "d"])
        change(cluster, seed, [leader, "d", "e"])
        write(cluster, seed, set_command("y", "back"))
        assert member_data(cluster) == {node_id: {"x": "alone", "y": "back"} for node_id in (leader, "d", "e")}, f"seed {seed}"


def test_a_new_node_joins_from_a_snapshot_when_the_log_was_cut(tmp_path):
    for seed in range(6):
        cluster = new_cluster(seed, tmp_path, snapshot_threshold=5)
        write(cluster, seed, *[set_command(f"k{number}", number) for number in range(20)])
        change(cluster, seed, ["a", "b", "c", "d"])
        write(cluster, seed, set_command("after", 1))
        sent = [message for step, message in cluster.sent_log if isinstance(message, InstallSnapshot) and message.receiver == "d"]
        assert sent, f"seed {seed}: the new node was not sent a snapshot"
        expected = {**{f"k{number}": number for number in range(20)}, "after": 1}
        assert cluster.stores["d"].snapshot() == expected, f"seed {seed}"
        assert sorted(cluster.nodes["d"].members) == ["a", "b", "c", "d"]


def test_the_members_survive_a_restart_of_every_node(tmp_path):
    for seed in range(6):
        cluster = new_cluster(seed, tmp_path, snapshot_threshold=4 if seed % 2 else None)
        write(cluster, seed, set_command("x", 1))
        change(cluster, seed, ["a", "b", "c", "d"])
        change(cluster, seed, ["b", "c", "d"])
        cluster.stop("a")
        write(cluster, seed, *[set_command(f"k{number}", number) for number in range(6)])
        for node_id in ("b", "c", "d"):
            cluster.crash(node_id)
        for node_id in ("b", "c", "d"):
            cluster.restart(node_id)
            assert sorted(cluster.nodes[node_id].members) == ["b", "c", "d"], f"seed {seed}: {node_id} forgot the members"
        settle(cluster, seed)
        write(cluster, seed, set_command("after", seed))
        expected = {"x": 1, **{f"k{number}": number for number in range(6)}, "after": seed}
        assert member_data(cluster) == {node_id: expected for node_id in ("b", "c", "d")}, f"seed {seed}"


def test_a_change_that_only_the_old_leader_held_is_dropped_and_the_old_members_stay():
    for seed in range(8):
        cluster = new_cluster(seed)
        write(cluster, seed, set_command("x", 1))
        old_leader = the_leader(cluster)
        rest = [node_id for node_id in THREE if node_id != old_leader]
        cluster.partition((old_leader,), tuple(rest) + ("d", "e"))
        cluster.nodes[old_leader].propose_configuration(["a", "b", "c", "d"])
        assert sorted(cluster.nodes[old_leader].members) == ["a", "b", "c", "d"]
        assert cluster.run_until(lambda: any(cluster.nodes[node_id].role == Role.LEADER for node_id in rest), SETTLE), f"seed {seed}"
        cluster.heal()
        settle(cluster, seed)
        write(cluster, seed, set_command("x", 2))
        cluster.run(5 * ELECTION_TIMEOUT)
        for node_id in THREE:
            assert sorted(cluster.nodes[node_id].members) == list(THREE), f"seed {seed}: {node_id} kept the dropped change"


def random_change(cluster, rng):
    members = cluster.members()
    if members is None:
        return
    outside = [node_id for node_id in ALL if node_id not in members and node_id not in cluster.crashed]
    choices = []
    if outside:
        choices.append(sorted(members + [rng.choice(outside)]))
    if len(members) > 2:
        choices.append(sorted(member for member in members if member != rng.choice(members)))
    choices = [choice for choice in choices if len(set(choice) ^ set(members)) == 1]
    if not choices:
        return
    target = rng.choice(choices)
    for node_id in target:
        if node_id in cluster.stopped and node_id not in cluster.crashed:
            cluster.start(node_id)
    try:
        cluster.propose_configuration(target)
    except ValueError:
        pass


def cause_trouble(cluster, rng, crashes):
    node_id = rng.choice(ALL)
    actions = ["stop", "start", "start", "partition", "heal", "heal"]
    if crashes:
        actions += ["crash", "crash later", "restart", "restart"]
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
        node_ids = list(ALL)
        rng.shuffle(node_ids)
        cut = rng.randint(1, len(node_ids) - 1)
        cluster.partition(tuple(node_ids[:cut]), tuple(node_ids[cut:]))
    elif action == "heal":
        cluster.heal()


def run_with_changes(cluster, seed, crashes):
    rng = random.Random(seed)
    changes = 0
    try:
        for step in range(80 * ELECTION_TIMEOUT):
            if step % ELECTION_TIMEOUT == 0:
                cause_trouble(cluster, rng, crashes)
            if step % (3 * ELECTION_TIMEOUT) == ELECTION_TIMEOUT:
                random_change(cluster, rng)
            if step % 5 == 0:
                for node in cluster.running_nodes():
                    node.propose(set_command(rng.choice(KEYS), rng.randint(0, 999)))
            cluster.step()

        cluster.heal()
        cluster.sends_until_crash.clear()
        for node_id in ALL:
            if node_id in cluster.crashed:
                cluster.restart(node_id)
            cluster.start(node_id)
        cluster.network.drop_rate = 0.0
        cluster.network.max_delay = 1
        final = None
        for _ in range(20):
            assert cluster.run_until(cluster.is_stable, 60 * SETTLE), "no leader after healing"
            index = cluster.propose(set_command("final", seed))
            applied = index is not None and cluster.run_until(lambda: cluster.is_stable() and cluster.members_applied(index), SETTLE)
            if applied and cluster.applied.get(index) == set_command("final", seed):
                final = index
                break
        assert final is not None, "the last write was not applied"
    except AssertionError as error:
        raise AssertionError(f"seed {seed}: {error}") from error

    assert not cluster.failed, f"seed {seed}: {cluster.failed} stopped with a failure"
    expected = replay(cluster.applied, final)
    assert expected["final"] == seed
    data = member_data(cluster)
    assert data and data == {node_id: expected for node_id in data}, f"seed {seed}"
    members = cluster.members()
    for node in cluster.member_nodes():
        assert sorted(node.members) == sorted(members), f"seed {seed}: {node.node_id} disagrees about the members"
    changes = sum(1 for entry in cluster.committed.values() if isinstance(entry.command, dict) and entry.command.get("op") == "configuration")
    return changes


@pytest.mark.parametrize("options, seeds", [({"pre_vote": True}, 20), ({"pre_vote": True, "snapshot_threshold": 4}, 12), ({"max_delay": 3, "pre_vote": True, "snapshot_threshold": 6}, 10)])
def test_no_write_is_lost_or_changed_while_members_come_and_go_under_network_trouble(options, seeds):
    changes = 0
    for seed in range(seeds):
        cluster = Cluster(ALL, seed, drop_rate=0.05, joining=("d", "e"), **{"max_delay": 2, **options})
        for node_id in ("d", "e"):
            cluster.start(node_id)
        changes += run_with_changes(cluster, seed, crashes=False)
    assert changes > seeds


@pytest.mark.parametrize("options, seeds", [({"pre_vote": True}, 8), ({"pre_vote": True, "snapshot_threshold": 5}, 8)])
def test_no_promise_is_broken_while_members_come_and_go_under_random_crashes(tmp_path, options, seeds):
    changes = 0
    for seed in range(seeds):
        folder = tmp_path / f"seed-{seed}"
        folder.mkdir()
        cluster = Cluster(ALL, seed, drop_rate=0.05, max_delay=2, folder=folder, joining=("d", "e"), **options)
        for node_id in ("d", "e"):
            cluster.start(node_id)
        changes += run_with_changes(cluster, seed, crashes=True)
    assert changes > seeds // 2
