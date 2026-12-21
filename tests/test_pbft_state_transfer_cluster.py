"""In clusters of PBFT servers a replica that was cut off fetches the state of the stable checkpoint, catches up and becomes a full member again, with lost messages and with a replica that hands out a false state."""

import random

import pytest

from tests.pbft_server_cluster import PbftServerCluster

FOUR = ("a", "b", "c", "d")
SEVEN = ("a", "b", "c", "d", "e", "f", "g")


def writes(count, start=0):
    return [{"op": "set", "key": f"k{number % 4}", "value": number} for number in range(start, start + count)]


def small_cluster(replica_ids, seed, **options):
    return PbftServerCluster(replica_ids, seed, log_size=10, checkpoint_interval=5, **options)


def run_without(cluster, replica_id, count, start=0):
    cluster.cut_off(replica_id)
    cluster.ask_everyone(writes(count, start))
    others = [other for other in cluster.ids if other != replica_id]
    assert cluster.run_until(cluster.all_answered, limit=cluster.steps + 3000, only_to=others)


def caught_up(cluster, count):
    return lambda: set(cluster.last_applied().values()) == {count}


def one_state(cluster):
    return len({server.state_digest() for replica_id, server in cluster.honest.items() if replica_id not in cluster.crashed}) == 1


@pytest.mark.parametrize("behind", FOUR)
@pytest.mark.parametrize("seed", range(3))
def test_a_replica_that_was_cut_off_fetches_the_state_and_catches_up(behind, seed):
    cluster = small_cluster(FOUR, seed)
    run_without(cluster, behind, 23)
    assert cluster.servers[behind].store.last_applied == 0
    cluster.heal()
    assert cluster.run_until(caught_up(cluster, 23), limit=cluster.steps + 600)
    assert cluster.servers[behind].fetches_sent >= 1
    assert one_state(cluster)
    assert cluster.servers[behind].latest_replies == cluster.servers[next(other for other in FOUR if other != behind)].latest_replies


@pytest.mark.parametrize("seed", range(3))
def test_a_replica_that_caught_up_executes_new_requests_with_the_others(seed):
    cluster = small_cluster(FOUR, seed)
    run_without(cluster, "d", 23)
    cluster.heal()
    cluster.ask_everyone(writes(17, start=23))
    assert cluster.run_until(cluster.all_answered)
    assert cluster.run_until(caught_up(cluster, 40))
    assert one_state(cluster)
    assert cluster.run_until(lambda: set(cluster.low_watermarks().values()) == {40})


@pytest.mark.parametrize("crashed", ["a", "b"])
@pytest.mark.parametrize("seed", range(3))
def test_a_replica_that_caught_up_replaces_one_that_crashes(crashed, seed):
    cluster = small_cluster(FOUR, seed)
    run_without(cluster, "d", 23)
    cluster.heal()
    assert cluster.run_until(caught_up(cluster, 23), limit=cluster.steps + 600)
    cluster.crash(crashed)
    cluster.ask_everyone(writes(30, start=23))
    assert cluster.run_until(cluster.all_answered, limit=cluster.steps + 4000)
    assert cluster.run_until(caught_up(cluster, max(cluster.last_applied().values())))
    assert min(cluster.low_watermarks().values()) >= 50
    assert one_state(cluster)


@pytest.mark.parametrize("data_liar", ["a", "b", "c"])
def test_a_false_state_is_refused_and_the_true_one_is_fetched_from_the_next_replica(data_liar):
    cluster = small_cluster(FOUR, 2, data_liars=[data_liar])
    run_without(cluster, "d", 23)
    cluster.heal()
    assert cluster.run_until(caught_up(cluster, 23), limit=cluster.steps + 600)
    assert one_state(cluster)
    assert "falsified" not in cluster.servers["d"].store.snapshot()


def test_a_false_state_was_really_sent_in_that_test():
    cluster = small_cluster(FOUR, 2, data_liars=["a"])
    run_without(cluster, "d", 23)
    cluster.heal()
    assert cluster.run_until(caught_up(cluster, 23), limit=cluster.steps + 600)
    assert cluster.false_data_sent >= 1


@pytest.mark.parametrize("seed", range(3))
def test_among_seven_a_replica_catches_up_past_two_that_hand_out_false_states(seed):
    cluster = small_cluster(SEVEN, seed, data_liars=["a", "b"])
    run_without(cluster, "g", 23)
    cluster.heal()
    assert cluster.run_until(caught_up(cluster, 23), limit=cluster.steps + 800)
    assert cluster.false_data_sent >= 1
    assert one_state(cluster)


@pytest.mark.parametrize("seed", range(4))
def test_a_replica_catches_up_while_the_others_keep_executing(seed):
    cluster = small_cluster(FOUR, seed, max_delay=2)
    run_without(cluster, "d", 23)
    cluster.heal()
    cluster.ask_everyone(writes(40, start=23))
    assert cluster.run_until(lambda: cluster.servers["d"].store.last_applied >= 23, limit=cluster.steps + 1500)
    assert cluster.run_until(cluster.all_answered, limit=cluster.steps + 4000)
    assert cluster.run_until(caught_up(cluster, 63))
    assert one_state(cluster)


@pytest.mark.parametrize("seed", range(3))
def test_requests_replayed_to_a_replica_that_installed_a_state_are_not_executed_again(seed):
    cluster = small_cluster(FOUR, seed, intruder=True)
    run_without(cluster, "d", 23)
    cluster.heal()
    cluster.ask_everyone(writes(20, start=23))
    assert cluster.run_until(cluster.all_answered, limit=cluster.steps + 4000)
    assert cluster.run_until(lambda: len(set(cluster.last_applied().values())) == 1 and one_state(cluster))
    assert cluster.servers["d"].fetches_sent >= 1


@pytest.mark.parametrize("seed", range(3))
def test_a_replica_that_installed_a_state_answers_clients_like_the_others(seed):
    cluster = small_cluster(FOUR, seed)
    run_without(cluster, "d", 23)
    cluster.heal()
    assert cluster.run_until(caught_up(cluster, 23), limit=cluster.steps + 600)
    cluster.crash("b")
    cluster.ask("c1", [{"op": "get", "key": "k2"}])
    assert cluster.run_until(cluster.all_answered, limit=cluster.steps + 2000)
    assert cluster.accepted[-1][2] == {"ok": True, "value": 22}


@pytest.mark.parametrize("seed", range(8))
def test_replicas_cut_off_one_after_another_with_lost_messages_all_end_in_one_state(seed):
    cluster = small_cluster(FOUR, seed, drop_rate=0.05, max_delay=2)
    rng = random.Random(seed)
    asked = 0
    for _ in range(4):
        behind = rng.choice(FOUR)
        run_without(cluster, behind, 12, start=asked)
        asked += 12
        cluster.heal()
        cluster.run_until(lambda: False, limit=cluster.steps + rng.randint(0, 80))
    assert cluster.run_until(caught_up(cluster, max(cluster.last_applied().values())), limit=cluster.steps + 3000)
    assert cluster.run_until(lambda: len(set(cluster.last_applied().values())) == 1 and one_state(cluster), limit=cluster.steps + 3000)
    assert sum(server.fetches_sent for server in cluster.servers.values()) >= 1
    assert len([command for command in cluster.executed.values() if command is not None]) == asked
