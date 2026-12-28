"""A PBFT cluster that replaces its primary keeps every request that was committed, under the same sequence number, and goes on with the next primary."""

import random

import pytest

from tests.pbft_cluster import PbftCluster, request
from tests.pbft_samples import batch

SEEDS = range(25)
FOUR = ("a", "b", "c", "d")
SEVEN = FOUR + ("e", "f", "g")
BEFORE = [request(number) for number in range(1, 7)]
AFTER = [request(number) for number in range(50, 54)]


def assert_honest_replicas_agree(cluster, seed, ending_with=AFTER):
    logs = {replica_id: cluster.committed_requests(replica_id) for replica_id in cluster.honest}
    first = next(iter(logs.values()))
    for replica_id, log in logs.items():
        assert log == first, f"seed {seed}, replica {replica_id}"
    assert first[len(first) - len(ending_with) :] == ending_with, f"seed {seed}"
    assert len(first) == len({each.message.timestamp for each in first}), f"seed {seed}: a request was committed twice"
    return first


def propose_all(cluster, requests):
    for each in requests:
        cluster.propose(batch(each))


def test_a_view_change_on_a_quiet_cluster_keeps_everything_and_the_next_primary_goes_on():
    for seed in SEEDS:
        cluster = PbftCluster(FOUR, seed)
        propose_all(cluster, BEFORE)
        cluster.run()
        cluster.start_view_change()
        cluster.run()
        assert set(cluster.views().values()) == {1}, f"seed {seed}"
        assert cluster.primary == "b"
        propose_all(cluster, AFTER)
        cluster.run()
        assert assert_honest_replicas_agree(cluster, seed) == BEFORE + AFTER


@pytest.mark.parametrize("ids, liars", [(FOUR, ()), (SEVEN, ()), (SEVEN, ("g",)), (SEVEN, ("d",))])
def test_the_cluster_survives_a_primary_that_crashes_in_the_middle_of_its_work(ids, liars):
    for seed in SEEDS:
        cluster = PbftCluster(ids, seed, liars=liars)
        propose_all(cluster, BEFORE)
        cluster.run(steps=random.Random(seed).randrange(0, 40 * len(ids)))
        decided_before = dict(cluster.decided)
        cluster.crash("a")
        cluster.start_view_change()
        cluster.run()
        assert set(cluster.views().values()) == {1}, f"seed {seed}"
        propose_all(cluster, AFTER)
        cluster.run()
        log = assert_honest_replicas_agree(cluster, seed)
        for sequence_number, decided in decided_before.items():
            assert all(batches[sequence_number - 1] == decided for batches in (cluster.logs[replica_id] for replica_id in cluster.honest)), f"seed {seed}"
        assert {each.message.timestamp for each in log} <= {each.message.timestamp for each in BEFORE + AFTER}, f"seed {seed}"


def test_a_request_committed_by_one_replica_before_the_crash_is_committed_by_all_after_it():
    kept = 0
    for seed in range(60):
        cluster = PbftCluster(FOUR, seed)
        cluster.propose(batch(BEFORE[0]))
        while cluster.in_flight and not cluster.decided:
            cluster.run(steps=1)
        if not cluster.decided or min(cluster.commit_indexes().values()) == 1:
            continue
        cluster.crash("a")
        cluster.start_view_change()
        cluster.run()
        kept += 1
        for replica_id in cluster.honest:
            assert cluster.committed_requests(replica_id)[:1] == [BEFORE[0]], f"seed {seed}, replica {replica_id}"
    assert kept > 10


def test_a_view_change_nobody_needed_loses_nothing_that_was_committed():
    for seed in SEEDS:
        cluster = PbftCluster(FOUR, seed)
        propose_all(cluster, BEFORE)
        cluster.run(steps=random.Random(seed).randrange(0, 150))
        cluster.start_view_change()
        cluster.run()
        assert set(cluster.views().values()) == {1}, f"seed {seed}"
        propose_all(cluster, AFTER)
        cluster.run()
        assert_honest_replicas_agree(cluster, seed)
        assert set(cluster.commit_indexes()) == set(FOUR)


def test_three_view_changes_in_a_row_bring_the_primary_round_to_the_fourth_replica():
    for seed in SEEDS:
        cluster = PbftCluster(FOUR, seed)
        for view in (1, 2, 3):
            propose_all(cluster, [request(view * 10 + number) for number in range(3)])
            cluster.run(steps=random.Random(seed + view).randrange(0, 80))
            cluster.start_view_change()
            cluster.run()
            assert set(cluster.views().values()) == {view}, f"seed {seed}"
            assert cluster.primary == FOUR[view]
        expected_tail = [request(90), request(91)]
        propose_all(cluster, expected_tail)
        cluster.run()
        assert_honest_replicas_agree(cluster, seed, ending_with=expected_tail)


def test_one_impatient_replica_does_not_stop_the_others():
    for seed in SEEDS:
        cluster = PbftCluster(FOUR, seed)
        cluster.start_view_change(["c"])
        propose_all(cluster, BEFORE)
        cluster.run()
        assert cluster.views() == {"a": 0, "b": 0, "c": 1, "d": 0}
        for replica_id in ("a", "b", "d"):
            assert cluster.committed_requests(replica_id) == BEFORE, f"seed {seed}, replica {replica_id}"
        assert cluster.commit_indexes()["c"] == 0


def test_two_impatient_replicas_and_the_next_primary_are_enough_to_change_the_view():
    for seed in SEEDS:
        cluster = PbftCluster(FOUR, seed)
        propose_all(cluster, BEFORE)
        cluster.run(steps=random.Random(seed).randrange(0, 150))
        cluster.start_view_change(["c", "d"])
        cluster.run()
        assert set(cluster.views().values()) == {1}, f"seed {seed}"
        assert not any(replica.in_view_change for replica in cluster.honest.values()), f"seed {seed}"
        propose_all(cluster, AFTER)
        cluster.run()
        assert_honest_replicas_agree(cluster, seed)


@pytest.mark.parametrize("ids, liars", [(FOUR, ("a",)), (SEVEN, ("a", "e")), (SEVEN, ("a", "c"))])
def test_after_a_primary_that_told_two_sides_different_things_the_next_view_settles_on_one(ids, liars):
    for seed in SEEDS:
        cluster = PbftCluster(ids, seed, liars=liars)
        sides = random.Random(seed)
        backups = sorted(cluster.honest)
        for sequence_number in (1, 2, 3):
            choices = [request(sequence_number), request(100 + sequence_number)]
            cluster.equivocate(sequence_number, {receiver: sides.choice(choices) for receiver in backups})
        cluster.run(steps=sides.randrange(0, 60 * len(ids)))
        cluster.start_view_change()
        cluster.run()
        assert set(cluster.views().values()) == {1}, f"seed {seed}"
        propose_all(cluster, AFTER)
        cluster.run()
        log = assert_honest_replicas_agree(cluster, seed)
        assert len(log) <= 3 + len(AFTER)


@pytest.mark.parametrize("ids, liars", [(FOUR, ("b",)), (SEVEN, ("b", "f")), (SEVEN, ("b", "c"))])
def test_a_lying_next_primary_cannot_take_over_and_the_view_after_it_works(ids, liars):
    for seed in range(8):
        cluster = PbftCluster(ids, seed, liars=liars)
        propose_all(cluster, BEFORE)
        cluster.run(steps=random.Random(seed).randrange(0, 40 * len(ids)))
        decided_before = dict(cluster.decided)
        cluster.start_view_change()
        cluster.run()
        assert set(cluster.views().values()) == {1}, f"seed {seed}"
        assert all(replica.in_view_change for replica in cluster.honest.values()), f"seed {seed}"
        next_honest = 2 if "c" not in liars else 3
        for _ in range(next_honest - 1):
            cluster.start_view_change()
            cluster.run()
        assert set(cluster.views().values()) == {next_honest}, f"seed {seed}"
        assert not any(replica.in_view_change for replica in cluster.honest.values()), f"seed {seed}"
        propose_all(cluster, AFTER)
        cluster.run()
        log = assert_honest_replicas_agree(cluster, seed)
        for sequence_number, decided in decided_before.items():
            assert all(batches[sequence_number - 1] == decided for batches in (cluster.logs[replica_id] for replica_id in cluster.honest)), f"seed {seed}"


def test_too_few_honest_replicas_cannot_change_the_view():
    for seed in range(10):
        cluster = PbftCluster(FOUR, seed, liars=("a", "b"), liars_lie=False)
        cluster.start_view_change()
        cluster.run()
        cluster.start_view_change()
        cluster.run()
        assert cluster.views() == {"c": 2, "d": 2}
        assert all(replica.in_view_change for replica in cluster.honest.values())
