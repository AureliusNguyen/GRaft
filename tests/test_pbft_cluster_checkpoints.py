"""A PBFT cluster that takes checkpoints keeps working inside a small log_size, brings a replica that fell behind up to date, and carries its checkpoints through a view change."""

import random

import pytest

from tests.pbft_cluster import PbftCluster, request
from tests.pbft_samples import batch

SEEDS = range(8)
FOUR = ("a", "b", "c", "d")
SEVEN = FOUR + ("e", "f", "g")
LOG_SIZE = 8
INTERVAL = 4
MANY = [request(number) for number in range(1, 41)]
MORE = [request(number) for number in range(50, 62)]


def cluster_of(ids, seed, liars=()):
    return PbftCluster(ids, seed, liars=liars, log_size=LOG_SIZE, checkpoint_interval=INTERVAL)


def assert_all_agree(cluster, seed):
    logs = [cluster.committed_requests(replica_id) for replica_id in sorted(cluster.honest)]
    for log in logs:
        assert log == logs[0], f"seed {seed}"
    assert len(logs[0]) == len({each.message.timestamp for each in logs[0]}), f"seed {seed}: a request was committed twice"
    return logs[0]


@pytest.mark.parametrize("ids, liars", [(FOUR, ()), (FOUR, ("d",)), (SEVEN, ("c", "g"))])
def test_many_more_requests_than_the_log_size_all_commit_in_order(ids, liars):
    for seed in SEEDS:
        cluster = cluster_of(ids, seed, liars)
        cluster.propose_all(MANY)
        assert assert_all_agree(cluster, seed) == MANY, f"seed {seed}"
        assert set(cluster.low_watermarks().values()) == {40}, f"seed {seed}"


def test_without_checkpoints_the_cluster_stops_at_the_high_water_mark():
    cluster = PbftCluster(FOUR, 0, log_size=LOG_SIZE)
    for each in MANY[:LOG_SIZE]:
        assert cluster.propose(batch(each)) is True
    assert cluster.propose(batch(MANY[LOG_SIZE])) is False
    cluster.run()
    assert cluster.propose(batch(MANY[LOG_SIZE])) is False
    assert set(cluster.commit_indexes().values()) == {LOG_SIZE}


def test_a_lying_primary_cannot_fill_the_replicas_with_far_off_sequence_numbers():
    for seed in SEEDS:
        cluster = cluster_of(FOUR, seed, liars=("a",))
        for sequence_number in (9, 500, 1_000_000_000):
            cluster.equivocate(sequence_number, {receiver: request(sequence_number) for receiver in ("b", "c", "d")})
        cluster.equivocate(1, {receiver: request(1) for receiver in ("b", "c", "d")})
        cluster.run()
        for replica_id in ("b", "c", "d"):
            assert cluster.committed_requests(replica_id) == [request(1)], f"seed {seed}"
            assert not any(cluster.honest[replica_id].prepared(number) for number in (9, 500, 1_000_000_000))
        cluster.start_view_change()
        cluster.run()
        assert set(cluster.views().values()) == {1}, f"seed {seed}"
        cluster.propose_all(MORE)
        assert assert_all_agree(cluster, seed) == [request(1)] + MORE, f"seed {seed}"


def test_a_replica_that_was_cut_off_is_brought_up_to_date_by_a_stable_checkpoint():
    for seed in SEEDS:
        cluster = cluster_of(FOUR, seed)
        cluster.isolate("d")
        cluster.propose_all(MANY)
        assert cluster.commit_indexes() == {"a": 40, "b": 40, "c": 40, "d": 0}, f"seed {seed}"
        cluster.reconnect("d")
        cluster.run()
        assert cluster.commit_indexes()["d"] == 40, f"seed {seed}"
        assert cluster.low_watermarks()["d"] == 40, f"seed {seed}"
        cluster.propose_all(MORE)
        assert assert_all_agree(cluster, seed) == MANY + MORE, f"seed {seed}"


def test_a_replica_cut_off_for_a_while_catches_up_and_the_cluster_never_waits_for_it():
    for seed in SEEDS:
        cluster = cluster_of(SEVEN, seed, liars=("g",))
        cluster.propose_all(MANY[:10])
        cluster.isolate("e")
        cluster.propose_all(MANY[10:30])
        cluster.reconnect("e")
        cluster.propose_all(MANY[30:])
        assert assert_all_agree(cluster, seed) == MANY, f"seed {seed}"


@pytest.mark.parametrize("ids, liars", [(FOUR, ()), (SEVEN, ("f",))])
def test_a_view_change_after_many_checkpoints_goes_on_from_the_latest_one(ids, liars):
    for seed in SEEDS:
        cluster = cluster_of(ids, seed, liars)
        cluster.propose_all(MANY[:21])
        for each in MANY[21:27]:
            cluster.propose(batch(each))
        cluster.run(steps=random.Random(seed).randrange(0, 60 * len(ids)))
        decided_before = dict(cluster.decided)
        cluster.crash("a")
        cluster.start_view_change()
        cluster.run()
        assert set(cluster.views().values()) == {1}, f"seed {seed}"
        cluster.propose_all(MORE)
        log = assert_all_agree(cluster, seed)
        assert log[:21] == MANY[:21], f"seed {seed}"
        assert log[len(log) - len(MORE) :] == MORE, f"seed {seed}"
        for sequence_number, decided in decided_before.items():
            assert all(batches[sequence_number - 1] == decided for batches in (cluster.logs[replica_id] for replica_id in cluster.honest)), f"seed {seed}"
        assert min(cluster.low_watermarks().values()) >= 28, f"seed {seed}"


def test_a_view_change_brings_a_replica_that_was_cut_off_up_to_the_latest_checkpoint():
    for seed in SEEDS:
        cluster = cluster_of(FOUR, seed)
        cluster.isolate("d")
        cluster.propose_all(MANY[:22])
        cluster.crash("a")
        cluster.reconnect("d")
        cluster.start_view_change()
        cluster.run()
        assert set(cluster.views().values()) == {1}, f"seed {seed}"
        cluster.propose_all(MORE)
        log = assert_all_agree(cluster, seed)
        assert log[:22] == MANY[:22], f"seed {seed}"
        assert log[len(log) - len(MORE) :] == MORE, f"seed {seed}"


def test_three_view_changes_and_many_checkpoints_later_everyone_still_agrees():
    for seed in SEEDS:
        cluster = cluster_of(FOUR, seed)
        expected = []
        for view in (1, 2, 3):
            batch = [request(view * 100 + number) for number in range(14)]
            cluster.propose_all(batch)
            expected += batch
            cluster.start_view_change()
            cluster.run()
            assert set(cluster.views().values()) == {view}, f"seed {seed}"
        assert assert_all_agree(cluster, seed) == expected, f"seed {seed}"
        assert set(cluster.low_watermarks().values()) == {40}, f"seed {seed}"


def test_two_liars_too_many_can_make_a_false_checkpoint_stable():
    from graft.pbft.messages import Checkpoint

    cluster = PbftCluster(FOUR, 0, liars=("a", "b", "c"), liars_lie=False, log_size=LOG_SIZE)
    for liar in ("a", "b", "c"):
        cluster.send("d", cluster.sign(Checkpoint(liar, 4, "a lie")))
    with pytest.raises(AssertionError, match="jumped over"):
        cluster.run()
