"""A PBFT cluster driven only by its own timers replaces a dead or lying primary and gets every request committed although messages are lost."""

import pytest

from graft.signing import digest
from tests.pbft_cluster import PbftCluster, request
from tests.pbft_samples import batch

TIMERS = {"view_change_timeout": 60, "resend_interval": 6}
FOUR = ("a", "b", "c", "d")
SEVEN = FOUR + ("e", "f", "g")
REQUESTS = [request(number) for number in range(1, 25)]
MORE = [request(number) for number in range(50, 62)]
LIMIT = 3_000
SIZES = [(FOUR, range(6)), (SEVEN, range(3))]


def cluster_of(ids, seed, liars=(), drop_rate=0.0, checkpoint_interval=4, log_size=12):
    return PbftCluster(ids, seed, liars=liars, log_size=log_size, checkpoint_interval=checkpoint_interval, drop_rate=drop_rate, timers=TIMERS)


def everyone_committed(cluster, requests):
    def done():
        decided = {digest(batch(each)) for each in cluster.decided_requests()}
        indexes = set(cluster.commit_indexes().values())
        return all(digest(batch(each)) in decided for each in requests) and indexes == {len(cluster.decided)}

    return done


def assert_everyone_commits(cluster, requests, seed):
    assert cluster.pass_time_until(everyone_committed(cluster, requests), cluster.ticks + LIMIT), (
        f"seed {seed}: after {cluster.ticks} ticks views are {cluster.views()} and commit indexes {cluster.commit_indexes()}"
    )
    logs = [cluster.committed_requests(replica_id) for replica_id in cluster.honest]
    assert all(log == logs[0] for log in logs), f"seed {seed}"


@pytest.mark.parametrize("ids, seeds", SIZES)
def test_a_healthy_cluster_commits_everything_and_never_changes_views(ids, seeds):
    for seed in seeds:
        cluster = cluster_of(ids, seed)
        cluster.submit(REQUESTS)
        assert_everyone_commits(cluster, REQUESTS, seed)
        cluster.pass_time(200)
        assert set(cluster.views().values()) == {0}, f"seed {seed}"
        assert len(cluster.decided_requests()) == len(REQUESTS), f"seed {seed}"


@pytest.mark.parametrize("ids, seeds", SIZES)
def test_every_request_commits_everywhere_although_one_message_in_five_is_lost(ids, seeds):
    for seed in seeds:
        cluster = cluster_of(ids, seed, drop_rate=0.2)
        cluster.submit(REQUESTS)
        assert_everyone_commits(cluster, REQUESTS, seed)


@pytest.mark.parametrize("ids, seeds", SIZES)
def test_lost_messages_are_made_up_for_without_any_checkpoint(ids, seeds):
    for seed in seeds:
        cluster = cluster_of(ids, seed, drop_rate=0.2, checkpoint_interval=None, log_size=40)
        cluster.submit(REQUESTS[:12])
        assert cluster.pass_time_until(lambda: cluster.settled_except_for_replicas_ahead(REQUESTS[:12]), LIMIT), f"seed {seed}: {cluster.views()} {cluster.commit_indexes()}"


@pytest.mark.parametrize("ids, crashed, seeds", [(FOUR, ("a",), range(6)), (SEVEN, ("a",), range(3)), (SEVEN, ("a", "b"), range(3))])
def test_the_replicas_replace_crashed_primaries_by_themselves(ids, crashed, seeds):
    for seed in seeds:
        cluster = cluster_of(ids, seed, drop_rate=0.1)
        for replica_id in crashed:
            cluster.crash(replica_id)
        cluster.submit(REQUESTS)
        assert_everyone_commits(cluster, REQUESTS, seed)
        cluster.pass_time(50)
        views = set(cluster.views().values())
        assert len(views) == 1 and min(views) >= len(crashed), f"seed {seed}: {cluster.views()}"


@pytest.mark.parametrize("ids, liars, seeds", [(FOUR, ("a",), range(6)), (SEVEN, ("a", "b"), range(3)), (SEVEN, ("b", "e"), range(3))])
def test_the_replicas_replace_lying_primaries_by_themselves(ids, liars, seeds):
    for seed in seeds:
        cluster = cluster_of(ids, seed, liars=liars, drop_rate=0.1)
        cluster.submit(REQUESTS)
        assert_everyone_commits(cluster, REQUESTS, seed)
        assert cluster.primary not in liars, f"seed {seed}"


@pytest.mark.parametrize("ids, seeds", SIZES)
def test_a_primary_that_crashes_in_the_middle_of_its_work_is_replaced_and_nothing_is_lost(ids, seeds):
    for seed in seeds:
        cluster = cluster_of(ids, seed, drop_rate=0.1)
        cluster.submit(REQUESTS)
        cluster.pass_time(4 + seed)
        decided_before = dict(cluster.decided)
        cluster.crash("a")
        cluster.submit(MORE)
        assert_everyone_commits(cluster, REQUESTS + MORE, seed)
        assert min(cluster.views().values()) >= 1, f"seed {seed}"
        for number, decided in decided_before.items():
            assert cluster.decided[number] == decided, f"seed {seed}"


@pytest.mark.parametrize("checkpoint_interval, log_size", [(4, 12), (None, 40)])
def test_a_replica_that_was_cut_off_catches_up_from_what_the_others_send_again(checkpoint_interval, log_size):
    for seed in range(6):
        cluster = cluster_of(FOUR, seed, checkpoint_interval=checkpoint_interval, log_size=log_size)
        cluster.isolate("d")
        cluster.submit(REQUESTS)
        cluster.pass_time(150)
        assert cluster.commit_indexes()["d"] == 0, f"seed {seed}"
        assert len(cluster.committed_requests("b")) == len(REQUESTS), f"seed {seed}"
        cluster.reconnect("d")
        assert_everyone_commits(cluster, REQUESTS, seed)
        assert set(cluster.views().values()) == {0}, f"seed {seed}"


def test_a_primary_that_was_cut_off_follows_the_new_view_when_it_comes_back():
    for seed in range(6):
        cluster = cluster_of(FOUR, seed)
        cluster.isolate("a")
        cluster.submit(REQUESTS)
        assert cluster.pass_time_until(lambda: len(cluster.committed_requests("b")) >= len(REQUESTS), LIMIT), f"seed {seed}"
        assert cluster.views()["a"] == 0, f"seed {seed}"
        cluster.reconnect("a")
        assert_everyone_commits(cluster, REQUESTS, seed)
        cluster.pass_time(50)
        assert set(cluster.views().values()) == {1}, f"seed {seed}"


def test_without_sending_again_a_lost_message_stops_a_replica_for_good():
    stuck = 0
    for seed in range(6):
        timers = {"view_change_timeout": 60, "resend_interval": 1_000_000}
        cluster = PbftCluster(FOUR, seed, log_size=40, drop_rate=0.2, timers=timers)
        cluster.submit(REQUESTS[:12])
        stuck += not cluster.pass_time_until(everyone_committed(cluster, REQUESTS[:12]), 600)
    assert stuck > 0
