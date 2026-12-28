"""An intruder who replays old requests and forges new ones cannot make a PBFT cluster commit anything twice, commit anything forged, or replace a healthy primary."""

import pytest

from graft.signing import digest
from tests.pbft_cluster import PbftCluster, request
from tests.pbft_samples import batch

TIMERS = {"view_change_timeout": 60, "resend_interval": 6}
FOUR = ("a", "b", "c", "d")
SEVEN = FOUR + ("e", "f", "g")
REQUESTS = [request(number) for number in range(1, 25)]
LIMIT = 3_000
SIZES = [(FOUR, range(6)), (SEVEN, range(3))]


def cluster_of(ids, seed, liars=(), drop_rate=0.0):
    return PbftCluster(ids, seed, liars=liars, log_size=400, drop_rate=drop_rate, timers=TIMERS, intruder=True)


def everyone_committed(cluster):
    def done():
        decided = {digest(batch(each)) for each in cluster.decided_requests()}
        indexes = set(cluster.commit_indexes().values())
        return all(digest(batch(each)) in decided for each in REQUESTS) and indexes == {len(cluster.decided)}

    return done


def assert_everyone_commits(cluster, seed):
    assert cluster.pass_time_until(everyone_committed(cluster), cluster.ticks + LIMIT), (
        f"seed {seed}: after {cluster.ticks} ticks views are {cluster.views()} and commit indexes {cluster.commit_indexes()}"
    )
    logs = [cluster.committed_requests(replica_id) for replica_id in cluster.honest]
    assert all(log == logs[0] for log in logs), f"seed {seed}"
    return logs[0]


@pytest.mark.parametrize("ids, seeds", SIZES)
def test_replayed_and_forged_requests_change_nothing_in_a_healthy_cluster(ids, seeds):
    for seed in seeds:
        cluster = cluster_of(ids, seed)
        cluster.submit(REQUESTS)
        log = assert_everyone_commits(cluster, seed)
        cluster.pass_time(200)
        assert set(cluster.views().values()) == {0}, f"seed {seed}"
        assert cluster.committed_requests(ids[0]) == log, f"seed {seed}"
        assert sorted(digest(batch(each)) for each in log) == sorted(digest(batch(each)) for each in REQUESTS), f"seed {seed}"


@pytest.mark.parametrize("ids, seeds", SIZES)
def test_the_requests_of_each_client_commit_in_the_order_the_client_sent_them(ids, seeds):
    for seed in seeds:
        cluster = cluster_of(ids, seed)
        cluster.submit(REQUESTS)
        log = assert_everyone_commits(cluster, seed)
        for client in ("c0", "c1", "c2"):
            timestamps = [each.message.timestamp for each in log if each.message.client == client]
            assert timestamps == sorted(timestamps), f"seed {seed}"


@pytest.mark.parametrize("ids, seeds", SIZES)
def test_every_request_commits_although_messages_are_lost_and_an_intruder_replays_and_forges(ids, seeds):
    for seed in seeds:
        cluster = cluster_of(ids, seed, drop_rate=0.2)
        cluster.submit(REQUESTS)
        assert cluster.pass_time_until(lambda: cluster.settled_except_for_replicas_ahead(REQUESTS), LIMIT), f"seed {seed}: {cluster.views()} {cluster.commit_indexes()}"
        batches = max(cluster.logs.values(), key=len)
        assert all(log == batches[: len(log)] for log in cluster.logs.values()), f"seed {seed}"
        log = [each for committed in batches for each in committed]
        assert {digest(batch(each)) for each in log} == {digest(batch(each)) for each in REQUESTS}, f"seed {seed}"


@pytest.mark.parametrize("ids, liars, seeds", [(FOUR, ("a",), range(5)), (FOUR, ("c",), range(3)), (SEVEN, ("a", "b"), range(2))])
def test_lying_replicas_and_an_intruder_together_cannot_get_a_forged_request_committed(ids, liars, seeds):
    for seed in seeds:
        cluster = cluster_of(ids, seed, liars=liars)
        cluster.submit(REQUESTS)
        log = assert_everyone_commits(cluster, seed)
        assert {digest(batch(each)) for each in log} == {digest(batch(each)) for each in REQUESTS}, f"seed {seed}"
