"""Honest PBFT replicas never commit different requests under the same sequence number, whatever the liars send and in whatever order messages arrive."""

import random

import pytest

from graft.pbft.messages import Commit, Prepare
from graft.signing import digest
from tests.pbft_cluster import PbftCluster, request

SEEDS = range(30)
FOUR = ("a", "b", "c", "d")
FIVE = FOUR + ("e",)
SEVEN = FOUR + ("e", "f", "g")
REQUESTS = [request(number) for number in range(1, 9)]


def proposed(cluster, requests=REQUESTS):
    for each in requests:
        cluster.propose(each)
    cluster.run()
    return cluster


@pytest.mark.parametrize("ids", [("a",), ("a", "b"), ("a", "b", "c"), FOUR, FIVE, SEVEN])
def test_honest_replicas_all_commit_every_request_in_the_order_the_primary_gave(ids):
    for seed in SEEDS:
        cluster = proposed(PbftCluster(ids, seed))
        for replica_id in ids:
            assert cluster.committed_requests(replica_id) == REQUESTS, f"seed {seed}, replica {replica_id}"


@pytest.mark.parametrize("ids, liars", [(FOUR, ("d",)), (FOUR, ("b",)), (FIVE, ("c",)), (SEVEN, ("c", "f")), (SEVEN, ("b", "g"))])
def test_lying_backups_cannot_stop_or_split_the_honest_replicas(ids, liars):
    for seed in SEEDS:
        cluster = proposed(PbftCluster(ids, seed, liars=liars))
        for replica_id in cluster.honest:
            assert cluster.committed_requests(replica_id) == REQUESTS, f"seed {seed}, replica {replica_id}"


@pytest.mark.parametrize("ids, size", [(FOUR, 2), (SEVEN, 3)])
def test_too_few_honest_replicas_commit_nothing(ids, size):
    for seed in range(10):
        cluster = PbftCluster(ids, seed, liars=ids[size:])
        cluster.lie = lambda liar, sequence_number: None
        proposed(cluster)
        assert set(cluster.commit_indexes().values()) == {0}, f"seed {seed}"


@pytest.mark.parametrize(
    "ids, sides",
    [
        (FOUR, (("b",), ("c", "d"))),
        (FOUR, (("b", "c"), ("d",))),
        (FIVE, (("b", "c"), ("d", "e"))),
        (FIVE, (("b",), ("c", "d", "e"))),
        (SEVEN, (("b", "c", "d"), ("e", "f", "g"))),
        (SEVEN, (("b", "c"), ("d", "e", "f", "g"))),
    ],
)
def test_a_primary_that_tells_two_sides_two_different_things_cannot_make_them_commit_both(ids, sides):
    for seed in SEEDS:
        cluster = PbftCluster(ids, seed, liars=("a",))
        for sequence_number in (1, 2, 3):
            first, second = request(sequence_number), request(100 + sequence_number)
            request_for = {receiver: first for receiver in sides[0]} | {receiver: second for receiver in sides[1]}
            cluster.equivocate(sequence_number, request_for)
        cluster.run()


@pytest.mark.parametrize("ids, liars", [(FOUR, ("a",)), (FIVE, ("a",)), (SEVEN, ("a", "d")), (SEVEN, ("a", "g"))])
def test_a_lying_primary_with_lying_helpers_cannot_split_the_honest_replicas(ids, liars):
    for seed in SEEDS:
        cluster = PbftCluster(ids, seed, liars=liars)
        sides = random.Random(seed)
        backups = [replica_id for replica_id in ids if replica_id not in liars]
        for sequence_number in (1, 2, 3, 4):
            choices = [request(sequence_number), request(100 + sequence_number), request(200 + sequence_number)]
            cluster.equivocate(sequence_number, {receiver: sides.choice(choices) for receiver in backups})
        cluster.run()


def test_the_larger_side_of_a_lying_primary_can_commit_and_the_smaller_side_cannot():
    for seed in SEEDS:
        cluster = PbftCluster(FOUR, seed, liars=("a",))
        cluster.lie = lambda liar, sequence_number: None
        cluster.equivocate(1, {"b": request(1), "c": request(101), "d": request(101)})
        cluster.run()
        assert cluster.commit_indexes()["b"] == 0, f"seed {seed}"
        assert cluster.commit_indexes()["c"] == cluster.commit_indexes()["d"] == 1, f"seed {seed}"
        assert cluster.committed_requests("c") == [request(101)], f"seed {seed}"


def test_a_cluster_with_one_liar_too_many_can_be_split():
    split = 0
    for seed in SEEDS:
        cluster = PbftCluster(FOUR, seed, liars=("a", "d"))
        cluster.lie = lambda liar, sequence_number: None
        cluster.equivocate(1, {"b": request(1), "c": request(101)})
        for receiver, proposed_request in (("b", request(1)), ("c", request(101))):
            cluster.send(receiver, cluster.sign(Prepare("d", 0, 1, digest(proposed_request))))
            cluster.send(receiver, cluster.sign(Commit("d", 0, 1, digest(proposed_request))))
        try:
            cluster.run()
        except AssertionError:
            split += 1
    assert split == len(SEEDS)
