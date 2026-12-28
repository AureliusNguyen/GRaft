"""Clusters of PBFT servers execute every request once and in one order, and clients accept only true results, with lost messages, crashed replicas and replicas that lie."""

import pytest

from graft.pbft.messages import Commit, PrePrepare
from graft.signing import Signer, digest
from tests.pbft_samples import batch, signed_request
from tests.pbft_server_cluster import PbftServerCluster

FOUR = ("a", "b", "c", "d")
SEVEN = ("a", "b", "c", "d", "e", "f", "g")
SEEDS = range(6)


def writes(count):
    return [{"op": "set", "key": f"k{number % 4}", "value": number} for number in range(count)]


def expected_data(count):
    data = {}
    for operation in writes(count):
        data[operation["key"]] = operation["value"]
    return data


def everyone_caught_up(cluster):
    return lambda: set(cluster.last_applied().values()) == {max(cluster.executed)}


def results_of(cluster):
    return {operation["value"]: result for operation, signed, result in cluster.accepted}


@pytest.mark.parametrize("seed", SEEDS)
def test_four_servers_execute_every_request_and_every_client_accepts_its_results(seed):
    cluster = PbftServerCluster(FOUR, seed)
    cluster.ask_everyone(writes(24))
    assert cluster.run_until(cluster.all_answered)
    assert results_of(cluster) == {number: {"ok": True, "value": number} for number in range(24)}
    assert cluster.run_until(everyone_caught_up(cluster))
    assert all(data == expected_data(24) for data in cluster.data().values())
    assert set(cluster.views().values()) == {0}


def test_a_client_reads_back_what_it_wrote_through_the_log():
    cluster = PbftServerCluster(FOUR, 1)
    cluster.ask("c1", [{"op": "set", "key": "x", "value": 5}, {"op": "get", "key": "x"}, {"op": "delete", "key": "x"}, {"op": "get", "key": "x", "again": True}])
    assert cluster.run_until(cluster.all_answered)
    assert [result["value"] for operation, signed, result in cluster.accepted] == [5, 5, 5, None]


@pytest.mark.parametrize("liar", FOUR)
@pytest.mark.parametrize("seed", range(3))
def test_one_replica_with_a_false_state_never_gets_a_lie_accepted(liar, seed):
    cluster = PbftServerCluster(FOUR, seed, liars=[liar])
    cluster.ask_everyone(writes(16))
    assert cluster.run_until(cluster.all_answered)
    assert results_of(cluster) == {number: {"ok": True, "value": number} for number in range(16)}
    assert all(data == expected_data(16) for data in cluster.data().values())


@pytest.mark.parametrize("seed", range(3))
def test_seven_servers_tolerate_two_replicas_with_a_false_state(seed):
    cluster = PbftServerCluster(SEVEN, seed, liars=["a", "e"])
    cluster.ask_everyone(writes(12))
    assert cluster.run_until(cluster.all_answered)
    assert results_of(cluster) == {number: {"ok": True, "value": number} for number in range(12)}


@pytest.mark.parametrize("crashed", ["a", "c"])
@pytest.mark.parametrize("seed", range(3))
def test_one_crashed_replica_does_not_stop_the_cluster(crashed, seed):
    cluster = PbftServerCluster(FOUR, seed)
    cluster.crash(crashed)
    cluster.ask_everyone(writes(12))
    assert cluster.run_until(cluster.all_answered)
    assert len(cluster.accepted) == 12
    assert cluster.run_until(everyone_caught_up(cluster))
    assert all(data == expected_data(12) for data in cluster.data().values())
    assert all(view >= 1 for view in cluster.views().values()) == (crashed == "a")


@pytest.mark.parametrize("seed", range(3))
def test_the_primary_crashes_in_the_middle_and_every_request_is_still_executed_once(seed):
    cluster = PbftServerCluster(FOUR, seed)
    cluster.ask_everyone(writes(20))
    assert cluster.run_until(lambda: len(cluster.accepted) >= 6)
    cluster.crash("a")
    assert cluster.run_until(cluster.all_answered)
    assert sorted(results_of(cluster)) == list(range(20))
    assert all(data == expected_data(20) for data in cluster.data().values())


@pytest.mark.parametrize("seed", SEEDS)
def test_lost_and_late_messages_delay_the_answers_and_never_change_them(seed):
    cluster = PbftServerCluster(FOUR, seed, drop_rate=0.1, max_delay=3)
    cluster.ask_everyone(writes(20))
    assert cluster.run_until(cluster.all_answered, limit=20_000)
    assert results_of(cluster) == {number: {"ok": True, "value": number} for number in range(20)}


@pytest.mark.parametrize("seed", range(4))
def test_lost_messages_and_a_replica_with_a_false_state_together(seed):
    cluster = PbftServerCluster(FOUR, seed, liars=["b"], drop_rate=0.05, max_delay=2)
    cluster.ask_everyone(writes(16))
    assert cluster.run_until(cluster.all_answered, limit=20_000)
    assert results_of(cluster) == {number: {"ok": True, "value": number} for number in range(16)}


@pytest.mark.parametrize("seed", range(4))
def test_requests_replayed_by_an_intruder_are_never_executed_again(seed):
    cluster = PbftServerCluster(FOUR, seed, intruder=True)
    cluster.ask_everyone(writes(24))
    assert cluster.run_until(cluster.all_answered)
    for _ in range(100):
        cluster.step()
    assert sum(len(commands) for commands in cluster.executed.values()) == 24
    assert all(data == expected_data(24) for data in cluster.data().values())


def test_a_request_handed_to_one_backup_is_relayed_and_executed_without_a_view_change():
    cluster = PbftServerCluster(FOUR, 3)
    cluster.ask("c1", [{"op": "set", "key": "x", "value": 1}])
    assert cluster.run_until(lambda: set(cluster.last_applied().values()) == {1}, limit=30, only_to=["c"])
    assert set(cluster.views().values()) == {0}
    assert cluster.accepted == []
    assert cluster.run_until(cluster.all_answered, limit=60)
    assert cluster.accepted[0][2] == {"ok": True, "value": 1}
    assert set(cluster.last_applied().values()) == {1}


@pytest.mark.parametrize("liars", [(), ("b",)])
def test_checkpoints_of_the_real_state_become_stable_and_the_log_is_cut(liars):
    cluster = PbftServerCluster(FOUR, 2, liars=liars, log_size=8, checkpoint_interval=4)
    cluster.ask("c1", writes(30))
    assert cluster.run_until(cluster.all_answered)
    assert cluster.run_until(lambda: set(cluster.low_watermarks().values()) == {28})
    assert set(cluster.last_applied().values()) == {30}
    for server in cluster.honest.values():
        assert not any(number <= 28 for number in server.replica.committed)


def test_a_lying_primary_that_proposes_an_old_request_again_gets_it_committed_and_not_executed():
    cluster = PbftServerCluster(FOUR, 4, liars=["a"])
    cluster.crash("a")
    first = signed_request({"op": "set", "key": "x", "value": 1}, 1, "c1")
    second = signed_request({"op": "set", "key": "x", "value": 2}, 2, "c1")
    liar = Signer("a", cluster.keys["a"])
    for sequence_number, request in enumerate([first, second, first, first], start=1):
        for kind in (PrePrepare(sender="a", view=0, sequence_number=sequence_number, digest=digest(batch(request)), requests=batch(request)), Commit(sender="a", view=0, sequence_number=sequence_number, digest=digest(batch(request)))):
            for receiver in ("b", "c", "d"):
                cluster.network.send("a", receiver, liar.sign(kind))
    assert cluster.run_until(lambda: set(cluster.last_applied().values()) == {4}, limit=30)
    assert all(server.replica.commit_index == 4 for server in cluster.honest.values())
    assert all(data == {"x": 2} for data in cluster.data().values())
    assert [cluster.executed[number] for number in (1, 2, 3, 4)] == [[first.message.operation], [second.message.operation], [], []]
