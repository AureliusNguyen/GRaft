"""The benchmark counts every request, the slow and the lost ones too, and reports what a client really waited."""

import threading
import time

import pytest

from graft.benchmark.measurement import (
    Measurement,
    Sample,
    answers_in_each_second,
    command_of,
    measure_failover,
    percentile,
    run_load,
    run_load_through_failover,
    summarize,
)


class FakeClient:
    def __init__(self, seconds=0.01, answer=lambda number: {"ok": True, "value": None}):
        self.seconds = seconds
        self.answer = answer
        self.commands = []

    def invoke(self, command):
        self.commands.append(command)
        time.sleep(self.seconds)
        return self.answer(len(self.commands))


def timeout(number):
    raise TimeoutError("nobody answered")


@pytest.mark.parametrize(
    ("values", "percent", "expected"),
    [([], 50, None), ([7], 50, 7), ([7], 99, 7), ([3, 1, 2], 50, 2), ([4, 3, 2, 1], 50, 2), (range(1, 101), 99, 99), (range(1, 201), 99, 198), (range(1, 51), 99, 50)],
)
def test_a_percentile_is_a_value_that_was_measured(values, percent, expected):
    assert percentile(list(values), percent) == expected


def test_a_summary_reports_speed_waits_and_failures():
    samples = [Sample(0.0, 0.1, True), Sample(0.1, 0.4, True), Sample(0.0, 0.2, True), Sample(0.4, 1.0, False)]
    result = summarize(samples, 2.0)
    assert (result.per_second, result.failed) == (1.5, 1)
    assert result.median_ms == pytest.approx(200)
    assert result.p99_ms == pytest.approx(300)


def test_an_answer_after_the_end_counts_as_a_wait_but_not_as_speed():
    result = summarize([Sample(0.0, 1.0, True), Sample(1.0, 5.0, True)], 2.0)
    assert result.per_second == 0.5
    assert result.p99_ms == pytest.approx(4000)
    assert result.failed == 0


def test_without_any_answer_there_is_no_wait_to_report():
    assert summarize([Sample(0.0, 1.0, False)], 1.0) == Measurement(0.0, None, None, 1)
    assert summarize([], 1.0) == Measurement(0.0, None, None, 0)


def test_each_answer_is_counted_in_the_second_it_arrived():
    samples = [Sample(0.0, 0.2, True), Sample(0.2, 2.0, True), Sample(0.0, 2.9, True), Sample(0.0, 1.5, False), Sample(2.9, 3.0, True), Sample(2.9, 7.0, True)]
    assert answers_in_each_second(samples, 3) == [1, 0, 2]
    assert answers_in_each_second([], 2) == [0, 0]


def test_every_client_has_its_own_key_and_every_write_a_new_value():
    assert command_of("set", 3, 7) == {"op": "set", "key": "key3", "value": 7}
    assert command_of("get", 3, 7) == {"op": "get", "key": "key3"}
    clients = [FakeClient(), FakeClient()]
    run_load(clients, "set", 0.2)
    keys = [{command["key"] for command in client.commands} for client in clients]
    assert keys == [{"key0"}, {"key1"}]
    for client in clients:
        values = [command["value"] for command in client.commands]
        assert len(values) > 3 and len(set(values)) == len(values)


def test_clients_ask_at_the_same_time_and_each_waits_for_its_answer():
    asking = []
    most = []
    lock = threading.Lock()

    class Watched(FakeClient):
        def invoke(self, command):
            with lock:
                assert command["key"] not in asking
                asking.append(command["key"])
                most.append(len(asking))
            time.sleep(0.02)
            with lock:
                asking.remove(command["key"])
            return {"ok": True}

    run_load([Watched() for _ in range(5)], "get", 0.3)
    assert max(most) == 5


def test_a_measurement_matches_what_the_clients_did():
    clients = [FakeClient(0.02) for _ in range(4)]
    result = summarize(run_load(clients, "get", 0.5), 0.5)
    asked = sum(len(client.commands) for client in clients)
    assert asked - 4 <= result.per_second * 0.5 <= asked
    assert 18 < result.median_ms < 60
    assert result.p99_ms >= result.median_ms
    assert result.failed == 0


@pytest.mark.parametrize("no_answer", [timeout, lambda number: None])
def test_a_request_without_an_answer_is_a_failure_and_the_client_goes_on(no_answer):
    client = FakeClient(answer=lambda number: no_answer(number) if number % 2 else {"ok": True})
    result = summarize(run_load([client], "get", 0.3), 0.3)
    assert len(client.commands) > 6
    assert result.failed == (len(client.commands) + 1) // 2


def test_a_mistake_in_a_client_is_not_hidden():
    def broken(number):
        raise KeyError("a mistake")

    with pytest.raises(KeyError):
        run_load([FakeClient(answer=broken)], "get", 0.1)


class FakeCluster:
    def __init__(self, client):
        self.client = client
        self.calls = []

    def wait_until_in_sync(self):
        self.calls.append("in sync")
        return "b"

    def clients(self, count):
        self.calls.append(("clients", count))
        return [self.client]

    def kill(self, node_id):
        self.calls.append(("kill", node_id))
        time.sleep(0.2)

    def restart(self, node_id):
        self.calls.append(("restart", node_id))


def test_a_failover_lasts_from_the_death_of_the_leader_to_the_next_answered_write():
    client = FakeClient(seconds=0.1)
    cluster = FakeCluster(client)
    assert 0.09 < measure_failover(cluster) < 0.19
    assert cluster.calls == ["in sync", ("clients", 1), ("kill", "b"), ("restart", "b")]
    assert [command["op"] for command in client.commands] == ["set"]


@pytest.mark.parametrize("no_answer", [timeout, lambda number: None])
def test_a_failover_that_never_ends_is_not_reported_as_a_time(no_answer):
    with pytest.raises(TimeoutError):
        measure_failover(FakeCluster(FakeClient(answer=no_answer)))


def test_a_load_through_a_failover_loses_the_leader_in_the_middle():
    cluster = FakeCluster(FakeClient(seconds=0.05))
    killed_at = []
    cluster.kill = lambda node_id: killed_at.append((node_id, time.monotonic()))
    began_at = time.monotonic()
    samples = run_load_through_failover(cluster, 1, 1, 0.4)
    [(node_id, moment)] = killed_at
    assert node_id == "b" and 0.35 < moment - began_at < 0.7
    assert samples[0].started_at < 0.1 and samples[-1].ended_at >= 1
    assert cluster.calls == ["in sync", ("clients", 1), ("restart", "b")]
    assert {command["op"] for command in cluster.client.commands} == {"set"}
