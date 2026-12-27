import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass


@dataclass(frozen=True)
class Sample:
    started_at: float
    ended_at: float
    answered: bool


@dataclass(frozen=True)
class Measurement:
    per_second: float
    median_ms: float | None
    p99_ms: float | None
    failed: int


def percentile(values, percent):
    if not values:
        return None

    return sorted(values)[math.ceil(len(values) * percent / 100) - 1]


def summarize(samples, seconds) -> Measurement:
    answered = [sample for sample in samples if sample.answered]
    in_time = [sample for sample in answered if sample.ended_at <= seconds]
    waits_ms = [(sample.ended_at - sample.started_at) * 1000 for sample in answered]

    return Measurement(
        per_second=len(in_time) / seconds,
        median_ms=percentile(waits_ms, 50),
        p99_ms=percentile(waits_ms, 99),
        failed=len(samples) - len(answered),
    )


def answers_in_each_second(samples, seconds) -> list:
    counts = [0] * seconds

    for sample in samples:
        if sample.answered and sample.ended_at < seconds:
            counts[int(sample.ended_at)] += 1

    return counts


def command_of(operation, client_number, number) -> dict:
    command = {"op": operation, "key": f"key{client_number}"}

    if operation == "set":
        command["value"] = number

    return command


def is_answered(client, command) -> bool:
    try:
        return client.invoke(command) is not None
    except TimeoutError:
        return False


def run_client(client, client_number, operation, began_at, seconds) -> list:
    samples = []

    while (started_at := time.monotonic() - began_at) < seconds:
        answered = is_answered(client, command_of(operation, client_number, len(samples)))
        samples.append(Sample(started_at, time.monotonic() - began_at, answered))

    return samples


def run_load(clients, operation, seconds) -> list:
    with ThreadPoolExecutor(len(clients)) as pool:
        began_at = time.monotonic()
        runs = [
            pool.submit(run_client, client, client_number, operation, began_at, seconds)
            for client_number, client in enumerate(clients)
        ]

    return [sample for run in runs for sample in run.result()]


def run_load_through_failover(cluster, client_count, seconds, kill_after) -> list:
    leader = cluster.wait_until_in_sync()
    clients = cluster.clients(client_count)
    killer = threading.Timer(kill_after, cluster.kill, [leader])
    killer.start()
    samples = run_load(clients, "set", seconds)
    killer.join()
    cluster.restart(leader)

    return samples


def measure_failover(cluster) -> float:
    leader = cluster.wait_until_in_sync()
    [client] = cluster.clients(1)
    cluster.kill(leader)
    killed_at = time.monotonic()

    if not is_answered(client, command_of("set", 0, 0)):
        raise TimeoutError("No write was answered after the leader was killed")

    seconds = time.monotonic() - killed_at
    cluster.restart(leader)

    return seconds
