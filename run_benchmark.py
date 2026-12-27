# python3 run_benchmark.py raft         3 nodes over HTTP
# python3 run_benchmark.py pbft         4 nodes over HTTP
# python3 run_benchmark.py raft grpc    the same over gRPC
#
# Every row gets a cluster of its own, so no row pays for the load of another.
# Each run takes about three minutes, prints a table and saves it in benchmarks/.

import json
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from graft.benchmark.measurement import (
    answers_in_each_second,
    measure_failover,
    percentile,
    run_load,
    run_load_through_failover,
    summarize,
)
from graft.fault_injection.cluster import LocalCluster
from graft.fault_injection.pbft_cluster import LocalPbftCluster

CLUSTERS = {"raft": LocalCluster, "pbft": LocalPbftCluster}
CLUSTER_SIZES = {"raft": 3, "pbft": 4}
TRANSPORTS = ("http", "grpc")
OPERATIONS = {"write": "set", "read": "get"}
CLIENT_COUNTS = (1, 16, 64)
SECONDS = 10
FAILOVERS = 5
STEADY_CLIENTS = 16
STEADY_SECONDS = 20
KILL_AFTER = 5
FAILOVER_SECONDS = 15
RESULTS_DIR = Path("benchmarks")


@contextmanager
def fresh_cluster(protocol, transport):
    with tempfile.TemporaryDirectory() as folder:
        cluster = CLUSTERS[protocol](folder, transport=transport, relayed=False)

        try:
            cluster.start()
            cluster.wait_until_in_sync()
            yield cluster
        finally:
            cluster.stop()


def milliseconds(value):
    return "-" if value is None else f"{value:.0f}"


def measure_load(protocol, transport) -> list:
    print(f"{'':5} {'clients':>8} {'per second':>11} {'median ms':>10} {'p99 ms':>8} {'failed':>7}")
    rows = []

    for name, operation in OPERATIONS.items():
        for count in CLIENT_COUNTS:
            with fresh_cluster(protocol, transport) as cluster:
                result = summarize(run_load(cluster.clients(count), operation, SECONDS), SECONDS)

            rows.append({"operation": name, "clients": count, **asdict(result)})
            print(
                f"{name:5} {count:8} {result.per_second:11.1f} {milliseconds(result.median_ms):>10}"
                f" {milliseconds(result.p99_ms):>8} {result.failed:7}",
                flush=True,
            )

    return rows


def measure_steady(protocol, transport) -> list:
    with fresh_cluster(protocol, transport) as cluster:
        samples = run_load(cluster.clients(STEADY_CLIENTS), "set", STEADY_SECONDS)

    return answers_in_each_second(samples, STEADY_SECONDS)


def measure_failovers(protocol, transport) -> dict:
    with fresh_cluster(protocol, transport) as cluster:
        seconds = [measure_failover(cluster) for _ in range(FAILOVERS)]

    print(f"failover: median {percentile(seconds, 50):.2f} s, slowest {max(seconds):.2f} s, {FAILOVERS} times", flush=True)

    with fresh_cluster(protocol, transport) as cluster:
        samples = run_load_through_failover(cluster, STEADY_CLIENTS, FAILOVER_SECONDS, KILL_AFTER)

    return {
        "seconds": seconds,
        "killed_after": KILL_AFTER,
        "answers_in_each_second": answers_in_each_second(samples, FAILOVER_SECONDS),
    }


def main(protocol=None, transport="http"):
    if protocol not in CLUSTERS or transport not in TRANSPORTS:
        sys.exit(f"use: run_benchmark.py {'|'.join(CLUSTERS)} [{'|'.join(TRANSPORTS)}]")

    print(f"{protocol}, {CLUSTER_SIZES[protocol]} nodes, {transport}")
    results = {
        "protocol": protocol,
        "nodes": CLUSTER_SIZES[protocol],
        "transport": transport,
        "load": measure_load(protocol, transport),
        "steady": measure_steady(protocol, transport),
        "failover": measure_failovers(protocol, transport),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{protocol}_{transport}.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"saved {path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
