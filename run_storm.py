# python3 run_storm.py        40 clients
# python3 run_storm.py 100    100 clients

import sys
import tempfile
import time

from graft.fault_injection.cluster import LocalCluster
from graft.fault_injection.workload import Workload

CLIENTS = 40
ATTEMPT_SECONDS = 0.5
DELAY_SECONDS = 0.1
PHASES = (("normal", 0.0), ("slow network", DELAY_SECONDS), ("normal again", 0.0))
PHASE_SECONDS = 5.0


def last_index(cluster, node_id):
    while True:
        status = cluster.status(node_id)

        if status is not None:
            return status["last_index"]


def finished_writes(workload):
    return sum(
        operation.returned_at is not None and operation.command["op"] != "get"
        for operation in workload.history.operations()
    )


def measure(cluster, workload, leader, delay_seconds):
    answers, writes, index = len(workload.answered_at), finished_writes(workload), last_index(cluster, leader)
    cluster.slow_down(delay_seconds)
    time.sleep(PHASE_SECONDS)

    return (
        len(workload.answered_at) - answers,
        finished_writes(workload) - writes,
        last_index(cluster, leader) - index,
    )


def main(clients=CLIENTS):
    if not str(clients).isdecimal() or int(clients) < 1:
        sys.exit("use: run_storm.py [clients]")

    with tempfile.TemporaryDirectory() as folder:
        cluster = LocalCluster(folder)

        try:
            cluster.start()
            leader = cluster.wait_for_leader()
            workload = Workload([cluster.client_addresses[leader]], int(clients))

            for client in workload.clients:
                client.attempt_seconds = ATTEMPT_SECONDS

            workload.start()

            for name, delay_seconds in PHASES:
                answers, writes, entries = measure(cluster, workload, leader, delay_seconds)
                print(f"{name}: {answers / PHASE_SECONDS:.0f} answers/s, {writes} writes finished, {entries} log entries added", flush=True)

            workload.stop()
        finally:
            cluster.stop()


if __name__ == "__main__":
    main(*sys.argv[1:])