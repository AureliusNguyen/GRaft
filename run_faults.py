# python3 run_faults.py none     no fault, to compare with
# python3 run_faults.py kill     kill the leader, then restart it
# python3 run_faults.py pause    freeze the leader, then wake it
# python3 run_faults.py cut      cut the leader off from the other nodes, then reconnect it
# python3 run_faults.py cut 5    the same, five times in a row

import sys
import tempfile
import time

from graft.fault_injection.cluster import LocalCluster
from graft.fault_injection.workload import Workload
from graft.linearizability.checker import Verdict, check

ROUNDS = 3
CLIENTS = 6
CALM_SECONDS = 3.0
FAULT_SECONDS = 4.0
FAULTS = {
    "none": (lambda cluster, node_id: None, lambda cluster, node_id: None),
    "kill": (LocalCluster.kill, LocalCluster.restart),
    "pause": (LocalCluster.pause, LocalCluster.resume),
    "cut": (LocalCluster.cut_off, LocalCluster.reconnect),
}


def inject(cluster, fault, rounds):
    begin, end = FAULTS[fault]

    for number in range(1, rounds + 1):
        time.sleep(CALM_SECONDS)
        leader = cluster.wait_for_leader()
        print(f"round {number}: {fault}, leader {leader}", flush=True)
        begin(cluster, leader)
        time.sleep(FAULT_SECONDS)
        end(cluster, leader)

    time.sleep(CALM_SECONDS)


def run(fault, rounds):
    with tempfile.TemporaryDirectory() as folder:
        cluster = LocalCluster(folder)

        try:
            cluster.start()
            cluster.wait_for_leader()
            workload = Workload(cluster.client_addresses.values(), CLIENTS)
            workload.start()
            inject(cluster, fault, rounds)
            workload.stop()
        finally:
            cluster.stop()

    return workload


def report(workload):
    operations = workload.history.operations()
    unfinished = sum(operation.returned_at is None for operation in operations)
    verdicts = check(operations)

    print(f"operations: {len(operations)}, without an answer: {unfinished}")
    print(f"longest time without any answer: {workload.longest_silence():.2f} s")

    for key, verdict in sorted(verdicts.items()):
        print(f"key {key}: {verdict.value}")

    return all(verdict == Verdict.LINEARIZABLE for verdict in verdicts.values())


def main(fault=None, rounds=ROUNDS):
    if fault not in FAULTS or not str(rounds).isdecimal() or int(rounds) < 1:
        sys.exit(f"use: run_faults.py {'|'.join(FAULTS)} [rounds]")

    if not report(run(fault, int(rounds))):
        sys.exit("the run did not pass as linearizable")


if __name__ == "__main__":
    main(*sys.argv[1:])