# python3 run_byzantine.py                   every case below, saved in benchmarks/byzantine.json, about two minutes
# python3 run_byzantine.py raft answers      one of 3 Raft nodes lies to its clients
# python3 run_byzantine.py pbft answers      one of 4 PBFT replicas does the same
# python3 run_byzantine.py pbft stories      the primary tells different replicas different things
# python3 run_byzantine.py pbft ignores      the primary never proposes the requests of one client
# python3 run_byzantine.py pbft answers 2    two of 4 replicas tell the same lie, one more than PBFT survives

import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from graft.fault_injection.cluster import LocalCluster
from graft.fault_injection.pbft_cluster import LocalPbftCluster
from graft.fault_injection.pbft_workload import PbftWorkload
from graft.fault_injection.traitor import LIES
from graft.fault_injection.workload import Workload
from graft.linearizability.checker import Verdict, check

CLUSTERS = {"raft": LocalCluster, "pbft": LocalPbftCluster}
WORKLOADS = {
    "raft": lambda cluster: Workload(cluster.client_addresses.values(), CLIENTS),
    "pbft": lambda cluster: PbftWorkload(cluster, CLIENTS),
}
NODES = {"raft": ("a", "b", "c"), "pbft": ("a", "b", "c", "d")}
CASES = (("raft", "answers", 1), ("pbft", "answers", 1), ("pbft", "stories", 1), ("pbft", "ignores", 1), ("pbft", "answers", 2))
CLIENTS = 6
SECONDS = 10
RESULTS_FILE = Path("benchmarks") / "byzantine.json"


def run_workload(protocol, lie, liars) -> list:
    traitors = {node_id: lie for node_id in NODES[protocol][:liars]}

    with tempfile.TemporaryDirectory() as folder:
        cluster = CLUSTERS[protocol](folder, relayed=False, traitors=traitors)

        try:
            cluster.start()
            cluster.wait_until_in_sync()
            workload = WORKLOADS[protocol](cluster)
            workload.start()
            time.sleep(SECONDS)
            workload.stop()
        finally:
            cluster.stop()

    return workload.history.operations()


def count_made_up(operations) -> int:
    written = defaultdict(lambda: [None])

    for operation in operations:
        if operation.command["op"] == "set":
            written[operation.command["key"]].append(operation.command["value"])

    return sum(
        operation.result["value"] not in written[operation.command["key"]]
        for operation in operations
        if operation.result is not None
    )


def overall(verdicts) -> str:
    for verdict in (Verdict.NOT_LINEARIZABLE, Verdict.INCONCLUSIVE):
        if verdict in verdicts:
            return verdict.value

    return Verdict.LINEARIZABLE.value


def run(protocol, lie, liars) -> dict:
    operations = run_workload(protocol, lie, liars)
    answers = [operation for operation in operations if operation.result is not None]
    result = {
        "protocol": protocol,
        "nodes": len(NODES[protocol]),
        "lie": lie,
        "liars": liars,
        "answers": len(answers),
        "made_up": count_made_up(operations),
        "clients_served": len({operation.client_id for operation in answers}),
        "verdict": overall(check(operations).values()),
    }
    print(
        f"{protocol} with {liars} of {result['nodes']} nodes lying ({lie}): {result['made_up']} of {result['answers']} answers made up,"
        f" {result['clients_served']} of {CLIENTS} clients served, {result['verdict']}",
        flush=True,
    )

    return result


def run_every_case():
    results = [run(*case) for case in CASES]
    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=2) + "\n")
    print(f"saved {RESULTS_FILE}")


def main(protocol=None, lie=None, liars="1"):
    if protocol is None:
        return run_every_case()

    if lie not in LIES.get(protocol, {}) or not liars.isdecimal() or not 1 <= int(liars) <= len(NODES[protocol]):
        sys.exit("use: run_byzantine.py [raft answers | pbft answers|stories|ignores] [liars]")

    run(protocol, lie, int(liars))


if __name__ == "__main__":
    main(*sys.argv[1:])
