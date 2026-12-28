# python3 run_race.py    race GRaft against etcd and ZooKeeper, 3 nodes each, on this machine
#
# Needs Go and Java. The first run downloads etcd and ZooKeeper into ~/.cache/graft-race.
# All three get the same load generator, save every write to disk and never answer with old data.
# Takes about seven minutes, prints a table and saves it in benchmarks/race.json.

import hashlib
import json
import subprocess
import tarfile
import tempfile
import threading
import urllib.request
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from graft.benchmark.measurement import Sample, percentile, summarize
from graft.benchmark.rivals import EtcdCluster, ZooKeeperCluster
from graft.fault_injection.cluster import LocalCluster, address_text

TOOLS_DIR = Path.home() / ".cache" / "graft-race"
LOADER_DIR = Path(__file__).parent / "graft" / "benchmark" / "loader"
RESULTS_FILE = Path("benchmarks") / "race.json"
OPERATIONS = ("write", "read")
CLIENT_COUNTS = (1, 16, 64)
SECONDS = 10
WARM_UP_CLIENTS = 16
WARM_UP_SECONDS = 5
FAILOVERS = 5
FAILOVER_SECONDS = 6
KILL_AFTER = 2
RETRY_MS = 1000
FAILOVER_RETRY_MS = 100


@dataclass(frozen=True)
class Download:
    url: str
    sha256: str
    program: str


DOWNLOADS = {
    "etcd": Download(
        "https://github.com/etcd-io/etcd/releases/download/v3.7.5/etcd-v3.7.5-linux-amd64.tar.gz",
        "c94423a71b2fd7ce4f291968ae7d7bc76194ee16b99d2d8a83001f25f64712b4",
        "etcd-v3.7.5-linux-amd64/etcd",
    ),
    "zookeeper": Download(
        "https://archive.apache.org/dist/zookeeper/zookeeper-3.9.7/apache-zookeeper-3.9.7-bin.tar.gz",
        "d87db41fc53cf06966497489be6ee604b9bbd5f53871183a252371db75f7617c",
        "apache-zookeeper-3.9.7-bin",
    ),
}
CLUSTERS = {
    "graft": lambda folder: LocalCluster(folder, relayed=False),
    "etcd": lambda folder: EtcdCluster(folder, install(DOWNLOADS["etcd"])),
    "zookeeper": lambda folder: ZooKeeperCluster(folder, install(DOWNLOADS["zookeeper"])),
}


def install(download) -> Path:
    program = TOOLS_DIR / download.program

    if program.exists():
        return program

    TOOLS_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile() as archive:
        with urllib.request.urlopen(download.url) as response:
            archive.write(response.read())

        archive.flush()

        if hashlib.sha256(Path(archive.name).read_bytes()).hexdigest() != download.sha256:
            raise ValueError(f"{download.url} is not the file it should be")

        with tarfile.open(archive.name) as files:
            files.extractall(TOOLS_DIR, filter="data")

    return program


def build_loader() -> Path:
    loader = TOOLS_DIR / "loader"
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["go", "build", "-o", loader, "."], cwd=LOADER_DIR, check=True)

    return loader


@contextmanager
def running_cluster(system):
    with tempfile.TemporaryDirectory() as folder:
        cluster = CLUSTERS[system](folder)

        try:
            cluster.start()
            cluster.wait_until_in_sync()
            yield cluster
        finally:
            cluster.stop()


def run_loader(loader, system, operation, clients, seconds, addresses, retry_ms=RETRY_MS) -> list:
    command = [loader, system, operation, str(clients), str(seconds), str(retry_ms), *map(address_text, addresses)]
    output = subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout

    return [Sample(**sample) for sample in json.loads(output)]


def measure_load(loader, system, cluster) -> list:
    leader = [cluster.client_addresses[cluster.wait_until_in_sync()]]
    run_loader(loader, system, "write", WARM_UP_CLIENTS, WARM_UP_SECONDS, leader)
    rows = []

    for operation in OPERATIONS:
        for clients in CLIENT_COUNTS:
            result = summarize(run_loader(loader, system, operation, clients, SECONDS, leader), SECONDS)
            rows.append({"operation": operation, "clients": clients, **asdict(result)})
            print(
                f"{system:9} {operation:5} {clients:8} {result.per_second:11.0f}"
                f" {result.median_ms:10.1f} {result.p99_ms:8.1f} {result.failed:7}",
                flush=True,
            )

    return rows


def measure_failover(loader, system, cluster) -> float:
    leader = cluster.wait_until_in_sync()
    killer = threading.Timer(KILL_AFTER, cluster.kill, [leader])
    killer.start()
    samples = run_loader(loader, system, "write", 1, FAILOVER_SECONDS, cluster.client_addresses.values(), FAILOVER_RETRY_MS)
    killer.join()
    cluster.restart(leader)

    if not all(sample.answered for sample in samples):
        raise TimeoutError(f"{system} did not recover after its leader was killed")

    return max(sample.ended_at - sample.started_at for sample in samples)


def race(loader, system) -> dict:
    with running_cluster(system) as cluster:
        load = measure_load(loader, system, cluster)
        failovers = [measure_failover(loader, system, cluster) for _ in range(FAILOVERS)]

    print(f"{system:9} failover: median {percentile(failovers, 50):.2f} s, slowest {max(failovers):.2f} s", flush=True)

    return {"load": load, "failover_seconds": failovers}


def main():
    loader = build_loader()
    print(f"{'':9} {'':5} {'clients':>8} {'per second':>11} {'median ms':>10} {'p99 ms':>8} {'failed':>7}")
    results = {system: race(loader, system) for system in CLUSTERS}
    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=2) + "\n")
    print(f"saved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
