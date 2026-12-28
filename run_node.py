import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from graft.raft.node import RaftNode, Settings
from graft.raft.server import RaftServer
from graft.transport.http_json.transport import HttpJsonTransport
from graft.transport.grpc_protobuf.transport import GrpcTransport
from graft.store.in_memory import MemoryStore
from graft.raft.api import RaftApi
from graft.raft.persistence.sqlite import SQLitePersistence
from graft.configuration import load_cluster
from graft.pbft.api import PbftApi
from graft.pbft.persistence.sqlite import SQLitePbftPersistence
from graft.pbft.replica import Replica
from graft.pbft.server import PbftServer
from graft.signing import generate_private_key, load_private_key, public_key_of, save_private_key

TICK_SECONDS = 0.05
ELECTION_TIMEOUT = 10
HEARTBEAT_INTERVAL = 3
DATA_DIR = Path("data")
CLUSTER_FILE = Path("cluster.json")
TRANSPORTS = {"http": HttpJsonTransport, "grpc": GrpcTransport}
TRANSPORT = "http"
SNAPSHOT_THRESHOLD = 1000
PRE_VOTE = True
PRIVATE_KEY_FILE = "private_key"

def describe(node):
    return f"node_id: {node.node_id}, role: {node.role.value}, term: {node.current_term}"

def describe_replica(replica):
    return f"replica_id: {replica.replica_id}, view: {replica.view}"

def create_raft_node(node_dir):
    SQLitePersistence.create(node_dir / "raft.db").close()

def create_replica(node_dir):
    SQLitePbftPersistence.create(node_dir / "pbft.db").close()
    private_key = generate_private_key()
    save_private_key(node_dir / PRIVATE_KEY_FILE, private_key)
    print(f"public_key: {public_key_of(private_key).hex()}")

def create(node_id, cluster, data_dir=DATA_DIR):
    node_dir = Path(data_dir) / node_id

    if node_dir.exists() and any(node_dir.iterdir()):
        sys.exit(f"{node_dir} is not empty, node {node_id} was initialized before")

    node_dir.mkdir(parents=True, exist_ok=True)
    PROTOCOLS[cluster.protocol].create(node_dir)
    print(f"created node {node_id} in {node_dir}")

def run_forever(server, describe_state):
    last_reported = None
    next_tick = time.monotonic()

    while True:
        if describe_state() != last_reported:
            last_reported = describe_state()
            print(f"\n{last_reported}", flush=True)

        server.work_arrived.wait(max(0, next_tick - time.monotonic()))
        server.work_arrived.clear()
        time_passed = time.monotonic() >= next_tick
        server.step(time_passed)

        if time_passed:
            next_tick = time.monotonic() + TICK_SECONDS

def run_raft_node(node_id, cluster, data_dir=DATA_DIR, transport_name=TRANSPORT, server_type=RaftServer):
    configuration = cluster.configuration
    node_dir = Path(data_dir) / node_id

    try:
        persistence = SQLitePersistence.open(node_dir / "raft.db")
    except FileNotFoundError:
        sys.exit(f"node {node_id} has no saved state in {node_dir}. A new node needs to be created first.")
    except ValueError as error:
        sys.exit(f"cannot run node {node_id}: {error}")

    listen_host = configuration[node_id].listen
    peers = [peer for peer, member in configuration.items() if peer != node_id and not member.joining]
    non_voters = [peer for peer, member in configuration.items() if peer != node_id and member.joining]

    raft_node = RaftNode(
        Settings(
            node_id=node_id,
            peers=peers,
            election_timeout=ELECTION_TIMEOUT,
            heartbeat_interval=HEARTBEAT_INTERVAL,
            pre_vote=PRE_VOTE,
            joining=configuration[node_id].joining,
            non_voters=non_voters,
        ),
        rng=random.Random(),
    )
    transport = TRANSPORTS[transport_name](node_id=node_id, addresses=cluster.peer_addresses, listen_host=listen_host)
    raft_node.restore(persistence.load())
    server = server_type(node=raft_node, transport=transport, store=MemoryStore(), persistence=persistence, snapshot_threshold=SNAPSHOT_THRESHOLD)

    transport.start()
    RaftApi(server, node_id, cluster.client_addresses, listen_host=listen_host).start()
    run_forever(server, lambda: describe(raft_node))

def run_replica(replica_id, cluster, data_dir=DATA_DIR, transport_name=TRANSPORT, server_type=PbftServer):
    node_dir = Path(data_dir) / replica_id

    try:
        private_key = load_private_key(node_dir / PRIVATE_KEY_FILE)
    except FileNotFoundError:
        sys.exit(f"replica {replica_id} has no private key in {node_dir}. A new replica needs to be created first.")
    except ValueError:
        sys.exit(f"the private key of replica {replica_id} in {node_dir} is damaged")

    try:
        persistence = SQLitePbftPersistence.open(node_dir / "pbft.db")
    except FileNotFoundError:
        sys.exit(f"replica {replica_id} has no saved state in {node_dir}. A replica that lost it must not run with its old key.")
    except ValueError as error:
        sys.exit(f"cannot run replica {replica_id}: {error}")
        
    without_key = [peer for peer, public_key in cluster.public_keys.items() if public_key is None]

    if without_key:
        sys.exit(f"the cluster file has no public_key for {without_key}")

    try:
        replica = Replica(replica_id, private_key, cluster.public_keys, cluster.client_public_keys)
    except ValueError as error:
        sys.exit(f"cannot run replica {replica_id}: {error}")

    listen_host = cluster.configuration[replica_id].listen
    transport = TRANSPORTS[transport_name](node_id=replica_id, addresses=cluster.peer_addresses, listen_host=listen_host)
    server = server_type(replica, transport, MemoryStore(), persistence)

    transport.start()
    PbftApi(server, replica_id, cluster.client_addresses, listen_host=listen_host).start()
    run_forever(server, lambda: describe_replica(replica))

@dataclass(frozen=True)
class Protocol:
    create: Callable
    run: Callable

PROTOCOLS = {
    "raft": Protocol(create=create_raft_node, run=run_raft_node),
    "pbft": Protocol(create=create_replica, run=run_replica),
}

def main(command=None, node_id=None, cluster_file=CLUSTER_FILE, data_dir=DATA_DIR, transport_name=TRANSPORT):
    if command not in ("create", "run"):
        sys.exit(f"unknown command {command!r}, use create or run")

    if transport_name not in TRANSPORTS:
        sys.exit(f"unknown transport {transport_name!r}, use one of {list(TRANSPORTS)}")

    try:
        cluster = load_cluster(cluster_file)
    except (OSError, ValueError) as error:
        sys.exit(f"cannot use cluster file {cluster_file}: {error}")

    if node_id not in cluster.configuration:
        sys.exit(f"unknown node_id {node_id!r}, {cluster_file} names {list(cluster.configuration)}")

    if command == "create":
        create(node_id, cluster, data_dir)
    else:
        PROTOCOLS[cluster.protocol].run(node_id, cluster, data_dir, transport_name)

if __name__ == "__main__":
    main(*sys.argv[1:])
