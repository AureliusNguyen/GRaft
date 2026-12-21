import random
import sys
import time
from pathlib import Path

from graft.raft.node import RaftNode, Settings
from graft.raft.server import RaftServer
from graft.transport.http_json.transport import HttpJsonTransport
from graft.transport.grpc_protobuf.transport import GrpcTransport
from graft.store.sqlite import SQLiteStore
from graft.store.in_memory import MemoryStore
from graft.api import ClientApi
from graft.raft.persistence.sqlite import SQLitePersistence
from graft.configuration import load_configuration


TICK_SECONDS = 0.05
ELECTION_TIMEOUT = 10
HEARTBEAT_INTERVAL = 3
DATA_DIR = Path("data")
CLUSTER_FILE = Path("cluster.json")
TRANSPORTS = {"http": HttpJsonTransport, "grpc": GrpcTransport}
TRANSPORT = "http"
SNAPSHOT_THRESHOLD = 1000
PRE_VOTE = True

def describe(node):
    return f"node_id: {node.node_id}, role: {node.role.value}, term: {node.current_term}"

def create(node_id, configuration, data_dir=DATA_DIR):
    node_dir = Path(data_dir) / node_id

    if node_dir.exists() and any(node_dir.iterdir()):
        sys.exit(f"{node_dir} is not empty, node {node_id} was initialized before")

    node_dir.mkdir(parents=True, exist_ok=True)
    SQLitePersistence.create(node_dir / "raft.db").close()
    print(f"created node {node_id} in {node_dir}")
    
def run(node_id, configuration, data_dir=DATA_DIR, transport_name=TRANSPORT):
    node_dir = Path(data_dir) / node_id
    
    try:
        persistence = SQLitePersistence.open(node_dir / "raft.db")
    except FileNotFoundError:
        sys.exit(f"node {node_id} has no saved state in {node_dir}. A new node needs to be created first.")
        
    peer_addresses = {peer: member.peer for peer, member in configuration.items()}
    client_addresses = {peer: member.client for peer, member in configuration.items()}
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
    transport = TRANSPORTS[transport_name](node_id=node_id, addresses=peer_addresses, listen_host=listen_host)
    raft_node.restore(persistence.load())
    server = RaftServer(node=raft_node, transport=transport, store=MemoryStore(), persistence=persistence, snapshot_threshold=SNAPSHOT_THRESHOLD)
    # server = RaftServer(node=raft_node, transport=transport, store=SQLiteStore(node_dir / "store.db"), persistence=persistence)

    transport.start()
    ClientApi(server, node_id, client_addresses, listen_host=listen_host).start()
    last_reported = None
    
    while True:
        if describe(raft_node) != last_reported:
            last_reported = describe(raft_node)
            print(f"\n{last_reported}", flush=True)
        
        server.step()
        time.sleep(TICK_SECONDS)
        
def main(command=None, node_id=None, cluster_file=CLUSTER_FILE, data_dir=DATA_DIR, transport_name=TRANSPORT):
    if command not in ("create", "run"):
        sys.exit(f"unknown command {command!r}, use create or run")

    if transport_name not in TRANSPORTS:
        sys.exit(f"unknown transport {transport_name!r}, use one of {list(TRANSPORTS)}")

    try:
        configuration = load_configuration(cluster_file)
    except (OSError, ValueError) as error:
        sys.exit(f"cannot use cluster file {cluster_file}: {error}")

    if node_id not in configuration:
        sys.exit(f"unknown node_id {node_id!r}, {cluster_file} names {list(configuration)}")

    if command == "create":
        create(node_id, configuration, data_dir)
    else:
        run(node_id, configuration, data_dir, transport_name)
    
main(*sys.argv[1:])