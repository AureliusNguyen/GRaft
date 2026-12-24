# python3 run_client.py c1 create          make a key for client c1 and print its public key
# python3 run_client.py c1 set x '[1, 2]'  store a JSON value
# python3 run_client.py c1 get x
# python3 run_client.py c1 delete x
import json
import sys
from pathlib import Path

from graft.configuration import load_cluster
from graft.pbft.client.client import Client
from graft.pbft.client.http_client import HttpClient
from graft.pbft.client.timestamp_file import TimestampFile
from graft.signing import generate_private_key, load_private_key, public_key_of, save_private_key

DATA_DIR = Path("data")
CLUSTER_FILE = Path("cluster.json")
PRIVATE_KEY_FILE = "private_key"
TIMESTAMP_FILE = "timestamp"
OPERATIONS = {"set": 2, "get": 1, "delete": 1}


def create(client_id):
    client_dir = DATA_DIR / client_id

    if client_dir.exists() and any(client_dir.iterdir()):
        sys.exit(f"{client_dir} is not empty, client {client_id} was created before")

    client_dir.mkdir(parents=True, exist_ok=True)
    private_key = generate_private_key()
    save_private_key(client_dir / PRIVATE_KEY_FILE, private_key)
    print(f"public_key: {public_key_of(private_key).hex()}")


def operation_of(command, arguments):
    if len(arguments) != OPERATIONS[command]:
        sys.exit(f"{command} takes {OPERATIONS[command]} more, got {len(arguments)}")

    operation = {"op": command, "key": arguments[0]}

    if command == "set":
        try:
            operation["value"] = json.loads(arguments[1])
        except ValueError:
            sys.exit(f"the value must be JSON, got {arguments[1]!r}")

    return operation


def invoke(client_id, operation):
    client_dir = DATA_DIR / client_id

    try:
        cluster = load_cluster(CLUSTER_FILE)
    except (OSError, ValueError) as error:
        sys.exit(f"cannot use cluster file {CLUSTER_FILE}: {error}")

    try:
        private_key = load_private_key(client_dir / PRIVATE_KEY_FILE)
    except FileNotFoundError:
        sys.exit(f"client {client_id} has no private key in {client_dir}. A new client needs to be created first.")
    except ValueError:
        sys.exit(f"the private key of client {client_id} in {client_dir} is damaged")

    if cluster.client_public_keys.get(client_id) != public_key_of(private_key):
        sys.exit(f"the cluster file does not give client {client_id} the public key of its private key")

    if cluster.protocol != "pbft" or None in cluster.public_keys.values():
        sys.exit("the cluster file must describe a PBFT cluster with a public_key for every node")

    timestamps = TimestampFile(client_dir / TIMESTAMP_FILE)
    client = HttpClient(Client(client_id, private_key, cluster.public_keys), cluster.client_addresses, timestamps)

    try:
        print(json.dumps(client.invoke(operation)))
    except (TimeoutError, ValueError) as error:
        sys.exit(f"{type(error).__name__}: {error}")


def main(client_id=None, command=None, *arguments):
    if client_id is None or command not in ("create", *OPERATIONS):
        sys.exit("use: run_client.py <client_id> create|set|get|delete [key] [value]")

    if command == "create":
        create(client_id)
    else:
        invoke(client_id, operation_of(command, arguments))
        
if __name__ == "__main__":
    main(*sys.argv[1:])
