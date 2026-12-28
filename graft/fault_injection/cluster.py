import http.client
import json
import random
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from graft.fault_injection.client import RecordingClient
from graft.fault_injection.link import Link
from graft.linearizability.history import History

HOST = "127.0.0.1"
PROJECT_DIR = Path(__file__).parents[2]
PORTS = range(20000, 32000)
STATUS_TIMEOUT_SECONDS = 1.0
CLIENT_SECONDS = 10.0
POLL_SECONDS = 0.05


def free_addresses(count):
    addresses = []

    for port in random.sample(PORTS, len(PORTS)):
        if len(addresses) == count:
            break

        try:
            socket.create_server((HOST, port)).close()
        except OSError:
            continue

        addresses.append((HOST, port))

    return addresses


def address_text(address):
    host, port = address

    return f"{host}:{port}"


class LocalCluster:
    def __init__(self, folder, node_ids=("a", "b", "c"), transport="http", relayed=True, traitors=None):
        self.folder = Path(folder)
        self.node_ids = list(node_ids)
        self.transport = transport
        self.traitors = dict(traitors or {})
        addresses = free_addresses(2 * len(self.node_ids))
        self.peer_addresses = dict(zip(self.node_ids, addresses))
        self.client_addresses = dict(zip(self.node_ids, addresses[len(self.node_ids):]))
        self.links = {
            (sender, receiver): Link(self.peer_addresses[receiver])
            for sender in self.node_ids
            for receiver in self.node_ids
            if relayed and sender != receiver
        }
        self.processes = {}

    def cluster_file(self, node_id):
        return self.folder / f"{node_id}.json"

    def peer_address_for(self, node_id, peer):
        link = self.links.get((node_id, peer))

        return self.peer_addresses[peer] if link is None else link.address

    def describe(self, node_id) -> dict:
        nodes = {
            peer: {
                "peer": address_text(self.peer_address_for(node_id, peer)),
                "client": address_text(self.client_addresses[peer]),
            }
            for peer in self.node_ids
        }

        return {"nodes": nodes}

    def write_cluster_file(self, node_id):
        self.cluster_file(node_id).write_text(json.dumps(self.describe(node_id)))

    def node_command(self, command, node_id):
        if command == "run" and node_id in self.traitors:
            program = ["run_traitor.py", self.traitors[node_id]]
        else:
            program = ["run_node.py", command]

        return [sys.executable, *program, node_id, self.cluster_file(node_id), self.folder / "data", self.transport]

    def start(self):
        for link in self.links.values():
            link.start()

        self.create_nodes()

        for node_id in self.node_ids:
            self.restart(node_id)

    def create_nodes(self):
        for node_id in self.node_ids:
            self.write_cluster_file(node_id)
            subprocess.run(self.node_command("create", node_id), cwd=PROJECT_DIR, check=True, stdout=subprocess.DEVNULL)

    def stop(self):
        for node_id in self.processes:
            self.kill(node_id)

        for link in self.links.values():
            link.stop()

    def kill(self, node_id):
        self.processes[node_id].kill()
        self.processes[node_id].wait()

    def restart(self, node_id):
        with open(self.folder / f"{node_id}.log", "a") as log:
            self.processes[node_id] = subprocess.Popen(
                self.node_command("run", node_id), cwd=PROJECT_DIR, stdout=log, stderr=subprocess.STDOUT
            )

    def pause(self, node_id):
        self.processes[node_id].send_signal(signal.SIGSTOP)

    def resume(self, node_id):
        self.processes[node_id].send_signal(signal.SIGCONT)

    def links_of(self, node_id):
        return [link for ends, link in self.links.items() if node_id in ends]

    def cut_off(self, node_id):
        for link in self.links_of(node_id):
            link.cut()

    def reconnect(self, node_id):
        for link in self.links_of(node_id):
            link.heal()
    
    def slow_down(self, delay_seconds):
        for link in self.links.values():
            link.delay_seconds = delay_seconds
    
    def status(self, node_id):
        connection = http.client.HTTPConnection(*self.client_addresses[node_id], timeout=STATUS_TIMEOUT_SECONDS)

        try:
            connection.request("GET", "/status")
            return json.loads(connection.getresponse().read())
        except (OSError, http.client.HTTPException, ValueError):
            return None
        finally:
            connection.close()

    def leader(self):
        statuses = [self.status(node_id) for node_id in self.node_ids]
        leaders = [status for status in statuses if status is not None and status["role"] == "leader"]

        if not leaders:
            return None

        return max(leaders, key=lambda status: status["term"])["node_id"]

    def wait_until(self, find, timeout_seconds, complaint):
        deadline = time.monotonic() + timeout_seconds

        while time.monotonic() < deadline:
            found = find()

            if found is not None:
                return found

            time.sleep(POLL_SECONDS)

        raise TimeoutError(complaint)

    def wait_for_leader(self, timeout_seconds=20.0):
        return self.wait_until(self.leader, timeout_seconds, "The cluster has no leader")

    def leader_in_sync(self):
        statuses = [self.status(node_id) for node_id in self.node_ids]

        if None in statuses or len({status["last_applied"] for status in statuses}) > 1:
            return None

        return self.leader()

    def wait_until_in_sync(self, timeout_seconds=30.0):
        return self.wait_until(self.leader_in_sync, timeout_seconds, "The nodes did not catch up with each other")

    def clients(self, count) -> list:
        leader = self.wait_for_leader()
        addresses = [self.client_addresses[node_id] for node_id in sorted(self.node_ids, key=lambda node_id: node_id != leader)]

        return [
            RecordingClient(f"client{number}", addresses, History(), attempt_seconds=CLIENT_SECONDS, operation_seconds=CLIENT_SECONDS)
            for number in range(count)
        ]
