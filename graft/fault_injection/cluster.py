import http.client
import json
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from graft.fault_injection.link import Link

HOST = "127.0.0.1"
PROJECT_DIR = Path(__file__).parents[2]
STATUS_TIMEOUT_SECONDS = 1.0
POLL_SECONDS = 0.05


def free_addresses(count):
    sockets = [socket.create_server((HOST, 0)) for _ in range(count)]
    addresses = [opened.getsockname() for opened in sockets]

    for opened in sockets:
        opened.close()

    return addresses


def address_text(address):
    host, port = address

    return f"{host}:{port}"


class LocalCluster:
    def __init__(self, folder, node_ids=("a", "b", "c"), transport="http"):
        self.folder = Path(folder)
        self.node_ids = list(node_ids)
        self.transport = transport
        self.peer_addresses = dict(zip(self.node_ids, free_addresses(len(self.node_ids))))
        self.client_addresses = dict(zip(self.node_ids, free_addresses(len(self.node_ids))))
        self.links = {
            (sender, receiver): Link(self.peer_addresses[receiver])
            for sender in self.node_ids
            for receiver in self.node_ids
            if sender != receiver
        }
        self.processes = {}

    def cluster_file(self, node_id):
        return self.folder / f"{node_id}.json"

    def write_cluster_file(self, node_id):
        nodes = {}

        for peer in self.node_ids:
            address = self.peer_addresses[peer] if peer == node_id else self.links[node_id, peer].address
            nodes[peer] = {"peer": address_text(address), "client": address_text(self.client_addresses[peer])}

        self.cluster_file(node_id).write_text(json.dumps({"nodes": nodes}))

    def node_command(self, command, node_id):
        return [sys.executable, "run_node.py", command, node_id, self.cluster_file(node_id), self.folder / "data", self.transport]

    def start(self):
        for link in self.links.values():
            link.start()

        for node_id in self.node_ids:
            self.write_cluster_file(node_id)
            subprocess.run(self.node_command("create", node_id), cwd=PROJECT_DIR, check=True, stdout=subprocess.DEVNULL)
            self.restart(node_id)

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

    def wait_for_leader(self, timeout_seconds=20.0):
        deadline = time.monotonic() + timeout_seconds

        while time.monotonic() < deadline:
            leader = self.leader()

            if leader is not None:
                return leader

            time.sleep(POLL_SECONDS)

        raise TimeoutError("The cluster has no leader")