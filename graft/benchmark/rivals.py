import http.client
import json
import os
import re
import socket
from pathlib import Path

from graft.fault_injection.cluster import HOST, STATUS_TIMEOUT_SECONDS, LocalCluster, address_text, free_addresses


class RivalCluster(LocalCluster):
    def __init__(self, folder, program):
        super().__init__(folder, relayed=False)
        self.program = Path(program)

    def data_dir(self, node_id):
        return self.folder / "data" / node_id

    def create_nodes(self):
        for node_id in self.node_ids:
            self.data_dir(node_id).mkdir(parents=True, mode=0o700)


class EtcdCluster(RivalCluster):
    def node_command(self, command, node_id):
        peer_url = f"http://{address_text(self.peer_addresses[node_id])}"
        client_url = f"http://{address_text(self.client_addresses[node_id])}"
        members = ",".join(f"{peer}=http://{address_text(address)}" for peer, address in self.peer_addresses.items())

        return [
            self.program, "--name", node_id, "--data-dir", self.data_dir(node_id),
            "--listen-peer-urls", peer_url, "--initial-advertise-peer-urls", peer_url,
            "--listen-client-urls", client_url, "--advertise-client-urls", client_url,
            "--initial-cluster", members,
        ]

    def status(self, node_id):
        connection = http.client.HTTPConnection(*self.client_addresses[node_id], timeout=STATUS_TIMEOUT_SECONDS)

        try:
            connection.request("POST", "/v3/maintenance/status", body="{}")
            answer = json.loads(connection.getresponse().read())

            return {
                "node_id": node_id,
                "role": "leader" if answer["leader"] == answer["header"]["member_id"] else "follower",
                "term": int(answer["raftTerm"]),
                "last_applied": int(answer["raftAppliedIndex"]),
            }
        except (OSError, http.client.HTTPException, ValueError, KeyError):
            return None
        finally:
            connection.close()


class ZooKeeperCluster(RivalCluster):
    def __init__(self, folder, program):
        super().__init__(folder, program)
        self.election_addresses = dict(zip(self.node_ids, free_addresses(len(self.node_ids))))

    def config_file(self, node_id):
        return self.folder / f"{node_id}.cfg"

    def create_nodes(self):
        super().create_nodes()

        for number, node_id in enumerate(self.node_ids, start=1):
            (self.data_dir(node_id) / "myid").write_text(str(number))
            self.config_file(node_id).write_text(self.config(node_id))

    def config(self, node_id):
        _, client_port = self.client_addresses[node_id]
        members = [
            f"server.{number}={address_text(self.peer_addresses[peer])}:{self.election_addresses[peer][1]}"
            for number, peer in enumerate(self.node_ids, start=1)
        ]

        return "\n".join([
            "tickTime=2000", "initLimit=10", "syncLimit=5", "maxClientCnxns=0",
            "admin.enableServer=false", "4lw.commands.whitelist=srvr",
            f"dataDir={self.data_dir(node_id)}", f"clientPort={client_port}", f"clientPortAddress={HOST}",
            *members,
        ])

    def node_command(self, command, node_id):
        class_path = os.pathsep.join([str(self.program / "lib" / "*"), str(self.program / "conf")])

        return ["java", "-Xmx512m", "-cp", class_path, "org.apache.zookeeper.server.quorum.QuorumPeerMain", self.config_file(node_id)]

    def status(self, node_id):
        try:
            with socket.create_connection(self.client_addresses[node_id], timeout=STATUS_TIMEOUT_SECONDS) as connection:
                connection.sendall(b"srvr")
                answer = connection.makefile().read()
        except OSError:
            return None

        mode = re.search(r"^Mode: (leader|follower)$", answer, re.M)

        return None if mode is None else {"node_id": node_id, "role": mode[1], "term": 0, "last_applied": 0}
