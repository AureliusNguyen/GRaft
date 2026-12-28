from collections import Counter

from graft.fault_injection.cluster import CLIENT_SECONDS, LocalCluster
from graft.pbft.client.client import Client
from graft.pbft.client.http_client import HttpClient
from graft.pbft.client.timestamp_file import TimestampFile
from graft.signing import generate_private_key, load_private_key, public_key_of


class LocalPbftCluster(LocalCluster):
    def __init__(self, folder, node_ids=("a", "b", "c", "d"), transport="http", relayed=True, client_count=64, traitors=None):
        super().__init__(folder, node_ids, transport, relayed, traitors)
        self.client_keys = {f"client{number}": generate_private_key() for number in range(client_count)}
        self.public_keys = {}

    def describe(self, node_id) -> dict:
        description = super().describe(node_id)

        for peer, public_key in self.public_keys.items():
            description["nodes"][peer]["public_key"] = public_key.hex()

        clients = {client_id: public_key_of(private_key).hex() for client_id, private_key in self.client_keys.items()}

        return {**description, "protocol": "pbft", "clients": clients}

    def create_nodes(self):
        super().create_nodes()
        self.public_keys = {
            node_id: public_key_of(load_private_key(self.folder / "data" / node_id / "private_key"))
            for node_id in self.node_ids
        }

        for node_id in self.node_ids:
            self.write_cluster_file(node_id)

    def leader(self):
        statuses = [self.status(node_id) for node_id in self.node_ids]
        views = Counter((status["view"], status["primary"]) for status in statuses if status is not None)
        f = (len(self.node_ids) - 1) // 3

        for (_, primary), count in views.items():
            if count >= len(self.node_ids) - f:
                return primary

        return None

    def clients(self, count) -> list:
        return [self.client(f"client{number}") for number in range(count)]

    def client(self, client_id):
        return HttpClient(
            Client(client_id, self.client_keys[client_id], self.public_keys),
            self.client_addresses,
            TimestampFile(self.folder / f"{client_id}.timestamp"),
            timeout_seconds=CLIENT_SECONDS,
        )
