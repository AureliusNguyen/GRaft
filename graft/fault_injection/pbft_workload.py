from graft.fault_injection.workload import Workload


class RecordingPbftClient:
    def __init__(self, client_id, client, history):
        self.client_id = client_id
        self.client = client
        self.history = history

    def invoke(self, command):
        operation_id = self.history.invoke(self.client_id, command)

        try:
            result = self.client.invoke(command)
        except TimeoutError:
            return None

        self.history.complete(operation_id, result)

        return result


class PbftWorkload(Workload):
    def __init__(self, cluster, client_count=4):
        self.cluster = cluster
        super().__init__(cluster.client_addresses.values(), client_count)

    def make_client(self, number):
        client_id = f"client{number}"

        return RecordingPbftClient(client_id, self.cluster.client(client_id), self.history)
