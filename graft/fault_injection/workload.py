import random
import threading
import time

from graft.fault_injection.client import RecordingClient
from graft.linearizability.history import History

OPERATIONS = ("get", "set", "delete")
WEIGHTS = (5, 4, 1)


class Workload:
    def __init__(self, addresses, client_count=4, keys=("x", "y", "z"), seed=0):
        self.history = History()
        self.keys = list(keys)
        self.seed = seed
        self.addresses = list(addresses)
        self.clients = [self.make_client(number) for number in range(client_count)]
        self.threads = []
        self.stopping = threading.Event()
        self.answered_at = []

    def make_client(self, number):
        return RecordingClient(f"client{number}", self.starting_at(number), self.history)

    def starting_at(self, number):
        home = number % len(self.addresses)

        return self.addresses[home:] + self.addresses[:home]

    def start(self):
        self.answered_at.append(time.monotonic())
        self.threads = [threading.Thread(target=self.run_client, args=(client,), daemon=True) for client in self.clients]

        for thread in self.threads:
            thread.start()

    def stop(self):
        self.stopping.set()

        for thread in self.threads:
            thread.join()

        self.answered_at.append(time.monotonic())

    def run_client(self, client):
        rng = random.Random(f"{self.seed} {client.client_id}")
        number = 0

        while not self.stopping.is_set():
            number += 1

            if client.invoke(self.next_command(rng, f"{client.client_id}-{number}")) is not None:
                self.answered_at.append(time.monotonic())

    def next_command(self, rng, value):
        [operation] = rng.choices(OPERATIONS, WEIGHTS)
        command = {"op": operation, "key": rng.choice(self.keys)}

        if operation == "set":
            command["value"] = value

        return command

    def longest_silence(self) -> float:
        moments = sorted(self.answered_at)

        return max(later - earlier for earlier, later in zip(moments, moments[1:]))