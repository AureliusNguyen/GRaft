"""A simulated cluster of PBFT servers with stores and clients: messages are late or lost, replicas crash, and some replicas keep a false state and answer with lies."""

import copy
import random

from graft.pbft.client.client import Client
from graft.pbft.messages import Commit, Data, NewView, PrePrepare, Prepare, Reply, ViewChange
from graft.pbft.replica import LOG_SIZE, Replica
from graft.pbft.server import CHECKPOINT_INTERVAL, PbftServer
from graft.signing import SignedMessage, Signer, generate_private_key, public_key_of
from graft.store.in_memory import MemoryStore
from graft.transport.memory import MemoryNetwork
from tests.pbft_fakes import FakePbftPersistence
from tests.pbft_samples import CLIENT_IDS, CLIENT_KEYS, CLIENT_PUBLIC_KEYS

VIEW_CHANGE_TIMEOUT = 40
RESEND_INTERVAL = 6
CLIENT_RETRY_INTERVAL = 10


class WatchedStore(MemoryStore):
    def __init__(self, executed):
        super().__init__()
        self.executed = executed

    def apply_all(self, index, commands):
        agreed = self.executed.setdefault(index, commands)
        assert agreed == commands, f"sequence number {index} was executed as {agreed} on one replica and as {commands} on another"
        return super().apply_all(index, commands)


class LyingStore(MemoryStore):
    def execute(self, command):
        if isinstance(command, dict) and "value" in command:
            command = {**command, "value": "a lie"}
        return {**super().execute(command), "liar": True}


class PbftServerCluster:
    def __init__(self, replica_ids, seed, liars=(), drop_rate=0.0, max_delay=1, log_size=LOG_SIZE, checkpoint_interval=CHECKPOINT_INTERVAL, intruder=False, data_liars=(), new_persistence=lambda replica_id: FakePbftPersistence()):
        self.rng = random.Random(f"{seed}/cluster")
        self.network = MemoryNetwork(random.Random(f"{seed}/network"), drop_rate, max_delay)
        self.ids = sorted(replica_ids)
        self.liars = set(liars)
        self.data_liars = set(data_liars)
        self.false_data_sent = 0
        self.drop_rate = drop_rate
        self.intruder = intruder
        self.keys = {replica_id: generate_private_key() for replica_id in self.ids}
        self.public_keys = {replica_id: public_key_of(key) for replica_id, key in self.keys.items()}
        self.executed = {}
        self.log_size = log_size
        self.checkpoint_interval = checkpoint_interval
        self.promises = {}
        self.latest_view = {}
        self.network.send = self.watch_promises(self.network.send)
        self.persistences = {replica_id: new_persistence(replica_id) for replica_id in self.ids}
        self.servers = {replica_id: self.new_server(replica_id) for replica_id in self.ids}
        self.crashed = set()
        self.clients = {client_id: Client(client_id, CLIENT_KEYS[client_id], self.public_keys) for client_id in CLIENT_IDS}
        self.asking = {}
        self.waiting = {client_id: [] for client_id in CLIENT_IDS}
        self.futures = []
        self.accepted = []
        self.digests = {}
        self.digest_seen = {replica_id: 0 for replica_id in self.ids}
        self.steps = 0

    def new_server(self, replica_id):
        replica = Replica(
            replica_id,
            self.keys[replica_id],
            self.public_keys,
            CLIENT_PUBLIC_KEYS,
            log_size=self.log_size,
            view_change_timeout=VIEW_CHANGE_TIMEOUT,
            resend_interval=RESEND_INTERVAL,
        )
        store = LyingStore() if replica_id in self.liars else WatchedStore(self.executed)
        transport = self.network.transport_for(replica_id)
        return PbftServer(replica, transport, store, self.persistences[replica_id], checkpoint_interval=self.checkpoint_interval)

    def watch_promises(self, send):
        def watched(sender, receiver, signed):
            if sender in self.ids and isinstance(signed, SignedMessage):
                self.check_promise(sender, signed.message)
            send(sender, receiver, signed)

        return watched

    def check_promise(self, sender, message):
        if isinstance(message, (PrePrepare, Prepare, Commit)):
            assert message.view >= self.latest_view.get(sender, 0), f"{sender} went back to view {message.view}: {message}"
            promise = (sender, type(message), message.view, message.sequence_number)
            assert self.promises.setdefault(promise, message.digest) == message.digest, f"{sender} contradicted itself: {message}"
        elif isinstance(message, NewView):
            promise = (sender, NewView, message.view)
            assert self.promises.setdefault(promise, message) == message, f"{sender} announced view {message.view} twice"
        elif isinstance(message, ViewChange):
            assert message.view >= self.latest_view.get(sender, 0), f"{sender} went back to view {message.view}"
            self.latest_view[sender] = message.view

    @property
    def honest(self):
        return {replica_id: server for replica_id, server in self.servers.items() if replica_id not in self.liars}

    def running(self):
        return [replica_id for replica_id in self.ids if replica_id not in self.crashed]

    def crash(self, replica_id):
        self.crashed.add(replica_id)

    def restart(self, replica_id):
        self.crashed.discard(replica_id)
        self.servers[replica_id] = self.new_server(replica_id)
        self.digest_seen[replica_id] = 0

    def cut_off(self, replica_id):
        self.network.partition((replica_id,), tuple(other for other in self.ids if other != replica_id))

    def heal(self):
        self.network.heal()

    def connected(self):
        return [replica_id for replica_id in self.running() if not any(replica_id in pair for pair in self.network.blocked_pairs)]

    def falsify_data(self):
        in_flight = []
        for arrival, sender, receiver, signed in self.network.in_flight:
            if sender in self.data_liars and isinstance(signed, SignedMessage) and isinstance(signed.message, Data):
                state = copy.deepcopy(signed.message.state)
                if "falsified" not in state["store"]["data"]:
                    state["store"]["data"]["falsified"] = True
                    signed = Signer(sender, self.keys[sender]).sign(Data(sender, signed.message.sequence_number, state))
                    self.false_data_sent += 1
            in_flight.append((arrival, sender, receiver, signed))
        self.network.in_flight = in_flight

    def ask(self, client_id, operations):
        self.waiting[client_id] += list(operations)

    def ask_everyone(self, operations):
        for number, operation in enumerate(operations):
            self.ask(CLIENT_IDS[number % len(CLIENT_IDS)], [operation])

    def submit(self, signed, replica_ids=None):
        for replica_id in self.running() if replica_ids is None else replica_ids:
            if self.rng.random() >= self.drop_rate:
                self.futures.append(self.servers[replica_id].submit(signed))

    def run_clients(self, only_to=None):
        for client_id, client in self.clients.items():
            if client_id not in self.asking and self.waiting[client_id]:
                operation = self.waiting[client_id].pop(0)
                self.asking[client_id] = (operation, client.request(operation), self.steps)
                self.submit(self.asking[client_id][1], only_to)
            elif client_id in self.asking and (self.steps - self.asking[client_id][2]) % CLIENT_RETRY_INTERVAL == 0:
                self.submit(self.asking[client_id][1], only_to)

    def deliver_replies(self):
        unanswered = []
        for future in self.futures:
            if not future.done():
                unanswered.append(future)
            elif future.result() is not None and self.rng.random() >= self.drop_rate:
                self.clients[future.result().message.client].handle_reply(future.result())
        self.futures = unanswered

    def forge_replies(self):
        for liar in sorted(self.liars):
            for client_id, (operation, signed, since) in self.asking.items():
                victim = self.rng.choice(self.ids)
                lie = Reply(sender=victim, view=0, timestamp=signed.message.timestamp, client=client_id, result={"ok": True, "value": "forged"})
                self.clients[client_id].handle_reply(Signer(victim, self.keys[liar]).sign(lie))

    def intrude(self):
        if self.accepted and self.rng.random() < 0.3:
            operation, signed, result = self.rng.choice(self.accepted)
            self.submit(signed)
            self.network.send("intruder", self.rng.choice(self.ids), signed)

    def collect_results(self):
        for client_id in sorted(self.asking):
            result = self.clients[client_id].accepted_result()
            if result is None:
                continue
            operation, signed, since = self.asking.pop(client_id)
            self.check_result(signed, result)
            self.accepted.append((operation, signed, result))

    def check_result(self, signed, result):
        request = signed.message
        vouched = [
            server.latest_replies[request.client][1]
            for server in self.honest.values()
            if server.latest_replies.get(request.client, (None, None))[0] == request.timestamp
        ]
        assert vouched, f"a client accepted {result} for {request} that no honest replica executed"
        assert all(result == each for each in vouched), f"a client accepted {result} for {request}, honest replicas answered {vouched}"

    def step(self, only_to=None):
        self.steps += 1
        self.network.advance()
        self.run_clients(only_to)
        if self.intruder:
            self.intrude()
        for replica_id in self.running():
            self.servers[replica_id].step()
        self.falsify_data()
        self.deliver_replies()
        self.forge_replies()
        self.collect_results()
        self.check_safety()

    def check_safety(self):
        for replica_id, server in self.honest.items():
            applied = server.store.last_applied
            if applied != self.digest_seen[replica_id]:
                self.digest_seen[replica_id] = applied
                digest = self.digests.setdefault(applied, server.state_digest())
                assert server.state_digest() == digest, f"{replica_id} has another state after {applied} than an honest replica before it"
        operations = [repr(command) for commands in self.executed.values() for command in commands]
        assert len(operations) == len(set(operations)), f"an operation was executed twice: {self.executed}"

    def run_until(self, done, limit=3000, only_to=None):
        while not done() and self.steps < limit:
            self.step(only_to)
        return done()

    def all_answered(self):
        return not self.asking and not any(self.waiting.values())

    def last_applied(self):
        return {replica_id: server.store.last_applied for replica_id, server in self.honest.items() if replica_id not in self.crashed}

    def views(self):
        return {replica_id: server.replica.view for replica_id, server in self.honest.items() if replica_id not in self.crashed}

    def data(self):
        return {replica_id: server.store.snapshot() for replica_id, server in self.honest.items() if replica_id not in self.crashed}

    def low_watermarks(self):
        return {replica_id: server.replica.low_watermark for replica_id, server in self.honest.items() if replica_id not in self.crashed}
