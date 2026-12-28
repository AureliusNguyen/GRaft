import hashlib
import queue
import json
import copy
import threading
from concurrent.futures import Future

from graft.pbft.messages import Reply, Request, Data, Fetch, Status
from graft.signing import SignedMessage
from graft.serialization import json_bytes

CHECKPOINT_INTERVAL = 100
MAX_REQUESTS_PER_STEP = 100
FETCH_INTERVAL = 10

def digest_of(state) -> str:
    return hashlib.sha256(json_bytes(state)).hexdigest()


class PbftServer:
    def __init__(self, replica, transport, store, persistence, checkpoint_interval=CHECKPOINT_INTERVAL, fetch_interval=FETCH_INTERVAL):
        if not 1 <= checkpoint_interval <= replica.log_size:
            raise ValueError("The log must have room for one checkpoint interval")

        self.replica = replica
        self.transport = transport
        self.store = store
        self.persistence = persistence
        self.checkpoint_interval = checkpoint_interval
        self.latest_replies = {}
        self.work_arrived = threading.Event()
        transport.on_arrival = self.work_arrived.set
        self.submitted = queue.Queue()
        self.pending = []
        self.fetch_interval = fetch_interval
        self.fetch_ticks_remaining = 0
        self.fetches_sent = 0
        self.checkpoint_states = {}
        self.outgoing = []
        self.restore(persistence.load())
        self.saved_progress = self.progress()
        
    def restore(self, saved):
        self.replica.restore(saved)

        if saved.checkpoint_state is not None:
            self.install_state(saved.checkpoint_state)

    def submit(self, signed) -> Future:
        future = Future()
        self.submitted.put((signed, future))
        self.work_arrived.set()
        return future

    @property
    def status(self) -> dict:
        replica = self.replica

        return {
            "replica_id": replica.replica_id,
            "view": replica.view,
            "primary": replica.primary,
            "low_watermark": replica.low_watermark,
            "commit_index": replica.commit_index,
            "last_applied": self.store.last_applied,
        }

    def step(self, time_passed=True):
        self.handle_submitted()

        for signed in self.transport.receive():
            self.handle(signed)

        if time_passed:
            self.multicast(self.replica.tick())

        self.execute_committed()
        self.fetch_missing_state(time_passed)

        if self.outgoing or self.progress() != self.saved_progress:
            self.save()

        self.send_outgoing()
        self.answer_clients()

    def save(self):
        self.saved_progress = self.progress()
        checkpoint_state = self.checkpoint_states.get(self.replica.low_watermark)
        self.persistence.save(self.replica.state_to_save(checkpoint_state))

    def progress(self) -> tuple:
        return self.replica.low_watermark, self.replica.commit_index

    def multicast(self, messages):
        for signed in messages:
            for receiver in self.replica.replicas:
                if receiver != self.replica.replica_id:
                    self.outgoing.append((receiver, signed))

    def send_outgoing(self):
        messages, self.outgoing = self.outgoing, []

        for receiver, signed in messages:
            self.transport.send_to(receiver, signed)

    def relay(self, signed):
        if self.replica.primary != self.replica.replica_id:
            self.transport.send_to(self.replica.primary, signed)

    def handle_submitted(self):
        for _ in range(MAX_REQUESTS_PER_STEP):
            try:
                signed, future = self.submitted.get_nowait()
            except queue.Empty:
                return

            if not self.replica.valid_request(signed):
                if future.set_running_or_notify_cancel():
                    future.set_result(None)
                continue

            self.pending.append((signed.message, future))

            if not self.is_old(signed.message):
                asked_again = self.replica.is_waiting_for(signed.message)
                self.multicast(self.replica.handle_request(signed))
                self.execute_committed()

                if asked_again:
                    self.relay(signed)

    def handle(self, signed):
        message = signed.message if isinstance(signed, SignedMessage) else None
        
        if isinstance(message, Request):
            self.multicast(self.replica.handle_request(signed))
        elif isinstance(message, Fetch):
            self.handle_fetch(signed)
        elif isinstance(message, Data):
            self.handle_data(signed)
        elif isinstance(message, Status):
            self.outgoing += [(message.sender, missing) for missing in self.replica.answer_status(signed)]
        else:
            self.multicast(self.replica.handle(signed))

        self.execute_committed()

    def is_old(self, request) -> bool:
        return request.client in self.latest_replies and request.timestamp <= self.latest_replies[request.client][0]

    def execute_committed(self):
        replica = self.replica

        while replica.low_watermark <= self.store.last_applied < replica.commit_index:
            sequence_number = self.store.last_applied + 1
            self.execute(sequence_number, replica.requests_at(sequence_number))

            if sequence_number % self.checkpoint_interval == 0:
                state = self.current_state()
                self.checkpoint_states[sequence_number] = state
                self.multicast(replica.take_checkpoint(sequence_number, digest_of(state)))
                
        self.forget_old_states()

    def execute(self, sequence_number, batch):
        requests = self.new_requests(batch)
        results = self.store.apply_all(sequence_number, [request.operation for request in requests])

        for request, result in zip(requests, results):
            self.latest_replies[request.client] = (request.timestamp, result)

    def new_requests(self, batch) -> list:
        latest = {}
        requests = []

        for request in (signed.message for signed in batch):
            if not self.is_old(request) and request.timestamp > latest.get(request.client, request.timestamp - 1):
                latest[request.client] = request.timestamp
                requests.append(request)

        return requests

    def current_state(self) -> dict:
        return {"store": self.store.take_snapshot(), "latest_replies": copy.deepcopy(self.latest_replies)}

    def state_digest(self) -> str:
        return digest_of(self.current_state())
    
    def forget_old_states(self):
        for sequence_number in [number for number in self.checkpoint_states if number < self.replica.low_watermark]:
            del self.checkpoint_states[sequence_number]
            
    def needs_state(self) -> bool:
        return self.store.last_applied < self.replica.low_watermark
    
    def fetch_missing_state(self, time_passed):
        if not self.needs_state():
            self.fetch_ticks_remaining = 0
            return
        
        if time_passed:
            self.fetch_ticks_remaining -= 1
        
        if self.fetch_ticks_remaining > 0:
            return

        replica = self.replica
        signers = [signed.message.sender for signed in replica.stable_checkpoint if signed.message.sender != replica.replica_id]
        receiver = signers[self.fetches_sent % len(signers)]
        self.fetches_sent += 1
        self.fetch_ticks_remaining = self.fetch_interval
        
        self.transport.send_to(receiver, self.replica.signer.sign(Fetch(replica.replica_id, replica.low_watermark)))

    def handle_fetch(self, signed):
        fetch = signed.message
        
        if not self.replica.verifier.verify(signed) or fetch.sender == self.replica.replica_id:
            return
    
        if type(fetch.sequence_number) is not int or fetch.sequence_number not in self.checkpoint_states:
            return

        state = self.checkpoint_states[fetch.sequence_number]
        self.transport.send_to(fetch.sender, self.replica.signer.sign(Data(self.replica.replica_id, fetch.sequence_number, state)))
        
    def handle_data(self, signed):
        data = signed.message
        
        if not self.needs_state() or not self.replica.verifier.verify(signed):
            return

        if data.sequence_number != self.replica.low_watermark:
            return
        
        if digest_of(data.state) != self.replica.stable_checkpoint[0].message.digest:
            return
        
        self.install_state(json.loads(json_bytes(data.state)))
        
    def install_state(self, state):
        self.store.install_snapshot(state["store"])
        self.latest_replies = {client: (timestamp, result) for client, (timestamp, result) in state["latest_replies"].items()}
        self.checkpoint_states[self.replica.low_watermark] = self.current_state()
        self.replica.learn_timestamps({client: timestamp for client, (timestamp, _) in state["latest_replies"].items()})
        
    def reply_to(self, request):
        timestamp, result = self.latest_replies[request.client]

        if timestamp != request.timestamp:
            return None

        return self.replica.signer.sign(Reply(self.replica.replica_id, self.replica.view, timestamp, request.client, result))

    def answer_clients(self):
        still_waiting = []

        for request, future in self.pending:
            if future.cancelled():
                continue

            if not self.is_old(request):
                still_waiting.append((request, future))
            elif future.set_running_or_notify_cancel():
                future.set_result(self.reply_to(request))

        self.pending = still_waiting