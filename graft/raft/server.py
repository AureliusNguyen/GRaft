import queue
import threading
from concurrent.futures import Future
from graft.raft.node import Role, is_configuration

MAX_PROPOSALS_PER_STEP = 100

def request_id_of(command):
    request_id = command.get("request_id") if isinstance(command, dict) else None

    return request_id if isinstance(request_id, str) else None

class RaftServer:
    def __init__(self, node, transport, store, persistence, snapshot_threshold=None):
        self.node = node
        self.transport = transport
        self.store = store
        self.work_arrived = threading.Event()
        transport.on_arrival = self.work_arrived.set
        self.submitted = queue.Queue()
        self.pending = {}
        self.in_progress = {}
        self.persistence = persistence
        saved = persistence.load()
        self.saved_term_and_vote = (saved.current_term, saved.voted_for)
        self.failure = None
        self.reads_submitted = queue.Queue()
        self.reading = []
        self.status = self.describe()
        self.saved_snapshot_index = saved.snapshot_index
        self.snapshot_threshold = snapshot_threshold
        self.members_submitted = queue.Queue()
                
    def send_all(self, messages):
        for message in messages:
            self.transport.send(message)
        
    def run_step(self, time_passed):
        self.propose_submitted()
        self.propose_member_changes()
        self.start_reads()
        messages = self.transport.receive()
        
        for message in messages:
            replies = self.node.handle(message)
            self.save()
            self.send_all(replies)
        
        messages = self.node.tick() if time_passed else []
        messages += self.node.replicate()
        self.save()
        self.send_all(messages)
        self.fail_lost()
        self.apply_commit()
        self.take_snapshot()
        self.answer_reads()
        self.status = self.describe()
        
    def step(self, time_passed=True):
        if self.failure is not None:
            self.transport.receive()
            self.refuse_everything()
            return

        try:
            self.run_step(time_passed)
        except Exception as error:
            self.fail(error)
    
    def fail(self, error):
        self.failure = f"{type(error).__name__}: {error}"
        self.status = {**self.status, "health": "repair_required", "failure": self.failure}
        self.refuse_everything()
    
    def refuse_everything(self):
        refusal = {"ok": False, "error": "repair_required", "leader": None}

        for term, future in self.pending.values():
            if not future.done():
                future.set_result(refusal)

        self.pending.clear()

        for heartbeat_round, read_index, term, command, future in self.reading:
            if not future.done():
                future.set_result(refusal)

        self.reading = []
        self.refuse_queue(self.submitted, refusal)
        self.refuse_queue(self.reads_submitted, refusal)
        self.refuse_queue(self.members_submitted, refusal)
    
    def apply_commit(self):
        if self.store.last_applied < self.node.log.snapshot_index:
            self.store.install_snapshot(self.node.snapshot)
        
        while self.store.last_applied < self.node.commit_index:
            index = self.store.last_applied + 1
            command = self.node.log.entry_at(index).command
            
            if is_configuration(command):
                self.store.apply(index, None)
                result = {"ok": True, "members": list(command["members"])}
            else:
                result = self.store.apply(index, command)
            
            if index in self.pending:
                term, future = self.pending.pop(index)
                future.set_result(result)

    def submit(self, command) -> Future:
        future = Future()
        self.submitted.put((command, future))
        self.work_arrived.set()
        return future
    
    def read(self, command) -> Future:
        future = Future()
        self.reads_submitted.put((command, future))
        self.work_arrived.set()
        return future
    
    def refuse_queue(self, waiting, refusal):
        while True:
            try:
                command, future = waiting.get_nowait()
            except queue.Empty:
                return

            if future.set_running_or_notify_cancel():
                future.set_result(refusal)
    
    def start_reads(self):
        if self.reads_submitted.empty():
            return

        if self.node.role != Role.LEADER:
            self.refuse_queue(self.reads_submitted, self.refusal("not_leader"))
            return

        heartbeat_round = self.node.start_read()

        if heartbeat_round is None:
            return

        read_index = self.node.commit_index

        for _ in range(MAX_PROPOSALS_PER_STEP):
            try:
                command, future = self.reads_submitted.get_nowait()
            except queue.Empty:
                return

            if future.set_running_or_notify_cancel():
                self.reading.append((heartbeat_round, read_index, self.node.current_term, command, future)) 
    
    def answer_reads(self):
        still_waiting = []

        for read in self.reading:
            heartbeat_round, read_index, term, command, future = read

            if self.node.role != Role.LEADER or self.node.current_term != term:
                future.set_result(self.refusal("not_leader"))
            elif self.node.confirmed_round() >= heartbeat_round and self.store.last_applied >= read_index:
                future.set_result(self.store.query(command))
            else:
                still_waiting.append(read)

        self.reading = still_waiting
    
    def refusal(self, error):
        return {"ok": False, "error": error, "leader": self.node.leader_id}
    
    def propose_submitted(self):
        for _ in range(MAX_PROPOSALS_PER_STEP):
            try:
                command, future = self.submitted.get_nowait()
            except queue.Empty:
                return
            
            if not future.set_running_or_notify_cancel():
                continue
            
            if self.node.role != Role.LEADER:
                future.set_result(self.refusal("not_leader"))
            elif not self.answer_retry(request_id_of(command), future):
                self.pending[self.node.propose(command)] = (self.node.current_term, future)
                self.remember_request(request_id_of(command), future)
    
    def answer_retry(self, request_id, future) -> bool:
        if request_id is None:
            return False

        if request_id in self.in_progress:
            self.in_progress[request_id].add_done_callback(lambda first: future.set_result(first.result()))
            return True

        result = self.store.result_of(request_id)

        if result is not None:
            future.set_result(result)

        return result is not None

    def remember_request(self, request_id, future):
        if request_id is not None:
            self.in_progress[request_id] = future
            future.add_done_callback(lambda first: self.in_progress.pop(request_id))
    
    def fail_lost(self):    
        for index, (term, future) in list(self.pending.items()):
            if index <= self.node.log.snapshot_index:
                del self.pending[index]
                future.set_result(self.refusal("unknown_outcome"))
                continue
            
            lost = index > self.node.log.last_index or self.node.log.term_at(index) != term

            if lost:
                del self.pending[index]
                future.set_result(self.refusal("not_committed"))
    
    def describe(self):
        node = self.node
        return {
            "node_id": node.node_id,
            "role": node.role.value,
            "term": node.current_term,
            "leader": node.leader_id,
            "last_index": node.log.last_index,
            "commit_index": node.commit_index,
            "last_applied": self.store.last_applied,
            "health": "ok",
            "failure": None,
            "members": list(node.members),
        }
        
    def save(self):
        node = self.node
        term_and_vote = (node.current_term, node.voted_for)
        unsaved_from = node.log.unsaved_from
        snapshot_changed = node.log.snapshot_index != self.saved_snapshot_index
        state_changed = term_and_vote != self.saved_term_and_vote or unsaved_from is not None

        if not snapshot_changed and not state_changed:
            return

        entries = () if unsaved_from is None else tuple(node.log.entries_from(unsaved_from))

        with self.persistence.transaction():
            if snapshot_changed:
                self.persistence.save_snapshot(node.log.snapshot_index, node.log.snapshot_term, node.snapshot)

            if state_changed:
                self.persistence.save(node.current_term, node.voted_for, unsaved_from, entries)

        node.log.mark_saved()
        self.saved_snapshot_index = node.log.snapshot_index
        self.saved_term_and_vote = term_and_vote
        
    def take_snapshot(self):
        if self.snapshot_threshold is None or self.node.is_sending_snapshot():
            return

        index = self.store.last_applied

        if index - self.node.log.snapshot_index < self.snapshot_threshold:
            return

        self.node.compact(index, self.store.take_snapshot())
        self.save()
        
    def add_member(self, node_id) -> Future:
        return self.submit_member("add", node_id)

    def remove_member(self, node_id) -> Future:
        return self.submit_member("remove", node_id)

    def submit_member(self, change, node_id):
        future = Future()
        self.members_submitted.put(((change, node_id), future))
        self.work_arrived.set()
        return future

    def propose_member_changes(self):
        for _ in range(MAX_PROPOSALS_PER_STEP):
            try:
                (change, node_id), future = self.members_submitted.get_nowait()
            except queue.Empty:
                return

            if future.set_running_or_notify_cancel():
                self.propose_member_change(change, node_id, future)

    def refused(self, reason):
        return {**self.refusal("configuration_refused"), "reason": reason}

    def propose_member_change(self, change, node_id, future):
        node = self.node

        if node.role != Role.LEADER:
            return future.set_result(self.refusal("not_leader"))

        if (node_id in node.members) == (change == "add"):
            if node.configuration_index > node.commit_index:
                return future.set_result(self.refused("Another configuration change is not committed yet"))

            return future.set_result({"ok": True, "members": list(node.members)})

        if change == "add":
            members = [*node.members, node_id]
        else:
            members = [member for member in node.members if member != node_id]

        try:
            index = node.propose_configuration(members)
        except ValueError as error:
            return future.set_result(self.refused(str(error)))

        self.pending[index] = (node.current_term, future)