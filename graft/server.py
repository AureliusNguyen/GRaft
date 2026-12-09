import queue
from concurrent.futures import Future

MAX_PROPOSALS_PER_STEP = 100

class Server:
    def __init__(self, node, transport, store, persistence):
        self.node = node
        self.transport = transport
        self.store = store
        self.submitted = queue.Queue()
        self.pending = {}
        self.persistence = persistence
        saved = persistence.load()
        self.saved_term_and_vote = (saved.current_term, saved.voted_for)
        self.status = self.describe()
                
    def send_all(self, messages):
        for message in messages:
            self.transport.send(message)
        
    def step(self):
        self.propose_submitted()
        messages = self.transport.receive()
        
        for message in messages:
            resplies = self.node.handle(message)
            self.save()
            self.send_all(resplies)
        
        tick_resplies = self.node.tick()
        self.save()
        self.send_all(tick_resplies)
        self.fail_lost()
        self.apply_commit()
        self.status = self.describe()
        
    def apply_commit(self):
        while self.store.last_applied < self.node.commit_index:
            index = self.store.last_applied + 1
            command = self.node.log.entry_at(index).command
            result = self.store.apply(index, command)
            
            if index in self.pending:
                term, future = self.pending.pop(index)
                future.set_result(result)

    def submit(self, command) -> Future:
        future = Future()
        self.submitted.put((command, future))
        return future
    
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
            
            index = self.node.propose(command)
            
            if index is None:
                future.set_result(self.refusal("not_leader"))
            else:
                self.pending[index] = (self.node.current_term, future)
                
    def fail_lost(self):    
        for index, (term, future) in list(self.pending.items()):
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
        }
        
    def save(self):
        node = self.node
        term_and_vote = (node.current_term, node.voted_for)
        unsaved_from = node.log.unsaved_from
        
        if term_and_vote == self.saved_term_and_vote and unsaved_from is None:
            return

        if unsaved_from is None:
            entries = ()
        else:
            entries = tuple(node.log.entries_from(unsaved_from))
            
        self.persistence.save(node.current_term, node.voted_for, unsaved_from, entries)
        node.log.mark_saved()
        self.saved_term_and_vote = term_and_vote