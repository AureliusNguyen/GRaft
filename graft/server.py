import queue
from concurrent.futures import Future

MAX_PROPOSALS_PER_STEP = 100

class Server:
    def __init__(self, node, transport, store):
        self.node = node
        self.transport = transport
        self.store = store
        self.submitted = queue.Queue()
        self.pending = {}
        
    def send_all(self, messages):
        for message in messages:
            self.transport.send(message)
        
    def step(self):
        self.propose_submitted()
        messages = self.transport.receive()
        
        for message in messages:
            resplies = self.node.handle(message)
            self.send_all(resplies)
        
        tick_resplies = self.node.tick()
        self.send_all(tick_resplies)
        self.fail_lost()
        self.apply_commit()
        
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
    