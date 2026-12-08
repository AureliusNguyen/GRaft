class Server:
    def __init__(self, node, transport, store):
        self.node = node
        self.transport = transport
        self.store = store
        
    def send_all(self, messages):
        for message in messages:
            self.transport.send(message)
        
    def step(self):
        messages = self.transport.receive()
        
        for message in messages:
            resplies = self.node.handle(message)
            self.send_all(resplies)
        
        tick_resplies = self.node.tick()
        self.send_all(tick_resplies)
        self.apply_commit()
        
    def apply_commit(self):
        while self.store.last_applied < self.node.commit_index:
            index = self.store.last_applied + 1
            command = self.node.log.entry_at(index).command
            self.store.apply(index, command)
