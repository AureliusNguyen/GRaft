class Server:
    def __init__(self, node, transport):
        self.node = node
        self.transport = transport
        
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
