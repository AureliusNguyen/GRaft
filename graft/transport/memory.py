from graft.transport.base import Transport


class MemoryNetwork:
    def __init__(self, rng, drop_rate=0.0, max_delay=1):
        self.rng = rng
        self.drop_rate = drop_rate
        self.max_delay = max_delay
        self.now = 0
        self.in_flight = []
        self.blocked_pairs = set()

    def transport_for(self, node_id):
        return MemoryTransport(self, node_id)

    def send(self, sender, receiver, message):
        if self.is_blocked(sender, receiver) or self.rng.random() < self.drop_rate:
            return
        
        arrival = self.now + self.rng.randint(1, self.max_delay)
        self.in_flight.append((arrival, sender, receiver, message))

    def advance(self):
        self.now += 1

    def arrivals_for(self, node_id):
        arriving, waiting = [], []
        for arrival, sender, receiver, message in self.in_flight:
            if arrival > self.now or receiver != node_id:
                waiting.append((arrival, sender, receiver, message))
            elif not self.is_blocked(sender, receiver):
                arriving.append(message)
        self.in_flight = waiting

        return arriving

    def partition(self, *groups):
        for group in groups:
            for other in groups:
                if group is not other:
                    self.blocked_pairs.update((a, b) for a in group for b in other)

    def heal(self):
        self.blocked_pairs.clear()

    def is_blocked(self, sender, receiver):
        return (sender, receiver) in self.blocked_pairs


class MemoryTransport(Transport):
    def __init__(self, network, node_id):
        self.network = network
        self.node_id = node_id

    def send_to(self, receiver, message):
        self.network.send(self.node_id, receiver, message)

    def receive(self):
        return self.network.arrivals_for(self.node_id)
