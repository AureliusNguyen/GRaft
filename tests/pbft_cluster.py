"""A simulated PBFT cluster: messages arrive in any order and more than once, and some replicas lie."""

import random

from graft.pbft.messages import Commit, PrePrepare, Prepare, Request
from graft.pbft.replica import Replica
from graft.signing import Signer, digest, generate_private_key, public_key_of

DUPLICATE_RATE = 0.1
MAX_STEPS = 200_000


def request(number):
    return Request(operation={"op": "set", "key": f"k{number % 5}", "value": number}, timestamp=number, client=f"c{number % 3}")


class PbftCluster:
    def __init__(self, replica_ids, seed, liars=()):
        self.rng = random.Random(seed)
        self.ids = sorted(replica_ids)
        self.liars = set(liars)
        self.keys = {replica_id: generate_private_key() for replica_id in self.ids}
        public_keys = {replica_id: public_key_of(key) for replica_id, key in self.keys.items()}
        self.honest = {
            replica_id: Replica(replica_id, self.keys[replica_id], public_keys) for replica_id in self.ids if replica_id not in self.liars
        }
        self.in_flight = []
        self.lies_told = set()
        self.requests_seen = {}
        self.steps = 0

    @property
    def primary(self):
        return self.ids[0]

    def sign(self, message):
        return Signer(message.sender, self.keys[message.sender]).sign(message)

    def send(self, receiver, signed):
        if receiver in self.honest:
            self.in_flight.append((receiver, signed))

    def multicast(self, sender, messages):
        for signed in messages:
            for receiver in self.ids:
                if receiver != sender:
                    self.send(receiver, signed)

    def propose(self, proposed):
        self.multicast(self.primary, self.honest[self.primary].propose(proposed))

    def equivocate(self, sequence_number, request_for):
        liar = self.primary
        for receiver, proposed in request_for.items():
            proposed_digest = digest(proposed)
            self.requests_seen.setdefault(sequence_number, {})[proposed_digest] = proposed
            self.send(receiver, self.sign(PrePrepare(liar, 0, sequence_number, proposed_digest, proposed)))
            self.send(receiver, self.sign(Prepare(liar, 0, sequence_number, proposed_digest)))
            self.send(receiver, self.sign(Commit(liar, 0, sequence_number, proposed_digest)))

    def lie(self, liar, sequence_number):
        if (liar, sequence_number) in self.lies_told:
            return
        self.lies_told.add((liar, sequence_number))
        seen = self.requests_seen.get(sequence_number, {})
        choices = sorted(seen) + [digest(request(-sequence_number))]
        for receiver in self.honest:
            for kind in (Prepare, Commit):
                if self.rng.random() < 0.8:
                    self.send(receiver, self.sign(kind(liar, 0, sequence_number, self.rng.choice(choices))))
                victim = self.rng.choice(sorted(self.honest))
                forged = kind(victim, 0, sequence_number, self.rng.choice(choices))
                self.send(receiver, Signer(victim, self.keys[liar]).sign(forged))
            if liar == self.primary and seen:
                again = seen[self.rng.choice(sorted(seen))]
                self.send(receiver, self.sign(PrePrepare(liar, 0, sequence_number, digest(again), again)))

    def deliver_one(self):
        position = self.rng.randrange(len(self.in_flight))
        receiver, signed = self.in_flight[position]
        if self.rng.random() >= DUPLICATE_RATE:
            self.in_flight.pop(position)
        sequence_number = signed.message.sequence_number
        if isinstance(signed.message, PrePrepare):
            self.requests_seen.setdefault(sequence_number, {})[signed.message.digest] = signed.message.request
        self.multicast(receiver, self.honest[receiver].handle(signed))
        for liar in sorted(self.liars):
            self.lie(liar, sequence_number)
        return sequence_number

    def run(self):
        while self.in_flight:
            self.steps += 1
            assert self.steps < MAX_STEPS, "the cluster never went quiet"
            self.check_safety(self.deliver_one())
        for sequence_number in self.requests_seen:
            self.check_safety(sequence_number)

    def check_safety(self, sequence_number):
        prepared = {}
        committed = {}
        for replica_id, replica in self.honest.items():
            if replica.prepared(sequence_number):
                prepared[replica_id] = replica.request_at(sequence_number)
            if replica.commit_index >= sequence_number:
                assert replica.committed_local(sequence_number), f"{replica_id} skipped {sequence_number}"
                committed[replica_id] = replica.request_at(sequence_number)
        for name, requests in (("prepared", prepared), ("committed", committed)):
            different = [each for each in requests.values() if each != next(iter(requests.values()))]
            assert not different, f"two requests {name} at {sequence_number}: {requests}"

    def commit_indexes(self):
        return {replica_id: replica.commit_index for replica_id, replica in self.honest.items()}

    def committed_requests(self, replica_id):
        replica = self.honest[replica_id]
        return [replica.request_at(sequence_number) for sequence_number in range(1, replica.commit_index + 1)]
