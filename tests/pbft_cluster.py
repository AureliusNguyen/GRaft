"""A simulated PBFT cluster: messages arrive late, in any order and more than once, some are lost, and some replicas lie."""

import hashlib
import random
from dataclasses import replace

from graft.pbft.messages import Checkpoint, Commit, NewView, PreparedCertificate, PrePrepare, Prepare, Request, Status, ViewChange
from graft.pbft.replica import LOG_SIZE, Replica
from graft.signing import SignedMessage, Signer, Verifier, digest, generate_private_key, public_key_of
from tests.pbft_samples import CLIENT_PUBLIC_KEYS, NOTHING, batch, signed_request

DUPLICATE_RATE = 0.1
DELIVERY_RATE = 0.5
CLIENT_RETRY_INTERVAL = 8
MAX_STEPS = 200_000


def request(number):
    return signed_request({"op": "set", "key": f"k{number % 5}", "value": number}, number, f"c{number % 3}")


def forged_request(number):
    real = request(number)
    return SignedMessage(real.message, request(number + 1).signature)


def state_digest(requests):
    return hashlib.sha256(repr(requests).encode()).hexdigest()


class PbftCluster:
    def __init__(self, replica_ids, seed, liars=(), liars_lie=True, log_size=LOG_SIZE, checkpoint_interval=None, drop_rate=0.0, timers=None, intruder=False):
        self.rng = random.Random(seed)
        self.ids = sorted(replica_ids)
        self.liars = set(liars)
        self.liars_lie = liars_lie
        self.keys = {replica_id: generate_private_key() for replica_id in self.ids}
        public_keys = {replica_id: public_key_of(key) for replica_id, key in self.keys.items()}
        self.honest = {
            replica_id: Replica(replica_id, self.keys[replica_id], public_keys, CLIENT_PUBLIC_KEYS, log_size=log_size, **(timers or {}))
            for replica_id in self.ids
            if replica_id not in self.liars
        }
        self.checkpoint_interval = checkpoint_interval
        self.logs = {replica_id: [] for replica_id in self.honest}
        self.checkpoints_taken = {replica_id: 0 for replica_id in self.honest}
        self.isolated = set()
        self.in_flight = []
        self.lies_told = set()
        self.requests_seen = {}
        self.view_changes_seen = {}
        self.decided = {}
        self.steps = 0
        self.drop_rate = drop_rate
        self.keeps_time = timers is not None
        self.outstanding = []
        self.ticks = 0
        self.intruder = intruder
        self.clients = Verifier(CLIENT_PUBLIC_KEYS)

    def primary_of(self, view):
        return self.ids[view % len(self.ids)]

    @property
    def primary(self):
        leading = [replica for replica in self.honest.values() if replica.primary == replica.replica_id and not replica.in_view_change]
        return max(leading, key=lambda replica: replica.view).replica_id if leading else self.primary_of(0)

    def sign(self, message):
        return Signer(message.sender, self.keys[message.sender]).sign(message)

    def forge(self, message, liar):
        return Signer(message.sender, self.keys[liar]).sign(message)

    def send(self, receiver, signed):
        if receiver in self.honest:
            self.in_flight.append((receiver, signed))

    def multicast(self, sender, messages):
        if self.keeps_time and sender in self.isolated:
            return
        for signed in messages:
            for receiver in self.ids:
                if receiver != sender:
                    self.send(receiver, signed)

    def propose(self, proposed):
        primary = self.primary
        sent = self.honest[primary].propose(batch(proposed))
        self.multicast(primary, sent)
        self.observe()
        return bool(sent)

    def propose_all(self, requests):
        waiting = list(requests)
        while waiting:
            while waiting and self.propose(batch(waiting[0])):
                waiting.pop(0)
            before = self.steps
            self.run()
            assert not waiting or self.steps > before, "the primary cannot propose and nothing is in flight"

    def isolate(self, replica_id):
        self.isolated.add(replica_id)

    def reconnect(self, replica_id):
        self.isolated.discard(replica_id)

    def crash(self, replica_id):
        del self.honest[replica_id]
        self.in_flight = [(receiver, signed) for receiver, signed in self.in_flight if receiver != replica_id]

    def start_view_change(self, replica_ids=None):
        for replica_id in sorted(self.honest) if replica_ids is None else replica_ids:
            self.multicast(replica_id, self.honest[replica_id].start_view_change())
        self.observe()

    def equivocate(self, sequence_number, request_for, view=0):
        liar = self.primary_of(view)
        for receiver, proposed in request_for.items():
            proposed_digest = digest(batch(proposed))
            self.requests_seen.setdefault(sequence_number, {})[proposed_digest] = proposed
            self.send(receiver, self.sign(PrePrepare(liar, view, sequence_number, proposed_digest, batch(proposed))))
            self.send(receiver, self.sign(Prepare(liar, view, sequence_number, proposed_digest)))
            self.send(receiver, self.sign(Commit(liar, view, sequence_number, proposed_digest)))

    def lie_about_a_request(self, liar, view, sequence_number):
        seen = self.requests_seen.get(sequence_number, {})
        choices = sorted(seen) + [digest(batch(request(-sequence_number)))]
        for receiver in self.honest:
            for kind in (Prepare, Commit):
                if self.rng.random() < 0.8:
                    self.send(receiver, self.sign(kind(liar, view, sequence_number, self.rng.choice(choices))))
                victim = self.rng.choice(sorted(self.honest))
                self.send(receiver, self.forge(kind(victim, view, sequence_number, self.rng.choice(choices)), liar))
            if liar == self.primary_of(view) and seen:
                again = seen[self.rng.choice(sorted(seen))]
                self.send(receiver, self.sign(PrePrepare(liar, view, sequence_number, digest(batch(again)), batch(again))))
                self.propose_a_forged_request(liar, receiver, view, sequence_number)

    def propose_a_forged_request(self, liar, receiver, view, sequence_number):
        forged = forged_request(self.rng.randrange(1_000, 2_000))
        self.send(receiver, self.sign(PrePrepare(liar, view, sequence_number, digest(batch(forged)), batch(forged))))
        for kind in (Prepare, Commit):
            self.send(receiver, self.sign(kind(liar, view, sequence_number, digest(batch(forged)))))

    def lie_about_a_view_change(self, liar, view):
        made_up = request(-view)
        old_primary = self.primary_of(view - 1)
        fake_pre_prepare = self.forge(PrePrepare(old_primary, view - 1, 1, digest(batch(made_up)), batch(made_up)), liar)
        if old_primary in self.liars:
            fake_pre_prepare = self.sign(fake_pre_prepare.message)
        fake_prepares = tuple(
            self.forge(Prepare(victim, view - 1, 1, digest(batch(made_up))), liar) for victim in self.ids if victim != old_primary
        )
        own_prepare = self.sign(Prepare(liar, view - 1, 1, digest(batch(made_up))))
        fakes = [
            PreparedCertificate(fake_pre_prepare, fake_prepares),
            PreparedCertificate(fake_pre_prepare, (own_prepare,)),
            PreparedCertificate(fake_pre_prepare, (own_prepare, own_prepare, own_prepare)),
        ]
        victim = self.rng.choice(sorted(self.honest))
        for receiver in self.honest:
            choice = self.rng.randrange(5)
            if choice < 3:
                self.send(receiver, self.sign(ViewChange(liar, view, (fakes[choice],))))
            elif choice == 3:
                self.send(receiver, self.sign(ViewChange(liar, view, ())))
            self.send(receiver, self.forge(ViewChange(victim, view, ()), liar))
        if liar == self.primary_of(view):
            self.announce_false_views(liar, view, made_up)

    def announce_false_views(self, liar, view, made_up):
        seen = tuple(signed for _, signed in sorted(self.view_changes_seen.get(view, {}).items()))
        own = self.sign(ViewChange(liar, view, ()))
        wrong = self.sign(PrePrepare(liar, view, 1, digest(batch(made_up)), batch(made_up)))
        null = self.sign(PrePrepare(liar, view, 1, digest(NOTHING), NOTHING))
        for receiver in self.honest:
            for view_changes in ((own,), seen, seen + (own,)):
                for pre_prepares in ((wrong,), (null,), ()):
                    if view_changes == seen + (own,) and pre_prepares == () and not self.anything_prepared(seen):
                        continue
                    self.send(receiver, self.sign(NewView(liar, view, view_changes, pre_prepares)))

    def anything_prepared(self, view_changes):
        return any(signed.message.prepared for signed in view_changes)

    def lie_about_a_checkpoint(self, liar, sequence_number):
        victim = self.rng.choice(sorted(self.honest))
        for receiver in self.honest:
            self.send(receiver, self.sign(Checkpoint(liar, sequence_number, state_digest(["a lie"]))))
            self.send(receiver, self.forge(Checkpoint(victim, sequence_number, state_digest(["a lie"])), liar))
            self.send(receiver, self.forge(Checkpoint(victim, sequence_number + 1_000, state_digest(["a lie"])), liar))
            if self.rng.random() < 0.5:
                self.send(receiver, self.sign(Checkpoint(liar, sequence_number + 1_000_000, state_digest(["a lie"]))))

    def lie_about_a_status(self, liar, real):
        victim = self.rng.choice(sorted(self.honest))
        numbers = tuple(self.rng.sample(range(-5, 300), 5))
        made_up = Status(liar, real.view + self.rng.randrange(-1, 3), self.rng.random() < 0.5, self.rng.randrange(-5, 300), self.rng.randrange(-5, 300), numbers, numbers, (victim, liar))
        receiver = self.rng.choice(sorted(self.honest))
        self.send(receiver, self.sign(made_up))
        self.send(receiver, self.forge(replace(made_up, sender=victim), liar))

    def lie(self, liar, signed):
        message = signed.message
        if isinstance(message, Checkpoint):
            told = (liar, "checkpoint", message.sequence_number)
            real = message.sequence_number <= max(self.commit_indexes().values())
            if real and told not in self.lies_told:
                self.lies_told.add(told)
                self.lie_about_a_checkpoint(liar, message.sequence_number)
        if isinstance(message, (PrePrepare, Prepare, Commit)):
            told = (liar, "request", message.view, message.sequence_number)
            if told not in self.lies_told:
                self.lies_told.add(told)
                self.lie_about_a_request(liar, message.view, message.sequence_number)
        if isinstance(message, Status):
            told = (liar, "status", self.ticks)
            if told not in self.lies_told:
                self.lies_told.add(told)
                self.lie_about_a_status(liar, message)
        if isinstance(message, (ViewChange, NewView)):
            told = (liar, "view", message.view, len(self.view_changes_seen.get(message.view, {})))
            if told not in self.lies_told:
                self.lies_told.add(told)
                self.lie_about_a_view_change(liar, message.view)

    def must_wait(self, receiver, signed):
        replica = self.honest[receiver]
        message = signed.message
        if receiver in self.isolated:
            return True
        if isinstance(message, (ViewChange, NewView, Checkpoint, Status)):
            return False
        if message.view > replica.view:
            return True
        return message.view == replica.view and replica.in_view_change

    def deliver_one(self):
        ready = [position for position, (receiver, signed) in enumerate(self.in_flight) if not self.must_wait(receiver, signed)]
        if not ready:
            return False
        position = self.rng.choice(ready)
        receiver, signed = self.in_flight[position]
        if self.rng.random() >= DUPLICATE_RATE:
            self.in_flight.pop(position)
        self.deliver(receiver, signed)
        return True

    def deliver(self, receiver, signed):
        message = signed.message
        if isinstance(message, PrePrepare):
            self.requests_seen.setdefault(message.sequence_number, {})[message.digest] = message.requests
        if isinstance(message, ViewChange) and message.sender in self.honest:
            self.view_changes_seen.setdefault(message.view, {})[message.sender] = signed
        self.multicast(receiver, self.honest[receiver].handle(signed))
        if isinstance(message, Status):
            for missing in self.honest[receiver].answer_status(signed):
                self.send(message.sender, missing)
        if self.liars_lie:
            for liar in sorted(self.liars):
                self.lie(liar, signed)
        self.observe()
        self.check_safety(getattr(message, "sequence_number", None))

    def submit(self, requests):
        self.outstanding += list(requests)

    def ask_again(self):
        done = {digest(batch(each)) for each in self.decided_requests()}
        self.outstanding = [each for each in self.outstanding if digest(batch(each)) not in done]
        oldest = {}
        for each in self.outstanding:
            oldest.setdefault(each.message.client, each)
        for replica_id in sorted(self.honest):
            for each in oldest.values():
                if replica_id not in self.isolated and self.rng.random() >= self.drop_rate:
                    self.multicast(replica_id, self.honest[replica_id].handle_request(each))

    def pass_time(self, ticks):
        for _ in range(ticks):
            if self.ticks % CLIENT_RETRY_INTERVAL == 0:
                self.ask_again()
            self.ticks += 1
            if self.intruder:
                self.intrude()
            for replica_id in sorted(self.honest):
                self.multicast(replica_id, self.honest[replica_id].tick())
            waiting, self.in_flight = self.in_flight, []
            self.rng.shuffle(waiting)
            for receiver, signed in waiting:
                if receiver not in self.honest or receiver in self.isolated or self.rng.random() < self.drop_rate:
                    continue
                if self.rng.random() < DELIVERY_RATE:
                    self.deliver(receiver, signed)
                else:
                    self.in_flight.append((receiver, signed))
            self.observe()

    def intrude(self):
        heard = [forged_request(self.rng.randrange(1_000, 2_000))]
        if self.decided:
            heard += self.decided[self.rng.choice(sorted(self.decided))]
        for replica_id in sorted(self.honest):
            if replica_id not in self.isolated:
                for each in heard:
                    self.multicast(replica_id, self.honest[replica_id].handle_request(each))

    def pass_time_until(self, done, limit):
        while not done() and self.ticks < limit:
            self.pass_time(1)
        return done()

    def observe(self):
        for replica_id, replica in self.honest.items():
            log = self.logs[replica_id]
            while len(log) < replica.commit_index:
                number = len(log) + 1
                assert replica.committed_local(number), f"{replica_id} skipped {number}"
                if number > replica.low_watermark:
                    committed = replica.requests_at(number)
                else:
                    assert number in self.decided, f"{replica_id} jumped over {number}, which no honest replica committed"
                    committed = self.decided[number]
                assert all(self.clients.verify(each) for each in committed), f"{replica_id} committed a request no client signed at {number}"
                decided = self.decided.setdefault(number, committed)
                assert committed == decided, f"two requests committed at {number}: {replica_id} has {committed}, decided was {decided}"
                log.append(committed)
            self.take_checkpoints(replica_id, replica)

    def take_checkpoints(self, replica_id, replica):
        if not self.checkpoint_interval:
            return
        while self.checkpoints_taken[replica_id] + self.checkpoint_interval <= replica.commit_index:
            self.checkpoints_taken[replica_id] += self.checkpoint_interval
            number = self.checkpoints_taken[replica_id]
            self.multicast(replica_id, replica.take_checkpoint(number, state_digest(self.logs[replica_id][:number])))

    def run(self, steps=None):
        taken = 0
        while self.in_flight and taken != steps:
            self.steps += 1
            taken += 1
            assert self.steps < MAX_STEPS, "the cluster never went quiet"
            if not self.deliver_one():
                break
        self.check_safety(None)

    def check_safety(self, sequence_number):
        numbers = sorted(self.requests_seen) if sequence_number is None else [sequence_number]
        for number in numbers:
            prepared = {}
            for replica_id, replica in self.honest.items():
                if replica.prepared(number):
                    prepared.setdefault(replica.view, {})[replica_id] = replica.requests_at(number)
            for view, requests in prepared.items():
                different = [each for each in requests.values() if each != next(iter(requests.values()))]
                assert not different, f"two requests prepared at {number} in view {view}: {requests}"
        self.observe()

    def views(self):
        return {replica_id: replica.view for replica_id, replica in self.honest.items()}

    def commit_indexes(self):
        return {replica_id: replica.commit_index for replica_id, replica in self.honest.items()}

    def committed_requests(self, replica_id):
        return [each for committed in self.logs[replica_id] for each in committed]

    def decided_requests(self):
        return [each for committed in self.decided.values() for each in committed]

    def settled_except_for_replicas_ahead(self, requests):
        decided = {digest(batch(each)) for each in self.decided_requests()}
        indexes, views = self.commit_indexes(), self.views()
        behind = {replica_id for replica_id, index in indexes.items() if index < len(self.decided)}
        if len(behind) > (len(views) - 1) // 3 or not all(digest(batch(each)) in decided for each in requests):
            return False
        common_view = max(view for replica_id, view in views.items() if replica_id not in behind)
        return all(views[replica_id] > common_view for replica_id in behind)

    def low_watermarks(self):
        return {replica_id: replica.low_watermark for replica_id, replica in self.honest.items()}
