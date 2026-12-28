from graft.pbft.messages import Commit, PrePrepare, Prepare, PreparedCertificate, Request, ViewChange, NewView, Checkpoint, Status
from graft.signing import SignedMessage, Signer, Verifier, digest, public_key_of
from graft.pbft.persistence.base import SavedReplica
from graft.serialization import json_bytes


LOG_SIZE = 200
VIEW_CHANGE_TIMEOUT = 50
RESEND_INTERVAL = 5
RESEND_LIMIT = 20
WINDOW = 1
MAX_BATCH_BYTES = 10**6

def stable_number(proof) -> int:
    return proof[0].message.sequence_number if proof else 0

class Replica:
    def __init__(self, replica_id, private_key, public_keys, client_public_keys, log_size=LOG_SIZE, view_change_timeout=VIEW_CHANGE_TIMEOUT, resend_interval=RESEND_INTERVAL, window=WINDOW, max_batch_bytes=MAX_BATCH_BYTES):
        if public_keys.get(replica_id) != public_key_of(private_key):
            raise ValueError("The private key does not belong to this replica")
        
        if set(client_public_keys) & set(public_keys):
            raise ValueError("A client cannot share an id with a replica")
        
        self.replica_id = replica_id
        self.replicas = sorted(public_keys)
        self.signer = Signer(replica_id, private_key)
        self.verifier = Verifier(public_keys)
        self.client_verifier = Verifier(client_public_keys)
        self.f = (len(self.replicas) - 1) // 3
        self.quorum = (len(self.replicas) + self.f) // 2 + 1
        self.view = 0
        self.sequence_number = 0
        self.commit_index = 0
        self.pre_prepares = {}
        self.prepares = {}
        self.commits = {}
        self.view_changes = {}
        self.in_view_change = False
        self.prepared_certificates = {}
        self.committed = {}
        self.log_size = log_size
        self.window = window
        self.max_batch_bytes = max_batch_bytes
        self.answered_progress = {}
        self.answered_lately = set()
        self.low_watermark = 0
        self.stable_checkpoint = ()
        self.checkpoints = {}
        self.view_change_timeout = view_change_timeout
        self.resend_interval = resend_interval
        self.timeout = view_change_timeout
        self.ticks_remaining = view_change_timeout
        self.resend_ticks_remaining = resend_interval
        self.waiting_for = {}
        self.latest_timestamps = {}
        self.sent_new_view = None
    
    def state_to_save(self, checkpoint_state=None) -> SavedReplica:
        return SavedReplica(
            view=self.view,
            in_view_change=self.in_view_change,
            stable_checkpoint=self.stable_checkpoint,
            sent_new_view=self.sent_new_view,
            pre_prepares=dict(self.pre_prepares),
            prepares=self.own_messages(self.prepares),
            commits=self.own_messages(self.commits),
            prepared_certificates=dict(self.prepared_certificates),
            committed=dict(self.committed),
            checkpoint_state=checkpoint_state,
        )

    def own_messages(self, received) -> dict:
        return {number: messages[self.replica_id] for number, messages in received.items() if self.replica_id in messages}

    def restore(self, saved):
        self.view = saved.view
        self.in_view_change = saved.in_view_change
        self.stable_checkpoint = saved.stable_checkpoint
        self.sent_new_view = saved.sent_new_view
        self.pre_prepares = dict(saved.pre_prepares)
        self.prepares = {number: {self.replica_id: signed} for number, signed in saved.prepares.items()}
        self.commits = {number: {self.replica_id: signed} for number, signed in saved.commits.items()}
        self.prepared_certificates = dict(saved.prepared_certificates)
        self.committed = dict(saved.committed)
        self.low_watermark = stable_number(saved.stable_checkpoint)
        self.sequence_number = max(self.pre_prepares, default=self.low_watermark)
        self.commit_index = self.low_watermark
        self.advance_commit_index()
    
    def primary_of(self, view):
        return self.replicas[view % len(self.replicas)]

    @property
    def primary(self):
        return self.primary_of(self.view)

    def valid_request(self, signed) -> bool:
        return self.client_verifier.verify(signed) and isinstance(signed.message, Request) and type(signed.message.timestamp) is int

    def is_old(self, request) -> bool:
        return request.client in self.latest_timestamps and request.timestamp <= self.latest_timestamps[request.client]

    def handle_request(self, signed) -> list:
        if not self.valid_request(signed) or self.is_old(signed.message):
            return []

        self.wait_for(signed)

        return self.propose_waiting()

    def propose_waiting(self) -> list:
        messages = []

        while self.may_propose() and self.sequence_number < self.commit_index + self.window:
            batch = self.next_batch()

            if not batch:
                break

            messages += self.propose(batch)

        return messages

    def next_batch(self) -> tuple:
        in_progress = self.requests_in_progress()
        batch = []
        size = 0

        for client, signed in self.waiting_for.items():
            if (client, signed.message.timestamp) in in_progress:
                continue

            size += len(json_bytes(signed.message.operation))

            if batch and size > self.max_batch_bytes:
                break

            batch.append(signed)

        return tuple(batch)

    def requests_in_progress(self) -> set:
        return {
            (signed.message.client, signed.message.timestamp)
            for number, pre_prepare in self.pre_prepares.items()
            if number > self.commit_index
            for signed in pre_prepare.message.requests
        }

    def proposes_valid_requests(self, pre_prepare) -> bool:
        return all(self.valid_request(signed) for signed in pre_prepare.requests) and digest(pre_prepare.requests) == pre_prepare.digest

    def timer_running(self) -> bool:
        if not self.in_view_change:
            return bool(self.waiting_for)

        others = sum(1 for signed in self.view_changes.values() if signed.message.view >= self.view)

        return others >= self.quorum - 1

    def restart_timer(self):
        self.ticks_remaining = self.timeout

    def tick(self) -> list:
        if not self.timer_running():
            self.restart_timer()
        else:
            self.ticks_remaining -= 1

            if self.ticks_remaining <= 0:
                return self.start_view_change()

        self.resend_ticks_remaining -= 1

        if self.resend_ticks_remaining > 0:
            return []

        self.resend_ticks_remaining = self.resend_interval
        self.answered_lately.clear()

        return [self.status()]

    def status(self) -> SignedMessage:
        return self.signer.sign(Status(
            sender=self.replica_id,
            view=self.view,
            in_view_change=self.in_view_change,
            low_watermark=self.low_watermark,
            commit_index=self.commit_index,
            prepared=tuple(number for number in sorted(self.own_messages(self.commits)) if number > self.commit_index),
            committed=tuple(number for number in sorted(self.committed) if number > self.commit_index),
            view_changes=tuple(sender for sender, signed in sorted(self.view_changes.items()) if signed.message.view == self.view),
        ))

    def answer_status(self, signed) -> list:
        messages = self.messages_missing_at(signed)

        if not messages:
            return []

        status = signed.message
        progress = (status.view, not status.in_view_change, status.commit_index)
        answered = self.answered_progress.get(status.sender, progress)

        if progress < answered or (progress == answered and status.sender in self.answered_lately):
            return []

        self.answered_progress[status.sender] = progress
        self.answered_lately.add(status.sender)

        return messages

    def messages_missing_at(self, signed) -> list:
        status = signed.message

        if not self.verifier.verify(signed) or not isinstance(status, Status) or status.sender == self.replica_id:
            return []

        return self.checkpoints_missing_at(status) + self.view_messages_missing_at(status) + self.log_messages_missing_at(status)

    def checkpoints_missing_at(self, status) -> list:
        messages = list(self.stable_checkpoint) if self.low_watermark > status.low_watermark else []
        latest = self.checkpoints.get(self.replica_id)

        if latest is not None and latest.message.sequence_number > max(self.low_watermark, status.low_watermark):
            messages.append(latest)

        return messages

    def view_messages_missing_at(self, status) -> list:
        waits_for_this_view = status.view < self.view or (status.view == self.view and status.in_view_change)

        if not waits_for_this_view:
            return []

        if not self.in_view_change:
            return [] if self.sent_new_view is None else [self.sent_new_view]

        if status.view == self.view and self.replica_id in status.view_changes:
            return []

        return [self.own_view_change()]

    def log_messages_missing_at(self, status) -> list:
        if status.view != self.view or status.in_view_change or self.in_view_change:
            return []

        prepared, committed = set(status.prepared), set(status.committed)
        missing = [number for number in sorted(self.pre_prepares) if number > status.commit_index and number not in committed]
        messages = []

        for number in missing[:RESEND_LIMIT]:
            if number not in prepared:
                messages += self.sent_to_prepare(number)

            messages += self.sent_by_this_replica(self.commits, number)

        return messages

    def sent_to_prepare(self, sequence_number) -> list:
        if self.primary == self.replica_id:
            return [self.pre_prepares[sequence_number]]

        return self.sent_by_this_replica(self.prepares, sequence_number)

    def sent_by_this_replica(self, received, sequence_number) -> list:
        messages = received.get(sequence_number, {})

        return [messages[self.replica_id]] if self.replica_id in messages else []

    def may_propose(self) -> bool:
        return self.primary == self.replica_id and not self.in_view_change and self.sequence_number < self.high_watermark

    def propose(self, requests) -> list:
        if not self.may_propose():
            return []

        self.sequence_number += 1
        pre_prepare = self.signer.sign(PrePrepare(self.replica_id, self.view, self.sequence_number, digest(requests), requests))
        self.pre_prepares[self.sequence_number] = pre_prepare

        return [pre_prepare] + self.try_to_commit(self.sequence_number)

    def handle_pre_prepare(self, signed) -> list:
        message = signed.message

        if self.in_view_change or not self.in_current_view(message):
            return []

        if message.sender != self.primary or self.replica_id == self.primary:
            return []

        if message.sequence_number in self.pre_prepares:
            return []

        if not self.proposes_valid_requests(message):
            return []

        return self.accept_pre_prepare(signed)

    def accept_pre_prepare(self, signed) -> list:
        message = signed.message
        self.pre_prepares[message.sequence_number] = signed
        prepare = self.signer.sign(Prepare(self.replica_id, self.view, message.sequence_number, message.digest))
        self.prepares.setdefault(message.sequence_number, {})[self.replica_id] = prepare

        return [prepare] + self.try_to_commit(message.sequence_number)

    def in_current_view(self, message) -> bool:
        return message.view == self.view and self.low_watermark < message.sequence_number <= self.high_watermark

    def handle_prepare(self, signed) -> list:
        message = signed.message

        if not self.in_current_view(message) or message.sender == self.primary:
            return []

        self.prepares.setdefault(message.sequence_number, {}).setdefault(message.sender, signed)

        return self.try_to_commit(message.sequence_number)

    def handle_commit(self, signed) -> list:
        message = signed.message

        if not self.in_current_view(message):
            return []

        self.commits.setdefault(message.sequence_number, {}).setdefault(message.sender, signed)

        return self.try_to_commit(message.sequence_number)

    def count_matching(self, received, sequence_number) -> int:
        expected = self.pre_prepares[sequence_number].message.digest

        return sum(1 for signed in received.get(sequence_number, {}).values() if signed.message.digest == expected)

    def prepared(self, sequence_number) -> bool:
        return sequence_number in self.pre_prepares and self.count_matching(self.prepares, sequence_number) >= self.quorum - 1

    def committed_local(self, sequence_number) -> bool:
        return sequence_number <= self.low_watermark or sequence_number in self.committed

    def make_prepared_certificate(self, sequence_number) -> PreparedCertificate:
        accepted = self.pre_prepares[sequence_number]
        prepares = [signed for _, signed in sorted(self.prepares.get(sequence_number, {}).items()) if signed.message.digest == accepted.message.digest]

        return PreparedCertificate(accepted, tuple(prepares))

    def requests_at(self, sequence_number) -> tuple:
        if sequence_number in self.committed:
            return self.committed[sequence_number]

        return self.pre_prepares[sequence_number].message.requests

    def try_to_commit(self, sequence_number) -> list:
        messages = []

        if not self.prepared(sequence_number):
            return messages

        accepted = self.pre_prepares[sequence_number].message

        if self.replica_id not in self.commits.get(sequence_number, {}):
            self.prepared_certificates[sequence_number] = self.make_prepared_certificate(sequence_number)
            commit = self.signer.sign(Commit(self.replica_id, self.view, sequence_number, accepted.digest))
            self.commits.setdefault(sequence_number, {})[self.replica_id] = commit
            messages.append(commit)

        if self.count_matching(self.commits, sequence_number) >= self.quorum:
            self.committed.setdefault(sequence_number, accepted.requests)

        self.advance_commit_index()

        return messages

    def advance_commit_index(self):
        while self.committed_local(self.commit_index + 1):
            self.commit_index += 1

            for signed in self.committed.get(self.commit_index, ()):
                self.remember_timestamp(signed.message)
                self.stop_waiting_for(signed.message)

    def remember_timestamp(self, request):
        if not self.is_old(request):
            self.latest_timestamps[request.client] = request.timestamp

    def learn_timestamps(self, latest_timestamps):
        for client, timestamp in latest_timestamps.items():
            request = Request(None, timestamp, client)
            self.remember_timestamp(request)
            self.stop_waiting_for(request)
    
    def stop_waiting_for(self, request):
        awaited = self.waiting_for.get(request.client)

        if awaited is None or awaited.message.timestamp > request.timestamp:
            return

        if request.client == self.oldest_waiting_client():
            self.timeout = self.view_change_timeout

        self.remove_waiting(request.client)

    def is_waiting_for(self, request) -> bool:
        awaited = self.waiting_for.get(request.client)

        return awaited is not None and awaited.message.timestamp == request.timestamp

    def oldest_waiting_client(self):
        return next(iter(self.waiting_for), None)

    def wait_for(self, signed):
        request = signed.message
        awaited = self.waiting_for.get(request.client)

        if awaited is not None and awaited.message.timestamp > request.timestamp:
            return

        if awaited is not None and awaited.message.timestamp < request.timestamp:
            self.remove_waiting(request.client)

        self.waiting_for[request.client] = signed

    def remove_waiting(self, client):
        was_oldest = client == self.oldest_waiting_client()
        del self.waiting_for[client]

        if was_oldest and not self.in_view_change:
            self.restart_timer()

    def is_ahead(self, view) -> bool:
        return view > self.view or (view == self.view and self.in_view_change)

    def enter_view(self, view):
        self.view = view
        self.in_view_change = True
        self.sent_new_view = None
        self.pre_prepares = {}
        self.prepares = {}
        self.commits = {}

    def start_view_change(self, view=None) -> list:
        self.enter_view(self.view + 1 if view is None else view)
        self.timeout *= 2
        self.restart_timer()

        return [self.own_view_change()] + self.try_to_send_new_view(self.view)

    def own_view_change(self):
        certificates = tuple(certificate for _, certificate in sorted(self.prepared_certificates.items()))

        return self.signer.sign(ViewChange(self.replica_id, self.view, certificates, self.stable_checkpoint))

    def valid_certificate(self, certificate, new_view, stable) -> bool:
        if not isinstance(certificate, PreparedCertificate) or not self.verifier.verify(certificate.pre_prepare):
            return False

        accepted = certificate.pre_prepare.message

        if not isinstance(accepted, PrePrepare) or not 0 <= accepted.view < new_view:
            return False

        if not stable < accepted.sequence_number <= stable + self.log_size:
            return False

        if accepted.sender != self.primary_of(accepted.view):
            return False

        if not self.proposes_valid_requests(accepted):
            return False

        senders = set()

        for signed in certificate.prepares:
            prepare = signed.message if self.verifier.verify(signed) else None

            if not isinstance(prepare, Prepare) or prepare.sender == accepted.sender:
                return False

            if (prepare.view, prepare.sequence_number, prepare.digest) != (accepted.view, accepted.sequence_number, accepted.digest):
                return False

            senders.add(prepare.sender)

        return len(senders) >= self.quorum - 1

    def valid_view_change(self, signed) -> bool:
        if not self.verifier.verify(signed) or not isinstance(signed.message, ViewChange):
            return False

        message = signed.message

        stable = self.sequence_number_proven_by(message.checkpoint)

        if stable is None:
            return False

        if not all(self.valid_certificate(certificate, message.view, stable) for certificate in message.prepared):
            return False

        numbers = [certificate.pre_prepare.message.sequence_number for certificate in message.prepared]

        return len(numbers) == len(set(numbers))

    def handle_view_change(self, signed) -> list:
        message = signed.message

        if not self.is_ahead(message.view) or not self.valid_view_change(signed):
            return []

        latest = self.view_changes.get(message.sender)

        if latest is not None and latest.message.view >= message.view:
            return []

        self.view_changes[message.sender] = signed

        return self.try_to_send_new_view(message.view) + self.join_view_change()
    
    def join_view_change(self) -> list:
        higher = sorted((signed.message.view for signed in self.view_changes.values() if signed.message.view > self.view), reverse=True)

        if len(higher) > self.f:
            return self.start_view_change(higher[self.f])

        if self.primary_has_left():
            return self.start_view_change()

        return []

    def primary_has_left(self) -> bool:
        signed = self.view_changes.get(self.primary)

        return signed is not None and signed.message.view > self.view

    def batches_to_propose_again(self, view_changes) -> list:
        stable = stable_number(self.latest_checkpoint(view_changes))
        latest = {}

        for signed in view_changes:
            for certificate in signed.message.prepared:
                accepted = certificate.pre_prepare.message
                known = latest.get(accepted.sequence_number)

                if known is None or accepted.view > known.view:
                    latest[accepted.sequence_number] = accepted

        return [(number, latest[number].requests if number in latest else ()) for number in range(stable + 1, max(latest, default=stable) + 1)]

    def latest_checkpoint(self, view_changes) -> tuple:
        return max((signed.message.checkpoint for signed in view_changes), key=stable_number)

    def adopt_checkpoint(self, view_changes):
        proof = self.latest_checkpoint(view_changes)

        if stable_number(proof) > self.low_watermark:
            self.make_stable(proof)

    def try_to_send_new_view(self, view) -> list:
        if self.primary_of(view) != self.replica_id:
            return []

        others = [signed for sender, signed in sorted(self.view_changes.items()) if signed.message.view == view and sender != self.replica_id]

        if len(others) < self.quorum - 1:
            return []

        if self.view < view:
            self.enter_view(view)

        view_changes = tuple([self.own_view_change()] + others)
        pre_prepares = tuple(
            self.signer.sign(PrePrepare(self.replica_id, view, number, digest(requests), requests))
            for number, requests in self.batches_to_propose_again(view_changes)
        )

        self.sent_new_view = self.signer.sign(NewView(self.replica_id, view, view_changes, pre_prepares))
        messages = [self.sent_new_view]
        self.adopt_checkpoint(view_changes)
        self.in_view_change = False
        self.restart_timer()
        self.sequence_number = self.low_watermark + len(pre_prepares)

        for signed in pre_prepares:
            self.pre_prepares[signed.message.sequence_number] = signed
            messages += self.try_to_commit(signed.message.sequence_number)

        return messages

    def valid_new_view(self, message) -> bool:
        senders = {signed.message.sender for signed in message.view_changes if self.valid_view_change(signed) and signed.message.view == message.view}

        if len(senders) < self.quorum or len(senders) != len(message.view_changes):
            return False

        proposed = []

        for signed in message.pre_prepares:
            accepted = signed.message if self.verifier.verify(signed) else None

            if not isinstance(accepted, PrePrepare) or (accepted.sender, accepted.view) != (message.sender, message.view):
                return False

            if not self.proposes_valid_requests(accepted):
                return False

            proposed.append((accepted.sequence_number, accepted.requests))

        return proposed == self.batches_to_propose_again(message.view_changes)

    def handle_new_view(self, signed) -> list:
        message = signed.message

        if message.sender != self.primary_of(message.view) or not self.is_ahead(message.view):
            return []

        if not self.valid_new_view(message):
            return []

        if self.view < message.view:
            self.enter_view(message.view)

        self.adopt_checkpoint(message.view_changes)
        self.in_view_change = False
        self.restart_timer()
        messages = []

        for pre_prepare in message.pre_prepares:
            if pre_prepare.message.sequence_number > self.low_watermark:
                messages += self.accept_pre_prepare(pre_prepare)

        return messages

    @property
    def high_watermark(self):
        return self.low_watermark + self.log_size

    def take_checkpoint(self, sequence_number, state_digest) -> list:
        if sequence_number > self.commit_index:
            raise ValueError("A checkpoint covers only what was committed")

        if sequence_number <= self.low_watermark:
            return []

        checkpoint = self.signer.sign(Checkpoint(self.replica_id, sequence_number, state_digest))
        self.keep_checkpoint(checkpoint)

        return [checkpoint] + self.propose_waiting()

    def handle_checkpoint(self, signed) -> list:
        self.keep_checkpoint(signed)

        return []

    def keep_checkpoint(self, signed):
        message = signed.message
        latest = self.checkpoints.get(message.sender)

        if message.sequence_number <= self.low_watermark:
            return

        if latest is not None and latest.message.sequence_number >= message.sequence_number:
            return

        self.checkpoints[message.sender] = signed
        matching = tuple(
            other
            for _, other in sorted(self.checkpoints.items())
            if (other.message.sequence_number, other.message.digest) == (message.sequence_number, message.digest)
        )

        if len(matching) >= self.quorum:
            self.make_stable(matching)

    def sequence_number_proven_by(self, proof):
        if not proof:
            return 0

        senders = set()

        for signed in proof:
            if not self.verifier.verify(signed) or not isinstance(signed.message, Checkpoint):
                return None

            if (signed.message.sequence_number, signed.message.digest) != (proof[0].message.sequence_number, proof[0].message.digest):
                return None

            senders.add(signed.message.sender)

        if len(senders) < self.quorum or stable_number(proof) < 1:
            return None

        return stable_number(proof)

    def make_stable(self, proof):
        stable = stable_number(proof)
        
        if stable > self.commit_index:
            self.waiting_for.clear()
        
        self.low_watermark = stable
        self.stable_checkpoint = proof
        self.sequence_number = max(self.sequence_number, stable)

        for kept in (self.pre_prepares, self.prepares, self.commits, self.prepared_certificates, self.committed):
            for sequence_number in [number for number in kept if number <= stable]:
                del kept[sequence_number]

        self.advance_commit_index()

    HANDLERS = {
        PrePrepare: handle_pre_prepare,
        Prepare: handle_prepare,
        Commit: handle_commit,
        ViewChange: handle_view_change,
        NewView: handle_new_view,
        Checkpoint: handle_checkpoint,
    }

    def handle(self, signed) -> list:
        if not self.verifier.verify(signed):
            return []

        handler = self.HANDLERS.get(type(signed.message))

        if handler is None:
            return []

        return handler(self, signed) + self.propose_waiting()