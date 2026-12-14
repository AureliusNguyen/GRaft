from graft.pbft.messages import Commit, PrePrepare, Prepare, PreparedCertificate, Request, ViewChange, NewView, NULL_REQUEST
from graft.signing import Signer, Verifier, digest, public_key_of


class Replica:
    def __init__(self, replica_id, private_key, public_keys):
        if public_keys.get(replica_id) != public_key_of(private_key):
            raise ValueError("The private key does not belong to this replica")

        self.replica_id = replica_id
        self.replicas = sorted(public_keys)
        self.signer = Signer(replica_id, private_key)
        self.verifier = Verifier(public_keys)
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
    
    def primary_of(self, view):
        return self.replicas[view % len(self.replicas)]
    
    @property
    def primary(self):
        return self.primary_of(self.view)

    def propose(self, request) -> list:
        if self.primary != self.replica_id or self.in_view_change:
            return []

        self.sequence_number += 1
        pre_prepare = self.signer.sign(PrePrepare(self.replica_id, self.view, self.sequence_number, digest(request), request))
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

        if not isinstance(message.request, Request) or digest(message.request) != message.digest:
            return []

        return self.accept_pre_prepare(signed)
    
    def accept_pre_prepare(self, signed) -> list:
        message = signed.message
        self.pre_prepares[message.sequence_number] = signed
        prepare = self.signer.sign(Prepare(self.replica_id, self.view, message.sequence_number, message.digest))
        self.prepares.setdefault(message.sequence_number, {})[self.replica_id] = prepare

        return [prepare] + self.try_to_commit(message.sequence_number)

    def in_current_view(self, message) -> bool:
        return message.view == self.view and message.sequence_number >= 1
    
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
        return sequence_number in self.committed
    
    def make_prepared_certificate(self, sequence_number) -> PreparedCertificate:
        accepted = self.pre_prepares[sequence_number]
        prepares = [signed for _, signed in sorted(self.prepares.get(sequence_number, {}).items()) if signed.message.digest == accepted.message.digest]

        return PreparedCertificate(accepted, tuple(prepares))
    
    def request_at(self, sequence_number):
        if sequence_number in self.committed:
            return self.committed[sequence_number]

        return self.pre_prepares[sequence_number].message.request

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
            self.committed.setdefault(sequence_number, accepted.request)

        self.advance_commit_index()

        return messages

    def advance_commit_index(self):
        while self.committed_local(self.commit_index + 1):
            self.commit_index += 1

    def is_ahead(self, view) -> bool:
        return view > self.view or (view == self.view and self.in_view_change)
    
    def enter_view(self, view):
        self.view = view
        self.in_view_change = True
        self.pre_prepares = {}
        self.prepares = {}
        self.commits = {}

    def start_view_change(self) -> list:
        self.enter_view(self.view + 1)

        return [self.own_view_change()] + self.try_to_send_new_view(self.view)

    def own_view_change(self):
        certificates = tuple(certificate for _, certificate in sorted(self.prepared_certificates.items()))

        return self.signer.sign(ViewChange(self.replica_id, self.view, certificates))

    def valid_certificate(self, certificate, new_view) -> bool:
        if not isinstance(certificate, PreparedCertificate) or not self.verifier.verify(certificate.pre_prepare):
            return False

        accepted = certificate.pre_prepare.message

        if not isinstance(accepted, PrePrepare) or not 0 <= accepted.view < new_view or accepted.sequence_number < 1:
            return False

        if accepted.sender != self.primary_of(accepted.view):
            return False

        if not isinstance(accepted.request, Request) or digest(accepted.request) != accepted.digest:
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

        if not all(self.valid_certificate(certificate, message.view) for certificate in message.prepared):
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

        return self.try_to_send_new_view(message.view)

    def requests_to_propose_again(self, view_changes) -> list:
        latest = {}

        for signed in view_changes:
            for certificate in signed.message.prepared:
                accepted = certificate.pre_prepare.message
                known = latest.get(accepted.sequence_number)

                if known is None or accepted.view > known.view:
                    latest[accepted.sequence_number] = accepted

        return [(number, latest[number].request if number in latest else NULL_REQUEST) for number in range(1, max(latest, default=0) + 1)]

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
            self.signer.sign(PrePrepare(self.replica_id, view, number, digest(request), request))
            for number, request in self.requests_to_propose_again(view_changes)
        )
        messages = [self.signer.sign(NewView(self.replica_id, view, view_changes, pre_prepares))]
        self.in_view_change = False
        self.sequence_number = len(pre_prepares)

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

            if not isinstance(accepted.request, Request) or digest(accepted.request) != accepted.digest:
                return False

            proposed.append((accepted.sequence_number, accepted.request))

        return proposed == self.requests_to_propose_again(message.view_changes)

    def handle_new_view(self, signed) -> list:
        message = signed.message

        if message.sender != self.primary_of(message.view) or not self.is_ahead(message.view):
            return []

        if not self.valid_new_view(message):
            return []

        if self.view < message.view:
            self.enter_view(message.view)

        self.in_view_change = False
        messages = []

        for pre_prepare in message.pre_prepares:
            messages += self.accept_pre_prepare(pre_prepare)

        return messages
    
    HANDLERS = {
        PrePrepare: handle_pre_prepare,
        Prepare: handle_prepare,
        Commit: handle_commit,
        ViewChange: handle_view_change,
        NewView: handle_new_view,
    }

    def handle(self, signed) -> list:
        if not self.verifier.verify(signed):
            return []

        handler = self.HANDLERS.get(type(signed.message))

        if handler is None:
            return []

        return handler(self, signed)