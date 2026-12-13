from graft.pbft.messages import Commit, PrePrepare, Prepare, Request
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

    @property
    def primary(self):
        return self.replicas[self.view % len(self.replicas)]

    def propose(self, request) -> list:
        if self.primary != self.replica_id:
            return []

        self.sequence_number += 1
        pre_prepare = self.signer.sign(PrePrepare(self.replica_id, self.view, self.sequence_number, digest(request), request))
        self.pre_prepares[self.sequence_number] = pre_prepare

        return [pre_prepare] + self.try_to_commit(self.sequence_number)

    def handle_pre_prepare(self, signed) -> list:
        message = signed.message
        sequence_number = message.sequence_number

        if message.sender != self.primary or self.replica_id == self.primary:
            return []

        if sequence_number in self.pre_prepares:
            return []

        if not isinstance(message.request, Request) or digest(message.request) != message.digest:
            return []

        self.pre_prepares[sequence_number] = signed
        prepare = self.signer.sign(Prepare(self.replica_id, self.view, sequence_number, message.digest))
        self.prepares.setdefault(sequence_number, {})[self.replica_id] = prepare

        return [prepare] + self.try_to_commit(sequence_number)

    def handle_prepare(self, signed) -> list:
        message = signed.message

        if message.sender == self.primary:
            return []

        self.prepares.setdefault(message.sequence_number, {}).setdefault(message.sender, signed)

        return self.try_to_commit(message.sequence_number)

    def handle_commit(self, signed) -> list:
        message = signed.message
        self.commits.setdefault(message.sequence_number, {}).setdefault(message.sender, signed)

        return self.try_to_commit(message.sequence_number)

    def count_matching(self, received, sequence_number) -> int:
        expected = self.pre_prepares[sequence_number].message.digest

        return sum(1 for signed in received.get(sequence_number, {}).values() if signed.message.digest == expected)

    def prepared(self, sequence_number) -> bool:
        return sequence_number in self.pre_prepares and self.count_matching(self.prepares, sequence_number) >= self.quorum - 1

    def committed_local(self, sequence_number) -> bool:
        return self.prepared(sequence_number) and self.count_matching(self.commits, sequence_number) >= self.quorum

    def request_at(self, sequence_number):
        return self.pre_prepares[sequence_number].message.request

    def try_to_commit(self, sequence_number) -> list:
        messages = []

        if self.prepared(sequence_number) and self.replica_id not in self.commits.get(sequence_number, {}):
            accepted = self.pre_prepares[sequence_number].message
            commit = self.signer.sign(Commit(self.replica_id, self.view, sequence_number, accepted.digest))
            self.commits.setdefault(sequence_number, {})[self.replica_id] = commit
            messages.append(commit)

        self.advance_commit_index()

        return messages

    def advance_commit_index(self):
        while self.committed_local(self.commit_index + 1):
            self.commit_index += 1

    HANDLERS = {PrePrepare: handle_pre_prepare, Prepare: handle_prepare, Commit: handle_commit}

    def handle(self, signed) -> list:
        if not self.verifier.verify(signed):
            return []

        message = signed.message
        handler = self.HANDLERS.get(type(message))

        if handler is None or message.view != self.view or message.sequence_number < 1:
            return []

        return handler(self, signed)