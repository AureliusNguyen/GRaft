from concurrent.futures import Future
from dataclasses import replace

from graft.pbft.messages import Checkpoint, Commit, PrePrepare, Prepare, Reply, Request
from graft.pbft.replica import NULL_REQUEST
from graft.pbft.server import PbftServer
from graft.raft.server import RaftServer
from graft.signing import digest

LIE = {"ok": True, "value": "made up by a traitor"}


def answered(result) -> Future:
    future = Future()
    future.set_result(result)

    return future


class LyingRaftServer(RaftServer):
    def submit(self, command) -> Future:
        super().submit(command)

        return answered(LIE)

    def read(self, command) -> Future:
        return answered(LIE)


class LyingPbftServer(PbftServer):
    def submit(self, signed) -> Future:
        super().submit(signed)
        replica, request = self.replica, signed.message

        return answered(replica.signer.sign(Reply(replica.replica_id, replica.view, request.timestamp, request.client, LIE)))


class TwoStoriesPbftServer(PbftServer):
    def send_outgoing(self):
        self.outgoing = [(receiver, self.story_for(receiver, signed)) for receiver, signed in self.outgoing]
        super().send_outgoing()

    def story_for(self, receiver, signed):
        message, replica = signed.message, self.replica

        if not isinstance(message, (PrePrepare, Prepare, Commit, Checkpoint)) or message.sender != replica.replica_id:
            return signed

        if (replica.replicas.index(receiver) + message.sequence_number) % 2 == 0:
            return signed

        lie = {"digest": digest(NULL_REQUEST)}

        if isinstance(message, PrePrepare):
            lie["request"] = NULL_REQUEST

        return replica.signer.sign(replace(message, **lie))


class IgnoringPbftServer(PbftServer):
    def ignores(self, signed) -> bool:
        return isinstance(signed.message, Request) and signed.message.client == min(self.replica.client_verifier.public_keys)

    def submit(self, signed) -> Future:
        return Future() if self.ignores(signed) else super().submit(signed)

    def handle(self, signed):
        if not self.ignores(signed):
            super().handle(signed)


LIES = {
    "raft": {"answers": LyingRaftServer},
    "pbft": {"answers": LyingPbftServer, "stories": TwoStoriesPbftServer, "ignores": IgnoringPbftServer},
}
