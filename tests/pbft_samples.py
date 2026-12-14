"""Signed PBFT messages of every kind, for the tests of the wire formats."""

from graft.pbft.messages import NULL_REQUEST, Checkpoint, Commit, NewView, PreparedCertificate, PrePrepare, Prepare, Request, ViewChange
from graft.pbft.replica import Replica
from graft.signing import Signer, digest, generate_private_key, public_key_of

IDS = ("a", "b", "c", "d")
KEYS = {replica_id: generate_private_key() for replica_id in IDS}
PUBLIC_KEYS = {replica_id: public_key_of(key) for replica_id, key in KEYS.items()}
REQUEST = Request(operation={"op": "set", "key": "x", "value": [1, {"deep": None}, 2.5, True]}, timestamp=7, client="c1")
OTHER = Request(operation={"op": "delete", "key": "y"}, timestamp=8, client="c2")


def sign(message):
    return Signer(message.sender, KEYS[message.sender]).sign(message)


def replica(replica_id):
    return Replica(replica_id, KEYS[replica_id], PUBLIC_KEYS)


def pre_prepare(request=REQUEST, sequence_number=1, view=0):
    return sign(PrePrepare(sender=IDS[view % 4], view=view, sequence_number=sequence_number, digest=digest(request), request=request))


def prepare(sender, request=REQUEST, sequence_number=1, view=0):
    return sign(Prepare(sender=sender, view=view, sequence_number=sequence_number, digest=digest(request)))


def commit(sender, request=REQUEST, sequence_number=1, view=0):
    return sign(Commit(sender=sender, view=view, sequence_number=sequence_number, digest=digest(request)))


def checkpoint(sender, sequence_number=4, state="state after four"):
    return sign(Checkpoint(sender=sender, sequence_number=sequence_number, digest=state))


def certificate(request, sequence_number):
    prepares = (prepare("b", request, sequence_number), prepare("c", request, sequence_number))
    return PreparedCertificate(pre_prepare(request, sequence_number), prepares)


PROOF = (checkpoint("a"), checkpoint("b"), checkpoint("c"))
VIEW_CHANGES = (
    sign(ViewChange(sender="b", view=1, prepared=(certificate(REQUEST, 5), certificate(OTHER, 7)), checkpoint=PROOF)),
    sign(ViewChange(sender="c", view=1, prepared=(), checkpoint=PROOF)),
    sign(ViewChange(sender="d", view=1, prepared=(), checkpoint=())),
)
NEW_VIEW = sign(
    NewView(
        sender="b",
        view=1,
        view_changes=VIEW_CHANGES,
        pre_prepares=(pre_prepare(REQUEST, 5, view=1), pre_prepare(NULL_REQUEST, 6, view=1), pre_prepare(OTHER, 7, view=1)),
    )
)
SAMPLES = {
    "pre_prepare": pre_prepare(),
    "pre_prepare_of_the_null_request": pre_prepare(NULL_REQUEST, 3),
    "prepare": prepare("c"),
    "commit": commit("d", OTHER, 2**40, view=2**33),
    "checkpoint": checkpoint("b"),
    "view_change": VIEW_CHANGES[0],
    "empty_view_change": VIEW_CHANGES[2],
    "new_view": NEW_VIEW,
}
SLOTS = {
    "pre_prepare": "pre_prepare",
    "prepare": "prepare",
    "commit": "commit",
    "checkpoint": "checkpoint",
    "view_change": "view_change",
    "new_view": "new_view",
}
