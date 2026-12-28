"""Keys of clients, signed requests, and signed PBFT messages of every kind, shared by the PBFT tests."""

from graft.pbft.messages import Checkpoint, Commit, Data, Fetch, NewView, PreparedCertificate, PrePrepare, Prepare, Reply, Request, Status, ViewChange
from graft.pbft.replica import Replica
from graft.signing import Signer, digest, generate_private_key, public_key_of

IDS = ("a", "b", "c", "d")
KEYS = {replica_id: generate_private_key() for replica_id in IDS}
PUBLIC_KEYS = {replica_id: public_key_of(key) for replica_id, key in KEYS.items()}
CLIENT_IDS = ("c0", "c1", "c2", "c3")
CLIENT_KEYS = {client: generate_private_key() for client in CLIENT_IDS}
CLIENT_PUBLIC_KEYS = {client: public_key_of(key) for client, key in CLIENT_KEYS.items()}


NOTHING = ()


def batch(request):
    return request if isinstance(request, tuple) else (request,)


def signed_request(operation, timestamp=1, client="c1"):
    return Signer(client, CLIENT_KEYS[client]).sign(Request(operation=operation, timestamp=timestamp, client=client))


REQUEST = signed_request({"op": "set", "key": "x", "value": [1, {"deep": None}, 2.5, True]}, 7, "c1")
OTHER = signed_request({"op": "delete", "key": "y"}, 8, "c2")


def sign(message):
    return Signer(message.sender, KEYS[message.sender]).sign(message)


def replica(replica_id):
    return Replica(replica_id, KEYS[replica_id], PUBLIC_KEYS, CLIENT_PUBLIC_KEYS)


def pre_prepare(request=REQUEST, sequence_number=1, view=0):
    return sign(PrePrepare(sender=IDS[view % 4], view=view, sequence_number=sequence_number, digest=digest(batch(request)), requests=batch(request)))


def prepare(sender, request=REQUEST, sequence_number=1, view=0):
    return sign(Prepare(sender=sender, view=view, sequence_number=sequence_number, digest=digest(batch(request))))


def commit(sender, request=REQUEST, sequence_number=1, view=0):
    return sign(Commit(sender=sender, view=view, sequence_number=sequence_number, digest=digest(batch(request))))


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
        pre_prepares=(pre_prepare(REQUEST, 5, view=1), pre_prepare(NOTHING, 6, view=1), pre_prepare(OTHER, 7, view=1)),
    )
)
SAMPLES = {
    "pre_prepare": pre_prepare(),
    "pre_prepare_of_the_null_request": pre_prepare(NOTHING, 3),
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
STATE = {
    "store": {"last_applied": 4, "data": {"x": [1, {"deep": None}, 2.5, True], "y": "text"}, "requests": {"r1": [2, {"ok": True, "value": 1}]}},
    "latest_replies": {"c1": [7, {"ok": True, "value": [1, {"deep": None}, 2.5, True]}], "c2": [8, {"ok": True, "value": None}]},
}
SERVER_SAMPLES = {
    "request": REQUEST,
    "reply": sign(Reply(sender="b", view=2, timestamp=7, client="c1", result={"ok": True, "value": [1, {"deep": None}, 2.5, True]})),
    "reply_without_a_result": sign(Reply(sender="c", view=2**33, timestamp=2**40, client="c2", result=None)),
    "fetch": sign(Fetch(sender="d", sequence_number=2**40)),
    "data": sign(Data(sender="a", sequence_number=4, state=STATE)),
    "status": sign(Status("b", 2**33, False, 4, 2**40, (7, 9), (9,), ())),
    "status_in_a_view_change": sign(Status("c", 3, True, 0, 0, (), (), ("a", "d"))),
    "data_of_an_empty_state": sign(Data(sender="a", sequence_number=0, state={})),
}
SERVER_SLOTS = {
    "request": "request",
    "reply": "reply",
    "reply_without_a_result": "reply",
    "fetch": "fetch",
    "data": "data",
    "status": "status",
    "status_in_a_view_change": "status",
    "data_of_an_empty_state": "data",
}
