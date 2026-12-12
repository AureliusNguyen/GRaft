import json

from graft.log import LogEntry
from graft.messages import AppendEntries, AppendEntriesResponse, RequestVote, RequestVoteResponse, InstallSnapshot, PreVote, PreVoteResponse
from graft.transport.grpc_protobuf import raft_pb2

FIELD_OF = {
    RequestVote: "request_vote",
    RequestVoteResponse: "request_vote_response",
    AppendEntries: "append_entries",
    AppendEntriesResponse: "append_entries_response",
    InstallSnapshot: "install_snapshot",
    PreVote: "pre_vote",
    PreVoteResponse: "pre_vote_response",
}
CLASS_OF = {field: cls for cls, field in FIELD_OF.items()}


def to_envelope(message):
    if type(message) not in FIELD_OF:
        raise TypeError(f"not a Raft message: {message!r}")

    values = dict(vars(message))

    if "entries" in values:
        values["entries"] = [
            raft_pb2.LogEntry(term=entry.term, command=json.dumps(entry.command)) for entry in message.entries
        ]

    if "snapshot" in values:
        values["snapshot"] = json.dumps(message.snapshot)

    envelope = raft_pb2.Envelope()
    getattr(envelope, FIELD_OF[type(message)]).CopyFrom(getattr(raft_pb2, type(message).__name__)(**values))

    return envelope


def from_envelope(envelope):
    field = envelope.WhichOneof("message")

    if field is None:
        raise ValueError("the envelope holds no message")

    inner = getattr(envelope, field)
    values = {descriptor.name: getattr(inner, descriptor.name) for descriptor in inner.DESCRIPTOR.fields}

    if "entries" in values:
        values["entries"] = tuple(LogEntry(entry.term, json.loads(entry.command)) for entry in inner.entries)
        
    if "snapshot" in values:
        values["snapshot"] = json.loads(inner.snapshot)

        if not isinstance(values["snapshot"], dict):
            raise ValueError("a snapshot must be a JSON object")

    return CLASS_OF[field](**values)