import json
from dataclasses import is_dataclass

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVote, RequestVoteResponse, InstallSnapshot, PreVote, PreVoteResponse
from graft.serialization import MAX_NESTING_DEPTH, depth_of, parse_json
from graft.pbft.messages import Checkpoint, Commit, NewView, PreparedCertificate, PrePrepare, Prepare, Request, ViewChange
from graft.signing import SignedMessage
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

SIGNED_FIELD_OF = {
    PrePrepare: "pre_prepare",
    Prepare: "prepare",
    Commit: "commit",
    Checkpoint: "checkpoint",
    ViewChange: "view_change",
    NewView: "new_view",
}

PBFT_CLASSES = {cls.__name__: cls for cls in (Request, PrePrepare, Prepare, Commit, Checkpoint, PreparedCertificate, ViewChange, NewView)}

def to_proto(value):
    if isinstance(value, SignedMessage):
        wrapper = getattr(raft_pb2, "Signed" + type(value.message).__name__)

        return wrapper(message=to_proto(value.message), signature=value.signature)

    if isinstance(value, Request):
        return raft_pb2.Request(operation=json.dumps(value.operation, default=bytes.hex), timestamp=value.timestamp, client=value.client)

    if isinstance(value, tuple):
        return [to_proto(item) for item in value]

    if is_dataclass(value):
        return getattr(raft_pb2, type(value).__name__)(**{name: to_proto(part) for name, part in vars(value).items()})

    return value


def parse_operation(text):
    operation = parse_json(text)

    if depth_of(operation) > MAX_NESTING_DEPTH:
        raise ValueError("the operation is nested too deep")

    return operation


def from_proto(inner):
    name = inner.DESCRIPTOR.name

    if name.startswith("Signed"):
        return SignedMessage(from_proto(inner.message), inner.signature)

    values = {}

    for field in inner.DESCRIPTOR.fields:
        value = getattr(inner, field.name)

        if field.message_type is None:
            values[field.name] = value
        elif field.is_repeated:
            values[field.name] = tuple(from_proto(item) for item in value)
        else:
            values[field.name] = from_proto(value)

    if name == "Request":
        values["operation"] = parse_operation(inner.operation)

    return PBFT_CLASSES[name](**values)

def to_envelope(message):
    if isinstance(message, SignedMessage):
        if type(message.message) not in SIGNED_FIELD_OF:
            raise TypeError(f"not a signed PBFT message: {message!r}")

        envelope = raft_pb2.Envelope()
        getattr(envelope, SIGNED_FIELD_OF[type(message.message)]).CopyFrom(to_proto(message))

        return envelope
    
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
    
    if field in SIGNED_FIELD_OF.values():
        return from_proto(inner)
    
    values = {descriptor.name: getattr(inner, descriptor.name) for descriptor in inner.DESCRIPTOR.fields}

    if "entries" in values:
        values["entries"] = tuple(LogEntry(entry.term, parse_json(entry.command)) for entry in inner.entries)
        
    if "snapshot" in values:
        values["snapshot"] = parse_json(inner.snapshot)

        if not isinstance(values["snapshot"], dict):
            raise ValueError("a snapshot must be a JSON object")

    return CLASS_OF[field](**values)