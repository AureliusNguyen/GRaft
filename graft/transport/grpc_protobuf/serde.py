import json
from dataclasses import is_dataclass

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVote, RequestVoteResponse, InstallSnapshot, PreVote, PreVoteResponse
from graft.serialization import MAX_NESTING_DEPTH, MAX_STATE_NESTING_DEPTH, depth_of, parse_json
from graft.pbft.messages import Checkpoint, Commit, Data, Fetch, NewView, PreparedCertificate, PrePrepare, Prepare, Reply, Request, ViewChange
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
    Request: "request",
    Reply: "reply",
    Fetch: "fetch",
    Data: "data",
}

PBFT_CLASSES = {cls.__name__: cls for cls in (Request, PrePrepare, Prepare, Commit, Checkpoint, PreparedCertificate, ViewChange, NewView, Reply, Fetch, Data)}
JSON_FIELD_OF = {Request: "operation", Reply: "result", Data: "state"}
MAX_DEPTH_OF = {Request: MAX_NESTING_DEPTH, Reply: MAX_NESTING_DEPTH, Data: MAX_STATE_NESTING_DEPTH}

def to_proto(value):
    if isinstance(value, SignedMessage):
        wrapper = getattr(raft_pb2, "Signed" + type(value.message).__name__)

        return wrapper(message=to_proto(value.message), signature=value.signature)

    if isinstance(value, tuple):
        return [to_proto(item) for item in value]

    if type(value) in JSON_FIELD_OF:
        parts = dict(vars(value))
        name = JSON_FIELD_OF[type(value)]
        parts[name] = json.dumps(parts[name], default=bytes.hex)

        return getattr(raft_pb2, type(value).__name__)(**parts)

    if is_dataclass(value):
        return getattr(raft_pb2, type(value).__name__)(**{name: to_proto(part) for name, part in vars(value).items()})

    return value


def parse_nested(text, cls):
    value = parse_json(text)

    if depth_of(value) > MAX_DEPTH_OF[cls]:
        raise ValueError(f"the {JSON_FIELD_OF[cls]} is nested too deep")

    if cls is Data and type(value) != dict:
        raise ValueError("a state must be a JSON object")

    return value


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

    cls = PBFT_CLASSES[name]

    if cls in JSON_FIELD_OF:
        values[JSON_FIELD_OF[cls]] = parse_nested(getattr(inner, JSON_FIELD_OF[cls]), cls)

    return cls(**values)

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