import json
from dataclasses import asdict, fields

from graft.serialization import parse_json
from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVote, RequestVoteResponse, InstallSnapshot, InstallSnapshotResponse, PreVote, PreVoteResponse
from graft.signing import SignedMessage
from graft.transport.http_json.pbft_serde import SIGNED_TYPES, deserialize_signed, serialize_signed

MESSAGE_TYPES = {
    "RequestVote": RequestVote,
    "RequestVoteResponse": RequestVoteResponse,
    "AppendEntries": AppendEntries,
    "AppendEntriesResponse": AppendEntriesResponse,
    "InstallSnapshot": InstallSnapshot,
    "PreVote": PreVote,
    "PreVoteResponse": PreVoteResponse,
    "InstallSnapshotResponse": InstallSnapshotResponse,
}

def serialize(message) -> str:
    if isinstance(message, SignedMessage):
        return serialize_signed(message)
    
    if type(message) not in MESSAGE_TYPES.values():
        raise TypeError(f"not a Raft message: {message!r}")
    
    data = asdict(message)
    data["type"] = type(message).__name__
    
    return json.dumps(data)

def deserialize(text: str):
    data = parse_json(text)
    
    if not isinstance(data, dict):
        raise ValueError("a message must be a JSON object")
    
    type_name = data.pop("type", None)
    
    if isinstance(type_name, str) and type_name in SIGNED_TYPES:
        return deserialize_signed(type_name, data)
    
    if not isinstance(type_name, str) or type_name not in MESSAGE_TYPES:
        raise ValueError(f"unknown message type: {type_name!r}")
    
    cls = MESSAGE_TYPES[type_name]
    expected_fields = {field.name for field in fields(cls)}
    
    if set(data) != expected_fields:
        raise ValueError(f"message {type_name} has unexpected fields: {set(data) - expected_fields}")
    
    for field in fields(cls):
        value = data[field.name]
        
        if field.name == "entries":
            data["entries"] = deserialize_entries(value)
        elif type(value) != field.type:
            raise ValueError(f"message {type_name} has field {field.name} with value {value!r} of type {type(value)}, expected {field.type}")
    
    return cls(**data)  

def deserialize_entries(items) -> tuple:
    if type(items) != list:
        raise ValueError(f"entries must be a list, got {type(items)}")
    
    log_entries = []
    
    for item in items:
        if (
            type(item) == dict
            and set(item) == {"term", "command"}
            and type(item["term"]) == int
        ):
            log_entries.append(LogEntry(term=item["term"], command=item["command"]))
        else:
            raise ValueError(f"invalid entry: {item!r}")
    
    return tuple(log_entries)
            