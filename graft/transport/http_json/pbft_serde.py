import json
from dataclasses import asdict

from graft.serialization import MAX_NESTING_DEPTH, MAX_STATE_NESTING_DEPTH, depth_of
from graft.pbft.messages import Checkpoint, Commit, Data, Fetch, NewView, PreparedCertificate, PrePrepare, Prepare, Reply, Request, Status, ViewChange
from graft.signing import SignedMessage


def whole_number(value):
    if type(value) != int or not -2**63 <= value < 2**63:
        raise ValueError(f"expected a whole number, got {value!r}")

    return value


def text(value):
    if type(value) != str:
        raise ValueError(f"expected text, got {value!r}")

    return value


def flag(value):
    if type(value) != bool:
        raise ValueError(f"expected true or false, got {value!r}")

    return value


def operation(value):
    if depth_of(value) > MAX_NESTING_DEPTH:
        raise ValueError("the operation is nested too deep")

    return value


def state(value):
    if type(value) != dict or depth_of(value) > MAX_STATE_NESTING_DEPTH:
        raise ValueError("a state is an object that is not nested too deep")

    return value

def signature(value):
    return bytes.fromhex(text(value))


def many(decode_one):
    def decode(items):
        if type(items) != list:
            raise ValueError(f"expected a list, got {items!r}")

        return tuple(decode_one(item) for item in items)

    return decode


def record(cls):
    def decode(data):
        decoders = FIELDS[cls]

        if type(data) != dict or set(data) != set(decoders):
            raise ValueError(f"not a {cls.__name__}: {data!r}")

        return cls(**{name: decode_field(data[name]) for name, decode_field in decoders.items()})

    return decode


def signed(cls):
    decode_message = record(cls)

    def decode(data):
        if type(data) != dict or set(data) != {"message", "signature"}:
            raise ValueError(f"not a signed {cls.__name__}: {data!r}")

        return SignedMessage(decode_message(data["message"]), signature(data["signature"]))

    return decode


FIELDS = {
    Request: {"operation": operation, "timestamp": whole_number, "client": text},
    PrePrepare: {"sender": text, "view": whole_number, "sequence_number": whole_number, "digest": text, "requests": many(signed(Request))},
    Prepare: {"sender": text, "view": whole_number, "sequence_number": whole_number, "digest": text},
    Commit: {"sender": text, "view": whole_number, "sequence_number": whole_number, "digest": text},
    Checkpoint: {"sender": text, "sequence_number": whole_number, "digest": text},
    PreparedCertificate: {"pre_prepare": signed(PrePrepare), "prepares": many(signed(Prepare))},
    ViewChange: {"sender": text, "view": whole_number, "prepared": many(record(PreparedCertificate)), "checkpoint": many(signed(Checkpoint))},
    NewView: {"sender": text, "view": whole_number, "view_changes": many(signed(ViewChange)), "pre_prepares": many(signed(PrePrepare))},
    Reply: {"sender": text, "view": whole_number, "timestamp": whole_number, "client": text, "result": operation},
    Fetch: {"sender": text, "sequence_number": whole_number},
    Data: {"sender": text, "sequence_number": whole_number, "state": state},
    Status: {
        "sender": text,
        "view": whole_number,
        "in_view_change": flag,
        "low_watermark": whole_number,
        "commit_index": whole_number,
        "prepared": many(whole_number),
        "committed": many(whole_number),
        "view_changes": many(text),
    },
}

SIGNED_TYPES = {cls.__name__: cls for cls in (Request, PrePrepare, Prepare, Commit, Checkpoint, ViewChange, NewView, Reply, Fetch, Data, Status)}


def serialize_signed(signed_message) -> str:
    if type(signed_message.message) not in SIGNED_TYPES.values():
        raise TypeError(f"not a signed PBFT message: {signed_message!r}")

    return json.dumps({"type": type(signed_message.message).__name__, "message": asdict(signed_message.message), "signature": bytes.hex(signed_message.signature)}, default=bytes.hex)


def deserialize_signed(type_name, data) -> SignedMessage:
    return signed(SIGNED_TYPES[type_name])(data)    