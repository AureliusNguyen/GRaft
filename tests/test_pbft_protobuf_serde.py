"""Signed PBFT messages survive the trip into a protobuf envelope and back with their signatures intact, and damaged bytes never harm a replica."""

import json
import random

import pytest
from google.protobuf.message import DecodeError

from graft.api import MAX_NESTING_DEPTH
from graft.messages import RequestVote
from graft.pbft.messages import Checkpoint, NewView, PreparedCertificate, PrePrepare, Prepare, Request, ViewChange
from graft.signing import SignedMessage, Verifier, digest
from graft.transport.grpc_protobuf import raft_pb2
from graft.transport.grpc_protobuf.serde import from_envelope, to_envelope
from tests.pbft_samples import NEW_VIEW, PROOF, PUBLIC_KEYS, REQUEST, SAMPLES, SLOTS, VIEW_CHANGES, certificate, commit, pre_prepare, prepare, replica, sign


def over_the_wire(signed):
    return from_envelope(raft_pb2.Envelope.FromString(to_envelope(signed).SerializeToString()))


def nested(depth):
    value = "bottom"
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize("name", SAMPLES)
def test_a_signed_message_comes_back_equal_after_the_round_trip(name):
    envelope = to_envelope(SAMPLES[name])
    assert isinstance(envelope, raft_pb2.Envelope)
    back = from_envelope(envelope)
    assert back == SAMPLES[name]
    assert type(back) is SignedMessage
    assert type(back.message) is type(SAMPLES[name].message)
    assert type(back.signature) is bytes


@pytest.mark.parametrize("name", SAMPLES)
def test_a_signed_message_survives_being_turned_into_bytes_and_its_signature_still_holds(name):
    back = over_the_wire(SAMPLES[name])
    assert back == SAMPLES[name]
    assert Verifier(PUBLIC_KEYS).verify(back) is True


@pytest.mark.parametrize("name", SLOTS)
def test_each_kind_of_signed_message_travels_in_its_own_slot_of_the_envelope(name):
    assert to_envelope(SAMPLES[name]).WhichOneof("message") == SLOTS[name]


def test_the_fields_can_be_read_from_the_envelope_directly():
    signed = pre_prepare()
    inner = to_envelope(signed).pre_prepare
    assert inner.signature == signed.signature
    assert (inner.message.sender, inner.message.view, inner.message.sequence_number, inner.message.digest) == ("a", 0, 1, digest(REQUEST))
    assert json.loads(inner.message.request.operation) == REQUEST.operation
    assert (inner.message.request.timestamp, inner.message.request.client) == (7, "c1")


def test_the_messages_inside_a_view_change_keep_their_own_signatures():
    inner = to_envelope(VIEW_CHANGES[0]).view_change.message
    assert inner.prepared[0].pre_prepare.signature == pre_prepare(REQUEST, 5).signature
    assert [each.message.sender for each in inner.prepared[0].prepares] == ["b", "c"]
    assert [each.signature for each in inner.checkpoint] == [each.signature for each in PROOF]


def test_everything_inside_a_new_view_comes_back_as_tuples_of_signed_messages():
    back = over_the_wire(NEW_VIEW).message
    assert type(back.view_changes) is tuple and type(back.pre_prepares) is tuple
    first = back.view_changes[0]
    assert type(first) is SignedMessage and type(first.message) is ViewChange
    assert type(first.message.prepared) is tuple and type(first.message.checkpoint) is tuple
    found = first.message.prepared[0]
    assert type(found) is PreparedCertificate and type(found.prepares) is tuple
    assert type(found.pre_prepare.message) is PrePrepare and type(found.pre_prepare.message.request) is Request
    assert type(found.prepares[0].message) is Prepare
    assert type(first.message.checkpoint[0].message) is Checkpoint
    assert type(back.pre_prepares[0].message) is PrePrepare


def test_large_numbers_are_kept_exactly():
    back = over_the_wire(SAMPLES["commit"]).message
    assert (back.view, back.sequence_number) == (2**33, 2**40)


def test_a_replica_follows_a_new_view_that_came_over_the_wire():
    backup = replica("d")
    for signed in PROOF:
        backup.handle(over_the_wire(signed))
    sent = backup.handle(over_the_wire(NEW_VIEW))
    assert (backup.view, backup.in_view_change, backup.low_watermark) == (1, False, 4)
    assert [signed.message.sequence_number for signed in sent if isinstance(signed.message, Prepare)] == [5, 6, 7]


def test_a_replica_prepares_and_commits_with_messages_that_came_over_the_wire():
    backup = replica("d")
    for signed in (pre_prepare(), prepare("b"), prepare("c"), commit("a"), commit("b")):
        backup.handle(over_the_wire(signed))
    assert backup.commit_index == 1
    assert backup.request_at(1) == REQUEST


@pytest.mark.parametrize("operation", [None, 0, 1.5, "text", True, [], [1, [2, [3]]], {"a": {"b": [None]}}])
def test_an_operation_can_be_any_json_value(operation):
    signed = pre_prepare(Request(operation=operation, timestamp=1, client="c"))
    back = over_the_wire(signed)
    assert back == signed
    assert type(back.message.request.operation) is type(operation)


def test_an_operation_keyed_by_numbers_arrives_keyed_by_text_with_the_same_digest_and_a_good_signature():
    request = Request(operation={1: "one", 2: {3: "three"}}, timestamp=1, client="c")
    back = over_the_wire(pre_prepare(request))
    assert back.message.request.operation == {"1": "one", "2": {"3": "three"}}
    assert digest(back.message.request) == back.message.digest == digest(request)
    assert Verifier(PUBLIC_KEYS).verify(back) is True


def test_an_operation_may_be_nested_up_to_the_limit_of_the_client_port_and_no_deeper():
    allowed = pre_prepare(Request(operation=nested(MAX_NESTING_DEPTH), timestamp=1, client="c"))
    assert over_the_wire(allowed) == allowed
    too_deep = pre_prepare(Request(operation=nested(MAX_NESTING_DEPTH + 1), timestamp=1, client="c"))
    with pytest.raises(ValueError):
        over_the_wire(too_deep)


def test_an_operation_nested_too_deep_is_refused_wherever_it_hides():
    deep = Request(operation=nested(MAX_NESTING_DEPTH + 1), timestamp=1, client="c")
    hidden = sign(ViewChange(sender="b", view=1, prepared=(certificate(deep, 5),), checkpoint=PROOF))
    with pytest.raises(ValueError):
        over_the_wire(hidden)
    announced = sign(NewView(sender="b", view=1, view_changes=VIEW_CHANGES, pre_prepares=(pre_prepare(deep, 5, view=1),)))
    with pytest.raises(ValueError):
        over_the_wire(announced)


@pytest.mark.parametrize("operation", ["", "not json", "{", "[1,"])
def test_an_operation_that_is_not_json_is_refused(operation):
    envelope = to_envelope(pre_prepare())
    envelope.pre_prepare.message.request.operation = operation
    with pytest.raises(ValueError):
        from_envelope(envelope)


def test_a_pre_prepare_without_a_request_is_refused():
    envelope = to_envelope(pre_prepare())
    envelope.pre_prepare.message.ClearField("request")
    with pytest.raises(ValueError):
        from_envelope(envelope)


def test_a_signed_message_with_nothing_in_it_is_decoded_and_then_ignored_by_a_replica():
    backup = replica("d")
    for slot in ("prepare", "commit", "checkpoint", "view_change", "new_view"):
        envelope = raft_pb2.Envelope()
        getattr(envelope, slot).SetInParent()
        arrived = from_envelope(envelope)
        assert type(arrived) is SignedMessage
        assert arrived.signature == b""
        assert backup.handle(arrived) == []
    assert (backup.view, backup.commit_index) == (0, 0)


@pytest.mark.parametrize(
    "not_signed_pbft",
    [
        prepare("c").message,
        REQUEST,
        SignedMessage(REQUEST, b"\x00" * 64),
        SignedMessage(RequestVote(sender="a", receiver="b", term=1, last_log_index=0, last_log_term=0), b"\x00" * 64),
        SignedMessage(certificate(REQUEST, 1), b"\x00" * 64),
        SignedMessage("text", b"\x00" * 64),
    ],
)
def test_only_signed_pbft_messages_are_put_into_an_envelope(not_signed_pbft):
    with pytest.raises(TypeError):
        to_envelope(not_signed_pbft)


@pytest.mark.parametrize("name", SAMPLES)
def test_damaged_bytes_are_refused_or_harmless(name):
    rng = random.Random(name)
    wire = to_envelope(SAMPLES[name]).SerializeToString()
    backup = replica("d")
    decoded = 0
    for _ in range(400):
        damaged = bytearray(wire)
        for _ in range(rng.randint(1, 3)):
            damaged[rng.randrange(len(damaged))] = rng.randrange(256)
        if bytes(damaged) == wire:
            continue
        try:
            envelope = raft_pb2.Envelope.FromString(bytes(damaged))
            arrived = from_envelope(envelope)
        except (DecodeError, ValueError):
            continue
        decoded += 1
        if type(arrived) is SignedMessage:
            backup.handle(arrived)
    assert decoded > 0
    assert (backup.view, backup.commit_index, backup.sequence_number) == (0, 0, 0)


def test_raft_messages_still_travel_unsigned_as_before():
    vote = RequestVote(sender="a", receiver="b", term=3, last_log_index=7, last_log_term=2)
    envelope = to_envelope(vote)
    assert envelope.WhichOneof("message") == "request_vote"
    assert from_envelope(envelope) == vote
