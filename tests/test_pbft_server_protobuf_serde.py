"""A signed request, a reply, a fetch and data survive the trip into a protobuf envelope and back with their signatures intact, and damaged bytes never harm a server."""

import random

import pytest
from google.protobuf.message import DecodeError

from graft.pbft.client.client import Client
from graft.pbft.messages import Data, Fetch, Reply
from graft.serialization import MAX_NESTING_DEPTH, MAX_STATE_NESTING_DEPTH
from graft.serialization import json_bytes
from graft.signing import SignedMessage, Verifier
from graft.transport.grpc_protobuf import raft_pb2
from graft.transport.grpc_protobuf.serde import from_envelope, to_envelope
from tests.pbft_samples import CLIENT_KEYS, CLIENT_PUBLIC_KEYS, PUBLIC_KEYS, SERVER_SAMPLES, SERVER_SLOTS, sign, signed_request
from tests.test_pbft_server import FIRST, deliver, make_server
from tests.test_pbft_state_transfer import behind, donor

EVERYONE = {**PUBLIC_KEYS, **CLIENT_PUBLIC_KEYS}


def over_the_wire(signed):
    return from_envelope(raft_pb2.Envelope.FromString(to_envelope(signed).SerializeToString()))


def nested(depth):
    value = "bottom"
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize("name", SERVER_SAMPLES)
def test_a_signed_message_comes_back_equal_after_the_round_trip(name):
    envelope = to_envelope(SERVER_SAMPLES[name])
    assert isinstance(envelope, raft_pb2.Envelope)
    back = from_envelope(envelope)
    assert back == SERVER_SAMPLES[name]
    assert type(back) is SignedMessage
    assert type(back.message) is type(SERVER_SAMPLES[name].message)
    assert type(back.signature) is bytes


@pytest.mark.parametrize("name", SERVER_SAMPLES)
def test_a_signed_message_survives_being_turned_into_bytes_and_its_signature_still_holds(name):
    back = over_the_wire(SERVER_SAMPLES[name])
    assert back == SERVER_SAMPLES[name]
    assert Verifier(EVERYONE).verify(back) is True


@pytest.mark.parametrize("name", SERVER_SLOTS)
def test_each_kind_of_signed_message_travels_in_its_own_slot_of_the_envelope(name):
    assert to_envelope(SERVER_SAMPLES[name]).WhichOneof("message") == SERVER_SLOTS[name]


def test_the_new_slots_keep_the_numbers_they_were_given():
    numbers = {field.name: field.number for field in raft_pb2.Envelope.DESCRIPTOR.fields}
    assert (numbers["request"], numbers["reply"], numbers["fetch"], numbers["data"]) == (14, 15, 16, 17)
    assert numbers["new_view"] == 13
    assert numbers["status"] == 19


@pytest.mark.parametrize("result", [None, 0, 1.5, "text", True, [], [1, [2, [3]]], {"a": {"b": [None]}}])
def test_a_result_can_be_any_json_value(result):
    signed = sign(Reply(sender="b", view=0, timestamp=1, client="c1", result=result))
    back = over_the_wire(signed)
    assert back == signed
    assert type(back.message.result) is type(result)


def test_a_result_and_an_operation_may_be_nested_up_to_the_limit_and_no_deeper():
    for depth, allowed in ((MAX_NESTING_DEPTH, True), (MAX_NESTING_DEPTH + 1, False)):
        for signed in (sign(Reply(sender="b", view=0, timestamp=1, client="c1", result=nested(depth))), signed_request(nested(depth))):
            if allowed:
                assert over_the_wire(signed) == signed
            else:
                with pytest.raises(ValueError):
                    over_the_wire(signed)


def test_a_state_may_be_nested_up_to_its_own_limit_and_no_deeper():
    allowed = sign(Data(sender="a", sequence_number=4, state={"store": nested(MAX_STATE_NESTING_DEPTH - 1)}))
    assert over_the_wire(allowed) == allowed
    too_deep = sign(Data(sender="a", sequence_number=4, state={"store": nested(MAX_STATE_NESTING_DEPTH)}))
    with pytest.raises(ValueError):
        over_the_wire(too_deep)


@pytest.mark.parametrize("bad", ["null", "true", "1", "1.5", '"x"', "[]", "[{}]", "", "{", "NaN", '{"a": Infinity}', '{"a": 1e999}'])
def test_a_state_that_is_not_a_json_object_of_real_numbers_is_refused(bad):
    envelope = to_envelope(SERVER_SAMPLES["data"])
    envelope.data.message.state = bad
    with pytest.raises(ValueError):
        from_envelope(envelope)


@pytest.mark.parametrize("bad", ["", "{", "NaN", "[1, Infinity]", "1e999", "nonsense"])
def test_a_result_that_is_not_json_of_real_numbers_is_refused(bad):
    envelope = to_envelope(SERVER_SAMPLES["reply"])
    envelope.reply.message.result = bad
    with pytest.raises(ValueError):
        from_envelope(envelope)


@pytest.mark.parametrize("slot", ["request", "reply", "fetch", "data"])
def test_an_empty_slot_is_refused_or_harmless(slot):
    envelope = raft_pb2.Envelope()
    getattr(envelope, slot).SetInParent()
    server = make_server("d")
    try:
        arrived = from_envelope(envelope)
    except ValueError:
        return
    assert type(arrived) is SignedMessage
    deliver(server, [arrived])
    assert (server.store.last_applied, server.replica.commit_index, server.replica.waiting_for) == (0, 0, {})
    assert server.transport.sent == []


@pytest.mark.parametrize("not_signed", [SERVER_SAMPLES["reply"].message, SERVER_SAMPLES["fetch"].message, SERVER_SAMPLES["data"].message, SignedMessage(SERVER_SAMPLES["fetch"], b"")])
def test_these_messages_travel_only_signed(not_signed):
    with pytest.raises(TypeError):
        to_envelope(not_signed)


@pytest.mark.parametrize("name", SERVER_SAMPLES)
def test_damaged_bytes_are_refused_or_harmless(name):
    rng = random.Random(name)
    good = to_envelope(SERVER_SAMPLES[name]).SerializeToString()
    server = make_server("d")
    refused = 0
    for _ in range(300):
        damaged = bytearray(good)
        for _ in range(rng.randint(1, 3)):
            damaged[rng.randrange(len(damaged))] = rng.randrange(256)
        try:
            arrived = from_envelope(raft_pb2.Envelope.FromString(bytes(damaged)))
        except (DecodeError, ValueError):
            refused += 1
            continue
        deliver(server, [arrived])
    assert refused > 0
    assert (server.store.last_applied, server.replica.commit_index, server.replica.view) == (0, 0, 0)
    assert server.latest_replies == {} and server.checkpoint_states == {}


def test_a_server_awaits_a_request_that_came_over_the_wire():
    server = make_server("d", timeout=30)
    deliver(server, [over_the_wire(FIRST)])
    assert server.replica.waiting_for == {"c1": FIRST}


def test_a_client_accepts_replies_that_came_over_the_wire():
    asker = Client("c1", CLIENT_KEYS["c1"], PUBLIC_KEYS)
    asker.request({"op": "get", "key": "x"})
    for sender in ("b", "d"):
        reply = sign(Reply(sender=sender, view=0, timestamp=1, client="c1", result={"ok": True, "value": [1, 2.5, None]}))
        asker.handle_reply(over_the_wire(reply))
    assert asker.accepted_result() == {"ok": True, "value": [1, 2.5, None]}


def test_a_server_answers_a_fetch_and_installs_the_data_that_both_came_over_the_wire():
    giver = donor()
    server = behind(giver.checkpoint_states[2])
    (receiver, fetch), = server.transport.take_sent()
    deliver(giver, [over_the_wire(fetch)])
    (receiver, data), = giver.transport.take_sent()
    arrived = over_the_wire(data)
    assert json_bytes(arrived.message.state) == json_bytes(data.message.state)
    assert Verifier(PUBLIC_KEYS).verify(arrived)
    deliver(server, [arrived])
    assert server.store.last_applied == 2
    assert server.latest_replies == giver.latest_replies
    assert server.state_digest() == giver.state_digest()
