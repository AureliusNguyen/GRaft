"""Signed PBFT messages are turned into JSON text and back with their signatures intact, and anything of the wrong kind is refused before it reaches a replica."""

import json

import pytest

from graft.serialization import MAX_NESTING_DEPTH
from graft.raft.messages import RequestVote
from graft.pbft.messages import Checkpoint, NewView, PreparedCertificate, PrePrepare, Prepare, Request, ViewChange
from graft.signing import SignedMessage, Verifier, digest
from graft.transport.http_json.serde import deserialize, serialize
from tests.pbft_samples import NEW_VIEW, PROOF, PUBLIC_KEYS, REQUEST, SAMPLES, VIEW_CHANGES, batch, certificate, commit, pre_prepare, prepare, replica, sign, signed_request

JUNK = [None, True, 0, -1, 2**70, 1.5, "", "x", "00", [], {}, [[]], [0], {"message": 0}, {"x": {}}]


def nested(depth):
    value = "bottom"
    for _ in range(depth):
        value = [value]
    return value


def as_data(signed):
    return json.loads(serialize(signed))


def paths_in(value, path=()):
    yield path
    children = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
    for key, child in children:
        yield from paths_in(child, path + (key,))


def replaced(value, path, junk):
    if not path:
        return junk
    copy = dict(value) if isinstance(value, dict) else list(value)
    copy[path[0]] = replaced(value[path[0]], path[1:], junk)
    return copy


def removed(value, path):
    copy = dict(value) if isinstance(value, dict) else list(value)
    if len(path) == 1:
        del copy[path[0]]
    else:
        copy[path[0]] = removed(value[path[0]], path[1:])
    return copy


def is_inside_an_operation(path):
    return "operation" in path


@pytest.mark.parametrize("name", SAMPLES)
def test_a_signed_message_comes_back_equal_after_the_round_trip(name):
    text = serialize(SAMPLES[name])
    assert isinstance(text, str)
    back = deserialize(text)
    assert back == SAMPLES[name]
    assert type(back) is SignedMessage
    assert type(back.message) is type(SAMPLES[name].message)
    assert type(back.signature) is bytes


@pytest.mark.parametrize("name", SAMPLES)
def test_the_signature_still_holds_after_the_round_trip(name):
    assert Verifier(PUBLIC_KEYS).verify(deserialize(serialize(SAMPLES[name]))) is True


def test_a_serialized_prepare_shows_its_kind_its_message_and_its_signature_in_hex():
    signed = prepare("c")
    assert as_data(signed) == {
        "type": "Prepare",
        "message": {"sender": "c", "view": 0, "sequence_number": 1, "digest": digest(batch(REQUEST))},
        "signature": signed.signature.hex(),
    }


def test_a_serialized_pre_prepare_carries_the_signed_request_inside():
    data = as_data(pre_prepare())
    assert data["type"] == "PrePrepare"
    assert data["message"]["requests"][0] == {
        "message": {"operation": REQUEST.message.operation, "timestamp": 7, "client": "c1"},
        "signature": REQUEST.signature.hex(),
    }


def test_the_messages_inside_a_view_change_keep_their_own_signatures():
    data = as_data(VIEW_CHANGES[0])
    inside = data["message"]["prepared"][0]
    assert set(inside) == {"pre_prepare", "prepares"}
    assert inside["pre_prepare"]["signature"] == pre_prepare(REQUEST, 5).signature.hex()
    assert [each["signature"] for each in data["message"]["checkpoint"]] == [each.signature.hex() for each in PROOF]


def test_everything_inside_a_new_view_comes_back_as_tuples_of_signed_messages():
    back = deserialize(serialize(NEW_VIEW)).message
    assert type(back.view_changes) is tuple and type(back.pre_prepares) is tuple
    first = back.view_changes[0]
    assert type(first) is SignedMessage and type(first.message) is ViewChange
    assert type(first.message.prepared) is tuple and type(first.message.checkpoint) is tuple
    found = first.message.prepared[0]
    assert type(found) is PreparedCertificate and type(found.prepares) is tuple
    assert type(found.pre_prepare.message) is PrePrepare and type(found.pre_prepare.message.requests[0]) is SignedMessage
    assert type(found.pre_prepare.message.requests[0].message) is Request
    assert type(found.prepares[0].message) is Prepare
    assert type(first.message.checkpoint[0].message) is Checkpoint
    assert type(back.pre_prepares[0].message) is PrePrepare


def test_a_replica_follows_a_new_view_that_came_over_the_wire():
    backup = replica("d")
    for signed in PROOF:
        backup.handle(deserialize(serialize(signed)))
    sent = backup.handle(deserialize(serialize(NEW_VIEW)))
    assert (backup.view, backup.in_view_change, backup.low_watermark) == (1, False, 4)
    assert [signed.message.sequence_number for signed in sent if isinstance(signed.message, Prepare)] == [5, 6, 7]


def test_a_replica_prepares_and_commits_with_messages_that_came_over_the_wire():
    backup = replica("d")
    for signed in (pre_prepare(), prepare("b"), prepare("c"), commit("a"), commit("b")):
        backup.handle(deserialize(serialize(signed)))
    assert backup.prepared(1)
    assert backup.commit_index == 1
    assert backup.requests_at(1) == batch(REQUEST)


@pytest.mark.parametrize("operation", [None, 0, 1.5, "text", True, [], [1, [2, [3]]], {"a": {"b": [None]}}])
def test_an_operation_can_be_any_json_value(operation):
    signed = pre_prepare(signed_request(operation))
    back = deserialize(serialize(signed))
    assert back == signed
    assert type(back.message.requests[0].message.operation) is type(operation)


def test_an_operation_keyed_by_numbers_arrives_keyed_by_text_with_the_same_digest_and_a_good_signature():
    request = signed_request({1: "one", 2: {3: "three"}})
    back = deserialize(serialize(pre_prepare(request)))
    assert back.message.requests[0].message.operation == {"1": "one", "2": {"3": "three"}}
    assert digest(back.message.requests) == back.message.digest == digest(batch(request))
    assert Verifier(PUBLIC_KEYS).verify(back) is True


def test_an_operation_may_be_nested_up_to_the_limit_of_the_client_port_and_no_deeper():
    allowed = pre_prepare(signed_request(nested(MAX_NESTING_DEPTH)))
    assert deserialize(serialize(allowed)) == allowed
    too_deep = pre_prepare(signed_request(nested(MAX_NESTING_DEPTH + 1)))
    with pytest.raises(ValueError):
        deserialize(serialize(too_deep))


def test_an_operation_nested_too_deep_is_refused_wherever_it_hides():
    deep = signed_request(nested(MAX_NESTING_DEPTH + 1))
    hidden = sign(ViewChange(sender="b", view=1, prepared=(certificate(deep, 5),), checkpoint=PROOF))
    with pytest.raises(ValueError):
        deserialize(serialize(hidden))
    announced = sign(NewView(sender="b", view=1, view_changes=VIEW_CHANGES, pre_prepares=(pre_prepare(deep, 5, view=1),)))
    with pytest.raises(ValueError):
        deserialize(serialize(announced))


@pytest.mark.parametrize(
    "not_signed_pbft",
    [
        prepare("c").message,
        REQUEST.message,
        SignedMessage(REQUEST, b"\x00" * 64),
        SignedMessage(RequestVote(sender="a", receiver="b", term=1, last_log_index=0, last_log_term=0), b"\x00" * 64),
        SignedMessage(certificate(REQUEST, 1), b"\x00" * 64),
        SignedMessage("text", b"\x00" * 64),
    ],
)
def test_only_signed_pbft_messages_are_serialized(not_signed_pbft):
    with pytest.raises(TypeError):
        serialize(not_signed_pbft)


@pytest.mark.parametrize("name", SAMPLES)
def test_a_message_with_any_part_missing_is_refused(name):
    data = as_data(SAMPLES[name])
    for path in paths_in(data):
        if not path or is_inside_an_operation(path[:-1]) or isinstance(path[-1], int):
            continue
        with pytest.raises(ValueError):
            deserialize(json.dumps(removed(data, path)))


@pytest.mark.parametrize("name", SAMPLES)
def test_a_message_with_an_extra_part_anywhere_is_refused(name):
    data = as_data(SAMPLES[name])
    for path in paths_in(data):
        inside = data
        for key in path:
            inside = inside[key]
        if not isinstance(inside, dict) or is_inside_an_operation(path):
            continue
        with pytest.raises(ValueError):
            deserialize(json.dumps(replaced(data, path, {**inside, "extra": 1})))


@pytest.mark.parametrize("name", SAMPLES)
def test_a_part_of_the_wrong_kind_is_refused_or_harmless_wherever_it_is(name):
    data = as_data(SAMPLES[name])
    backup = replica("d")
    refused = 0
    for path in paths_in(data):
        if is_inside_an_operation(path):
            continue
        original = data
        for key in path:
            original = original[key]
        for junk in JUNK:
            if junk == original or (type(junk) is type(original) and not isinstance(original, (dict, list))):
                continue
            try:
                arrived = deserialize(json.dumps(replaced(data, path, junk)))
            except ValueError:
                refused += 1
                continue
            assert type(arrived) is SignedMessage
            backup.handle(arrived)
    assert refused > 0
    assert (backup.view, backup.commit_index, backup.sequence_number) == (0, 0, 0)


@pytest.mark.parametrize("bad", [None, True, 1, 1.5, [], {}, "xyz", "0", "zz" * 64])
def test_a_signature_that_is_not_hex_text_is_refused(bad):
    data = as_data(prepare("c"))
    with pytest.raises(ValueError):
        deserialize(json.dumps({**data, "signature": bad}))


@pytest.mark.parametrize("field", ["view", "sequence_number"])
@pytest.mark.parametrize("bad", [None, True, False, 1.0, "1", [], {}])
def test_a_number_that_is_not_a_whole_number_is_refused(field, bad):
    data = as_data(prepare("c"))
    data["message"][field] = bad
    with pytest.raises(ValueError):
        deserialize(json.dumps(data))


@pytest.mark.parametrize("field", ["sender", "digest"])
@pytest.mark.parametrize("bad", [None, True, 1, 1.5, [], {}])
def test_text_that_is_not_text_is_refused(field, bad):
    data = as_data(prepare("c"))
    data["message"][field] = bad
    with pytest.raises(ValueError):
        deserialize(json.dumps(data))


def request_shaped(message, signature="00"):
    return {"message": message, "signature": signature}


@pytest.mark.parametrize(
    "bad",
    [
        None,
        1,
        "x",
        [],
        [1],
        {"operation": None, "timestamp": 1, "client": "c1"},
        {"message": {"operation": None, "timestamp": 1, "client": "c1"}},
        request_shaped({"operation": None, "timestamp": "1", "client": "c1"}),
        request_shaped({"operation": None, "timestamp": 1, "client": 5}),
        request_shaped({"operation": None, "timestamp": 1, "client": "c1"}, None),
        request_shaped({"operation": None, "timestamp": 1, "client": "c1"}, "xyz"),
        request_shaped({"operation": None, "timestamp": 1, "client": "c1", "extra": 1}),
        {**request_shaped({"operation": None, "timestamp": 1, "client": "c1"}), "extra": 1},
    ],
)
def test_a_request_of_the_wrong_shape_is_refused(bad):
    data = as_data(pre_prepare())
    data["message"]["requests"][0] = bad
    with pytest.raises(ValueError):
        deserialize(json.dumps(data))


def test_a_request_with_any_signature_is_decoded_and_left_for_the_replica_to_refuse():
    data = as_data(pre_prepare())
    data["message"]["requests"][0]["signature"] = "00"
    arrived = deserialize(json.dumps(data))
    assert arrived.message.requests == (SignedMessage(REQUEST.message, b"\x00"),)
    backup = replica("c")
    assert backup.handle(arrived) == []
    assert backup.pre_prepares == {}


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999", "[1, NaN]", '{"a": [Infinity]}', '{"a": 1.5e400}'])
def test_an_operation_with_a_number_that_is_not_a_real_number_is_refused(bad):
    text = serialize(pre_prepare(signed_request("the operation")))
    assert text.count('"the operation"') == 1
    assert deserialize(text.replace('"the operation"', "[1.5, 1e300, -2.5e-300]")).message.requests[0].message.operation == [1.5, 1e300, -2.5e-300]
    with pytest.raises(ValueError):
        deserialize(text.replace('"the operation"', bad))


@pytest.mark.parametrize("field", ["view", "sequence_number"])
def test_a_whole_number_must_fit_in_64_bits_as_it_must_in_protobuf(field):
    data = as_data(prepare("c"))
    for allowed in (2**63 - 1, -(2**63), 0):
        data["message"][field] = allowed
        assert getattr(deserialize(json.dumps(data)).message, field) == allowed
    for bad in (2**63, -(2**63) - 1, 2**70, 10**40):
        data["message"][field] = bad
        with pytest.raises(ValueError):
            deserialize(json.dumps(data))


def test_a_timestamp_must_fit_in_64_bits_as_it_must_in_protobuf():
    data = as_data(pre_prepare())
    data["message"]["requests"][0]["message"]["timestamp"] = 2**63
    with pytest.raises(ValueError):
        deserialize(json.dumps(data))


@pytest.mark.parametrize("field", ["prepared", "checkpoint"])
@pytest.mark.parametrize("bad", [None, 1, "x", {}, [1], ["x"], [None], [[]], [{}]])
def test_a_view_change_whose_lists_are_not_lists_of_the_right_things_is_refused(field, bad):
    data = as_data(VIEW_CHANGES[0])
    data["message"][field] = bad
    with pytest.raises(ValueError):
        deserialize(json.dumps(data))


def test_a_message_of_another_kind_in_the_place_of_a_prepare_is_refused():
    data = as_data(VIEW_CHANGES[0])
    data["message"]["prepared"][0]["prepares"][0] = as_data(PROOF[0])
    with pytest.raises(ValueError):
        deserialize(json.dumps(data))
    data = as_data(VIEW_CHANGES[0])
    data["message"]["checkpoint"][0] = {name: part for name, part in as_data(prepare("b")).items() if name != "type"}
    with pytest.raises(ValueError):
        deserialize(json.dumps(data))


def test_a_message_signed_by_a_liar_with_parts_of_the_wrong_kind_never_gets_through():
    lies = [
        PrePrepare(sender="b", view="0", sequence_number=1, digest="d", requests=batch(REQUEST)),
        PrePrepare(sender="b", view=0, sequence_number=None, digest="d", requests=batch(REQUEST)),
        PrePrepare(sender="b", view=0, sequence_number=1, digest="d", requests=None),
        PrePrepare(sender="b", view=0, sequence_number=1, digest="d", requests="requests"),
        Prepare(sender="b", view=0, sequence_number=1, digest=5),
        Prepare(sender="b", view=[0], sequence_number=1, digest="d"),
        Checkpoint(sender="b", sequence_number="4", digest="d"),
        ViewChange(sender="b", view=1, prepared=None, checkpoint=()),
        ViewChange(sender="b", view=1, prepared=(5,), checkpoint=()),
        ViewChange(sender="b", view=1, prepared=(), checkpoint=5),
        ViewChange(sender="b", view=1, prepared=(PreparedCertificate(None, 5),), checkpoint=()),
        ViewChange(sender="b", view=1, prepared=(PreparedCertificate(pre_prepare(), None),), checkpoint=()),
        ViewChange(sender="b", view=1, prepared=(), checkpoint=("x",)),
        NewView(sender="b", view=1, view_changes=(None,), pre_prepares=()),
        NewView(sender="b", view=1, view_changes=VIEW_CHANGES, pre_prepares="x"),
        NewView(sender="b", view="1", view_changes=VIEW_CHANGES, pre_prepares=()),
    ]
    for lie in lies:
        with pytest.raises(ValueError):
            deserialize(serialize(sign(lie)))


def test_raft_messages_still_travel_unsigned_as_before():
    vote = RequestVote(sender="a", receiver="b", term=3, last_log_index=7, last_log_term=2)
    assert deserialize(serialize(vote)) == vote
    with pytest.raises(ValueError):
        deserialize(json.dumps({"type": "Request", "operation": None, "timestamp": 0, "client": ""}))
    with pytest.raises(ValueError):
        deserialize(json.dumps({"type": "PreparedCertificate", "pre_prepare": {}, "prepares": []}))
    with pytest.raises(ValueError):
        deserialize(json.dumps({"type": "SignedMessage", "message": {}, "signature": ""}))
