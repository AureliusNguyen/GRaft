"""A signed request, a reply, a fetch and data are turned into JSON text and back with their signatures intact, and anything of the wrong kind is refused before it reaches a server."""

import json

import pytest

from graft.pbft.client.client import Client
from graft.pbft.messages import Data, Fetch, Reply, Request
from graft.serialization import MAX_NESTING_DEPTH, MAX_STATE_NESTING_DEPTH
from graft.serialization import json_bytes
from graft.signing import SignedMessage, Verifier
from graft.transport.http_json.serde import deserialize, serialize
from tests.pbft_samples import CLIENT_KEYS, CLIENT_PUBLIC_KEYS, PUBLIC_KEYS, REQUEST, SERVER_SAMPLES, STATE, sign, signed_request
from tests.test_pbft_server import FIRST, deliver, make_server
from tests.test_pbft_state_transfer import behind, donor

JUNK = [None, True, 0, -1, 2**70, 1.5, "", "x", "00", [], {}, [[]], [0], {"message": 0}, {"x": {}}]
FREE_PARTS = ("operation", "result", "state")
EVERYONE = {**PUBLIC_KEYS, **CLIENT_PUBLIC_KEYS}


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


def is_inside_a_free_part(path):
    return any(part in path for part in FREE_PARTS)


def test_the_state_may_be_nested_twice_as_deep_as_an_operation():
    assert MAX_STATE_NESTING_DEPTH == 2 * MAX_NESTING_DEPTH == 64


@pytest.mark.parametrize("name", SERVER_SAMPLES)
def test_a_signed_message_comes_back_equal_after_the_round_trip(name):
    text = serialize(SERVER_SAMPLES[name])
    assert isinstance(text, str)
    back = deserialize(text)
    assert back == SERVER_SAMPLES[name]
    assert type(back) is SignedMessage
    assert type(back.message) is type(SERVER_SAMPLES[name].message)
    assert type(back.signature) is bytes


@pytest.mark.parametrize("name", SERVER_SAMPLES)
def test_the_signature_still_holds_after_the_round_trip(name):
    assert Verifier(EVERYONE).verify(deserialize(serialize(SERVER_SAMPLES[name]))) is True


def test_a_serialized_request_shows_its_kind_its_message_and_the_signature_of_its_client():
    assert as_data(REQUEST) == {
        "type": "Request",
        "message": {"operation": REQUEST.message.operation, "timestamp": 7, "client": "c1"},
        "signature": REQUEST.signature.hex(),
    }


def test_a_serialized_reply_fetch_and_data_show_every_part():
    reply, fetch, data = SERVER_SAMPLES["reply"], SERVER_SAMPLES["fetch"], SERVER_SAMPLES["data"]
    assert as_data(reply) == {
        "type": "Reply",
        "message": {"sender": "b", "view": 2, "timestamp": 7, "client": "c1", "result": {"ok": True, "value": [1, {"deep": None}, 2.5, True]}},
        "signature": reply.signature.hex(),
    }
    assert as_data(fetch) == {"type": "Fetch", "message": {"sender": "d", "sequence_number": 2**40}, "signature": fetch.signature.hex()}
    assert as_data(data) == {"type": "Data", "message": {"sender": "a", "sequence_number": 4, "state": STATE}, "signature": data.signature.hex()}


@pytest.mark.parametrize("name", SERVER_SAMPLES)
def test_a_message_with_any_part_missing_is_refused(name):
    data = as_data(SERVER_SAMPLES[name])
    for path in paths_in(data):
        if not path or is_inside_a_free_part(path[:-1]) or isinstance(path[-1], int):
            continue
        with pytest.raises(ValueError):
            deserialize(json.dumps(removed(data, path)))


@pytest.mark.parametrize("name", SERVER_SAMPLES)
def test_a_message_with_an_extra_part_is_refused(name):
    data = as_data(SERVER_SAMPLES[name])
    for path in ((), ("message",)):
        inside = data
        for key in path:
            inside = inside[key]
        with pytest.raises(ValueError):
            deserialize(json.dumps(replaced(data, path, {**inside, "extra": 1})))


@pytest.mark.parametrize("name", SERVER_SAMPLES)
def test_a_part_of_the_wrong_kind_is_refused_or_harmless_wherever_it_is(name):
    data = as_data(SERVER_SAMPLES[name])
    server = make_server("d")
    refused = 0
    for path in paths_in(data):
        if is_inside_a_free_part(path):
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
            deliver(server, [arrived])
    assert refused > 0
    assert (server.store.last_applied, server.replica.commit_index, server.replica.view) == (0, 0, 0)
    assert server.transport.sent == []
    assert server.latest_replies == {} and server.checkpoint_states == {}


@pytest.mark.parametrize("result", [None, 0, 1.5, "text", True, [], [1, [2, [3]]], {"a": {"b": [None]}}])
def test_a_result_can_be_any_json_value(result):
    signed = sign(Reply(sender="b", view=0, timestamp=1, client="c1", result=result))
    back = deserialize(serialize(signed))
    assert back == signed
    assert type(back.message.result) is type(result)


def test_a_result_and_an_operation_may_be_nested_up_to_the_limit_and_no_deeper():
    for depth, allowed in ((MAX_NESTING_DEPTH, True), (MAX_NESTING_DEPTH + 1, False)):
        for signed in (sign(Reply(sender="b", view=0, timestamp=1, client="c1", result=nested(depth))), signed_request(nested(depth))):
            if allowed:
                assert deserialize(serialize(signed)) == signed
            else:
                with pytest.raises(ValueError):
                    deserialize(serialize(signed))


def test_a_state_may_be_nested_up_to_its_own_limit_and_no_deeper():
    allowed = sign(Data(sender="a", sequence_number=4, state={"store": nested(MAX_STATE_NESTING_DEPTH - 1)}))
    assert deserialize(serialize(allowed)) == allowed
    too_deep = sign(Data(sender="a", sequence_number=4, state={"store": nested(MAX_STATE_NESTING_DEPTH)}))
    with pytest.raises(ValueError):
        deserialize(serialize(too_deep))


@pytest.mark.parametrize("bad", [None, True, 1, 1.5, "x", [], [1], [{}]])
def test_a_state_that_is_not_an_object_is_refused(bad):
    data = as_data(SERVER_SAMPLES["data"])
    data["message"]["state"] = bad
    with pytest.raises(ValueError):
        deserialize(json.dumps(data))


@pytest.mark.parametrize("name, field", [("reply", "view"), ("reply", "timestamp"), ("fetch", "sequence_number"), ("data", "sequence_number"), ("request", "timestamp"), ("status", "view"), ("status", "low_watermark"), ("status", "commit_index")])
def test_a_whole_number_must_be_a_whole_number_that_fits_in_64_bits(name, field):
    data = as_data(SERVER_SAMPLES[name])
    for allowed in (2**63 - 1, -(2**63), 0):
        data["message"][field] = allowed
        assert getattr(deserialize(json.dumps(data)).message, field) == allowed
    for bad in (2**63, -(2**63) - 1, 10**40, None, True, 1.0, "1", [], {}):
        data["message"][field] = bad
        with pytest.raises(ValueError):
            deserialize(json.dumps(data))


@pytest.mark.parametrize("name, field", [("reply", "sender"), ("reply", "client"), ("fetch", "sender"), ("data", "sender"), ("request", "client")])
@pytest.mark.parametrize("bad", [None, True, 1, 1.5, [], {}])
def test_text_that_is_not_text_is_refused(name, field, bad):
    data = as_data(SERVER_SAMPLES[name])
    data["message"][field] = bad
    with pytest.raises(ValueError):
        deserialize(json.dumps(data))


@pytest.mark.parametrize("name", SERVER_SAMPLES)
@pytest.mark.parametrize("bad", [None, True, 1, 1.5, [], {}, "xyz", "0", "zz" * 64])
def test_a_signature_that_is_not_hex_text_is_refused(name, bad):
    with pytest.raises(ValueError):
        deserialize(json.dumps({**as_data(SERVER_SAMPLES[name]), "signature": bad}))


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", "1e999", "[1, NaN]", '{"a": 1.5e400}'])
@pytest.mark.parametrize("signed", [sign(Reply(sender="b", view=0, timestamp=1, client="c1", result="the part")), sign(Data(sender="a", sequence_number=4, state={"store": "the part"}))])
def test_a_result_or_a_state_with_a_number_that_is_not_a_real_number_is_refused(signed, bad):
    text = serialize(signed)
    assert text.count('"the part"') == 1
    assert type(deserialize(text.replace('"the part"', "[1.5, 1e300]"))) is SignedMessage
    with pytest.raises(ValueError):
        deserialize(text.replace('"the part"', bad))


def test_a_message_signed_by_a_liar_with_parts_of_the_wrong_kind_never_gets_through():
    lies = [
        Reply(sender="b", view="0", timestamp=1, client="c1", result=None),
        Reply(sender="b", view=0, timestamp=None, client="c1", result=None),
        Reply(sender="b", view=0, timestamp=1, client=5, result=None),
        Fetch(sender="b", sequence_number="4"),
        Fetch(sender="b", sequence_number=True),
        Fetch(sender="b", sequence_number=[4]),
        Data(sender="b", sequence_number=4.0, state={}),
        Data(sender="b", sequence_number=4, state=[]),
        Data(sender="b", sequence_number=4, state=None),
        Data(sender="b", sequence_number=4, state="state"),
    ]
    for lie in lies:
        with pytest.raises(ValueError):
            deserialize(serialize(sign(lie)))


@pytest.mark.parametrize("name", ["Request", "Reply", "Fetch", "Data", "Status"])
def test_these_messages_travel_only_signed(name):
    signed = {"Request": "request", "Reply": "reply", "Fetch": "fetch", "Data": "data", "Status": "status"}[name]
    flat = {"type": name, **as_data(SERVER_SAMPLES[signed])["message"]}
    with pytest.raises(ValueError):
        deserialize(json.dumps(flat))
    for bare in (SERVER_SAMPLES[signed].message, SignedMessage(SERVER_SAMPLES[signed], b"")):
        with pytest.raises(TypeError):
            serialize(bare)


def test_a_server_awaits_a_request_that_came_over_the_wire():
    server = make_server("d", timeout=30)
    deliver(server, [deserialize(serialize(FIRST))])
    assert server.replica.waiting_for == {"c1": FIRST}


def test_a_client_accepts_replies_that_came_over_the_wire():
    asker = Client("c1", CLIENT_KEYS["c1"], PUBLIC_KEYS)
    asker.request({"op": "get", "key": "x"})
    for sender in ("b", "d"):
        reply = sign(Reply(sender=sender, view=0, timestamp=1, client="c1", result={"ok": True, "value": [1, 2.5, None]}))
        asker.handle_reply(deserialize(serialize(reply)))
    assert asker.accepted_result() == {"ok": True, "value": [1, 2.5, None]}


def test_a_server_answers_a_fetch_and_installs_the_data_that_both_came_over_the_wire():
    giver = donor()
    server = behind(giver.checkpoint_states[2])
    (receiver, fetch), = server.transport.take_sent()
    deliver(giver, [deserialize(serialize(fetch))])
    (receiver, data), = giver.transport.take_sent()
    assert receiver == "b"
    arrived = deserialize(serialize(data))
    assert json_bytes(arrived.message.state) == json_bytes(data.message.state)
    assert Verifier(PUBLIC_KEYS).verify(arrived)
    deliver(server, [arrived])
    assert server.store.last_applied == 2
    assert server.latest_replies == giver.latest_replies
    assert server.state_digest() == giver.state_digest()


@pytest.mark.parametrize("field, bad", [
    ("in_view_change", 1),
    ("in_view_change", None),
    ("prepared", 7),
    ("prepared", [7, "9"]),
    ("committed", [True]),
    ("committed", None),
    ("view_changes", "ad"),
    ("view_changes", [1]),
])
def test_a_status_with_a_part_of_the_wrong_kind_is_refused(field, bad):
    data = as_data(SERVER_SAMPLES["status"])
    data["message"][field] = bad
    with pytest.raises(ValueError):
        deserialize(json.dumps(data))
