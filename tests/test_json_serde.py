"""Messages are turned into JSON text and back, and malformed input is rejected."""

import json

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import (
    AppendEntries,
    AppendEntriesResponse,
    RequestVote,
    RequestVoteResponse,
)
from graft.transport.http_json.serde import deserialize, serialize

MESSAGES = [
    RequestVote(sender="a", receiver="b", term=3, last_log_index=7, last_log_term=2),
    RequestVote(sender="node-1", receiver="node-2", term=0, last_log_index=0, last_log_term=0),
    RequestVoteResponse(sender="b", receiver="a", term=3, vote_granted=True),
    RequestVoteResponse(sender="b", receiver="a", term=4, vote_granted=False),
    AppendEntries(sender="a", receiver="c", term=5, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0),
    AppendEntries(sender="a", receiver="c", term=5, prev_log_index=4, prev_log_term=3, entries=(), leader_commit=4),
    AppendEntries(
        sender="a",
        receiver="c",
        term=5,
        prev_log_index=3,
        prev_log_term=2,
        entries=(LogEntry(4, "set x 1"), LogEntry(5, "set y 2"), LogEntry(5, None)),
        leader_commit=0,
    ),
    AppendEntriesResponse(sender="c", receiver="a", term=5, success=True, match_index=0),
    AppendEntriesResponse(sender="c", receiver="a", term=6, success=False, match_index=0),
]

VALID = {
    "type": "RequestVote",
    "sender": "a",
    "receiver": "b",
    "term": 3,
    "last_log_index": 7,
    "last_log_term": 2,
}


def changed(**changes):
    return json.dumps({**VALID, **changes})


def without(key):
    return json.dumps({name: value for name, value in VALID.items() if name != key})


@pytest.mark.parametrize("message", MESSAGES)
def test_serialize_returns_text(message):
    assert isinstance(serialize(message), str)


def test_serialized_request_vote_has_its_type_and_every_field():
    message = RequestVote(sender="a", receiver="b", term=3, last_log_index=7, last_log_term=2)
    assert json.loads(serialize(message)) == VALID


def test_serialized_request_vote_response():
    message = RequestVoteResponse(sender="b", receiver="a", term=3, vote_granted=True)
    assert json.loads(serialize(message)) == {
        "type": "RequestVoteResponse",
        "sender": "b",
        "receiver": "a",
        "term": 3,
        "vote_granted": True,
    }


def test_serialized_append_entries():
    message = AppendEntries(sender="a", receiver="c", term=5, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0)
    assert json.loads(serialize(message)) == {
        "type": "AppendEntries",
        "sender": "a",
        "receiver": "c",
        "term": 5,
        "prev_log_index": 0,
        "prev_log_term": 0,
        "entries": [],
        "leader_commit": 0,
        "heartbeat_round": 0,
    }


def test_serialized_append_entries_carries_its_entries_as_a_list_of_objects():
    message = AppendEntries(
        sender="a",
        receiver="c",
        term=5,
        prev_log_index=3,
        prev_log_term=2,
        entries=(LogEntry(4, "set x 1"), LogEntry(5, {"op": "set", "key": "y"})),
        leader_commit=0,
    )
    assert json.loads(serialize(message))["entries"] == [
        {"term": 4, "command": "set x 1"},
        {"term": 5, "command": {"op": "set", "key": "y"}},
    ]


def test_serialized_append_entries_response():
    message = AppendEntriesResponse(sender="c", receiver="a", term=6, success=False, match_index=0)
    assert json.loads(serialize(message)) == {
        "type": "AppendEntriesResponse",
        "sender": "c",
        "receiver": "a",
        "term": 6,
        "success": False,
        "match_index": 0,
        "heartbeat_round": 0,
    }


@pytest.mark.parametrize("not_a_message", ["hello", 42, None, {"term": 1}, LogEntry(1, "cmd")])
def test_serialize_rejects_anything_that_is_not_a_message(not_a_message):
    with pytest.raises(TypeError):
        serialize(not_a_message)


@pytest.mark.parametrize("message", MESSAGES)
def test_deserialize_reverses_serialize(message):
    restored = deserialize(serialize(message))
    assert restored == message
    assert type(restored) is type(message)


def test_deserialize_reads_hand_written_json():
    text = (
        '{"term": 5, "receiver": "c",   "sender": "a", "type": "AppendEntries",'
        ' "entries": [], "prev_log_term": 0, "prev_log_index": 0, "leader_commit": 0, "heartbeat_round": 0}'
    )
    assert deserialize(text) == AppendEntries(sender="a", receiver="c", term=5, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0)


def test_deserialize_keeps_true_and_false_as_booleans():
    granted = deserialize(serialize(RequestVoteResponse(sender="b", receiver="a", term=1, vote_granted=True)))
    refused = deserialize(serialize(RequestVoteResponse(sender="b", receiver="a", term=1, vote_granted=False)))
    assert granted.vote_granted is True
    assert refused.vote_granted is False


@pytest.mark.parametrize(
    "text",
    ["", "hello", "{", '{"type": "RequestVote"', "{'type': 'RequestVote'}"],
)
def test_deserialize_rejects_text_that_is_not_json(text):
    with pytest.raises(ValueError):
        deserialize(text)


@pytest.mark.parametrize("text", ["[]", "[1, 2]", '"RequestVote"', "3", "null", "true"])
def test_deserialize_rejects_json_that_is_not_an_object(text):
    with pytest.raises(ValueError):
        deserialize(text)


@pytest.mark.parametrize(
    "bad_type",
    ["Hello", "LogEntry", "requestvote", "REQUESTVOTE", "", None, 3, ["RequestVote"], {"a": 1}],
)
def test_deserialize_rejects_an_unknown_type(bad_type):
    with pytest.raises(ValueError):
        deserialize(changed(type=bad_type))


def test_deserialize_rejects_a_missing_type():
    with pytest.raises(ValueError):
        deserialize(without("type"))


@pytest.mark.parametrize("field", ["sender", "receiver", "term", "last_log_index", "last_log_term"])
def test_deserialize_rejects_a_missing_field(field):
    with pytest.raises(ValueError):
        deserialize(without(field))


def test_deserialize_rejects_an_unexpected_field():
    with pytest.raises(ValueError):
        deserialize(changed(extra="surprise"))


def test_deserialize_rejects_a_field_that_belongs_to_another_message():
    with pytest.raises(ValueError):
        deserialize(changed(vote_granted=True))


@pytest.mark.parametrize("bad_term", ["3", 3.5, 3.0, True, False, None, [3], {"term": 3}])
def test_deserialize_rejects_a_number_field_that_is_not_a_whole_number(bad_term):
    with pytest.raises(ValueError):
        deserialize(changed(term=bad_term))


@pytest.mark.parametrize("bad_sender", [5, None, True, ["a"], {"id": "a"}])
def test_deserialize_rejects_a_text_field_that_is_not_text(bad_sender):
    with pytest.raises(ValueError):
        deserialize(changed(sender=bad_sender))


@pytest.mark.parametrize("bad_flag", [1, 0, "true", "false", None, "yes"])
def test_deserialize_rejects_a_yes_no_field_that_is_not_a_boolean(bad_flag):
    text = json.dumps(
        {"type": "RequestVoteResponse", "sender": "b", "receiver": "a", "term": 3, "vote_granted": bad_flag}
    )
    with pytest.raises(ValueError):
        deserialize(text)


def test_deserialize_checks_the_fields_of_every_message_type():
    for message in MESSAGES:
        fields = json.loads(serialize(message))
        for name in fields:
            if name == "type":
                continue
            broken = {key: value for key, value in fields.items() if key != name}
            with pytest.raises(ValueError):
                deserialize(json.dumps(broken))
            wrong_kind = {**fields, name: [fields[name]]}
            with pytest.raises(ValueError):
                deserialize(json.dumps(wrong_kind))


APPEND = {
    "type": "AppendEntries",
    "sender": "a",
    "receiver": "c",
    "term": 5,
    "prev_log_index": 3,
    "prev_log_term": 2,
    "entries": [{"term": 4, "command": "set x 1"}, {"term": 5, "command": "set y 2"}],
    "leader_commit": 2,
    "heartbeat_round": 0,
}


def with_entries(entries):
    return json.dumps({**APPEND, "entries": entries})


def test_deserialized_entries_are_a_tuple_of_log_entries():
    message = deserialize(json.dumps(APPEND))
    assert message.entries == (LogEntry(4, "set x 1"), LogEntry(5, "set y 2"))
    assert type(message.entries) is tuple
    assert all(type(entry) is LogEntry for entry in message.entries)


def test_deserialized_message_with_entries_is_hashable():
    assert hash(deserialize(json.dumps(APPEND))) == hash(deserialize(json.dumps(APPEND)))


def test_an_empty_list_of_entries_becomes_an_empty_tuple():
    assert deserialize(with_entries([])).entries == ()


@pytest.mark.parametrize("command", ["set x 1", "", None, 7, {"op": "set", "key": "x", "value": 1}])
def test_a_command_can_be_any_json_value(command):
    message = deserialize(with_entries([{"term": 4, "command": command}]))
    assert message.entries == (LogEntry(4, command),)


@pytest.mark.parametrize("entries", [None, "entries", "", 3, {"term": 4, "command": "x"}, {}, True])
def test_deserialize_rejects_entries_that_are_not_a_list(entries):
    with pytest.raises(ValueError):
        deserialize(with_entries(entries))


@pytest.mark.parametrize(
    "entry",
    [
        "set x 1",
        4,
        None,
        [4, "set x 1"],
        {},
        {"term": 4},
        {"command": "set x 1"},
        {"term": 4, "command": "set x 1", "index": 9},
        {"term": "4", "command": "set x 1"},
        {"term": 4.0, "command": "set x 1"},
        {"term": True, "command": "set x 1"},
        {"term": None, "command": "set x 1"},
    ],
)
def test_deserialize_rejects_a_malformed_entry(entry):
    with pytest.raises(ValueError):
        deserialize(with_entries([entry]))
    with pytest.raises(ValueError):
        deserialize(with_entries([{"term": 4, "command": "fine"}, entry]))


@pytest.mark.parametrize("match_index", ["3", 3.5, True, None, [3]])
def test_deserialize_rejects_a_match_index_that_is_not_a_whole_number(match_index):
    text = json.dumps(
        {
            "type": "AppendEntriesResponse",
            "sender": "c",
            "receiver": "a",
            "term": 5,
            "success": True,
            "match_index": match_index,
        }
    )
    with pytest.raises(ValueError):
        deserialize(text)


@pytest.mark.parametrize("leader_commit", ["2", 2.5, True, None, [2]])
def test_deserialize_rejects_a_leader_commit_that_is_not_a_whole_number(leader_commit):
    with pytest.raises(ValueError):
        deserialize(json.dumps({**APPEND, "leader_commit": leader_commit}))


def test_deserialize_rejects_append_entries_without_a_leader_commit():
    without = {name: value for name, value in APPEND.items() if name != "leader_commit"}
    with pytest.raises(ValueError):
        deserialize(json.dumps(without))


def test_deserialized_append_entries_keeps_its_leader_commit():
    assert deserialize(json.dumps(APPEND)).leader_commit == 2


def test_the_round_number_survives_the_trip_in_both_directions():
    request = AppendEntries(
        sender="a", receiver="c", term=5, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0, heartbeat_round=41
    )
    answer = AppendEntriesResponse(sender="c", receiver="a", term=5, success=True, match_index=0, heartbeat_round=41)
    assert json.loads(serialize(request))["heartbeat_round"] == 41
    assert json.loads(serialize(answer))["heartbeat_round"] == 41
    assert deserialize(serialize(request)) == request
    assert deserialize(serialize(answer)) == answer
    assert deserialize(serialize(request)).heartbeat_round == 41


@pytest.mark.parametrize("heartbeat_round", ["3", 3.5, True, None, [3]])
def test_deserialize_rejects_a_round_that_is_not_a_whole_number(heartbeat_round):
    with pytest.raises(ValueError):
        deserialize(json.dumps({**APPEND, "heartbeat_round": heartbeat_round}))


def test_deserialize_rejects_append_entries_without_a_round():
    without = {name: value for name, value in APPEND.items() if name != "heartbeat_round"}
    with pytest.raises(ValueError):
        deserialize(json.dumps(without))
