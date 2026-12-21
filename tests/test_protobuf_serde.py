"""Raft messages survive the trip into a protobuf envelope and back, and an envelope that holds no message is refused."""

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVote, RequestVoteResponse
from graft.transport.grpc_protobuf import raft_pb2
from graft.transport.grpc_protobuf.serde import from_envelope, to_envelope

MESSAGES = [
    RequestVote(sender="a", receiver="b", term=3, last_log_index=7, last_log_term=2),
    RequestVote(sender="node-1", receiver="node-2", term=0, last_log_index=0, last_log_term=0),
    RequestVoteResponse(sender="b", receiver="a", term=3, vote_granted=True),
    RequestVoteResponse(sender="b", receiver="a", term=4, vote_granted=False),
    AppendEntries(sender="a", receiver="c", term=5, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0),
    AppendEntries(
        sender="a",
        receiver="c",
        term=5,
        prev_log_index=4,
        prev_log_term=3,
        entries=(LogEntry(4, {"op": "set", "key": "x", "value": [1, {"deep": None}]}), LogEntry(5, None)),
        leader_commit=4,
        heartbeat_round=12,
    ),
    AppendEntriesResponse(sender="c", receiver="a", term=5, success=True, match_index=6, heartbeat_round=12),
    AppendEntriesResponse(sender="c", receiver="a", term=6, success=False, match_index=0),
]


@pytest.mark.parametrize("message", MESSAGES)
def test_a_message_comes_back_equal_after_the_round_trip(message):
    envelope = to_envelope(message)
    assert isinstance(envelope, raft_pb2.Envelope)
    assert from_envelope(envelope) == message
    assert type(from_envelope(envelope)) is type(message)


@pytest.mark.parametrize("message", MESSAGES)
def test_a_message_survives_being_turned_into_bytes(message):
    wire = to_envelope(message).SerializeToString()
    assert isinstance(wire, bytes)
    assert from_envelope(raft_pb2.Envelope.FromString(wire)) == message


@pytest.mark.parametrize(
    "message, field",
    [
        (MESSAGES[0], "request_vote"),
        (MESSAGES[2], "request_vote_response"),
        (MESSAGES[4], "append_entries"),
        (MESSAGES[6], "append_entries_response"),
    ],
)
def test_each_kind_of_message_travels_in_its_own_slot_of_the_envelope(message, field):
    assert to_envelope(message).WhichOneof("message") == field


def test_the_fields_can_be_read_from_the_envelope_directly():
    envelope = to_envelope(MESSAGES[5])
    inner = envelope.append_entries
    assert (inner.sender, inner.receiver, inner.term) == ("a", "c", 5)
    assert (inner.prev_log_index, inner.prev_log_term, inner.leader_commit, inner.heartbeat_round) == (4, 3, 4, 12)
    assert [entry.term for entry in inner.entries] == [4, 5]


@pytest.mark.parametrize(
    "command",
    [None, "text", "", 7, 0, 2.5, True, False, [1, "two", None], {}, {"op": "set", "key": "k", "value": {"a": [1]}}],
)
def test_a_command_can_be_any_json_value(command):
    message = AppendEntries(
        sender="a", receiver="b", term=1, prev_log_index=0, prev_log_term=0, entries=(LogEntry(1, command),), leader_commit=0
    )
    [entry] = from_envelope(to_envelope(message)).entries
    assert entry == LogEntry(1, command)
    assert type(entry.command) is type(command)


def test_entries_come_back_as_a_tuple_of_log_entries_in_order():
    entries = tuple(LogEntry(1 + position // 3, f"cmd{position}") for position in range(10))
    message = AppendEntries(
        sender="a", receiver="b", term=9, prev_log_index=0, prev_log_term=0, entries=entries, leader_commit=0
    )
    result = from_envelope(to_envelope(message))
    assert type(result.entries) is tuple
    assert result.entries == entries
    assert hash(result) == hash(message)


def test_large_numbers_are_kept_exactly():
    message = AppendEntriesResponse(
        sender="a", receiver="b", term=2**40, success=True, match_index=2**50 + 1, heartbeat_round=2**33
    )
    assert from_envelope(to_envelope(message)) == message


def test_an_envelope_that_holds_no_message_is_refused():
    with pytest.raises(ValueError):
        from_envelope(raft_pb2.Envelope())


def test_an_entry_whose_command_is_not_json_is_refused():
    envelope = to_envelope(MESSAGES[4])
    envelope.append_entries.entries.add(term=5, command="{not json")
    with pytest.raises(ValueError):
        from_envelope(envelope)


@pytest.mark.parametrize("not_a_message", [None, "text", 5, {"sender": "a"}, LogEntry(1, "x")])
def test_only_raft_messages_can_be_put_into_an_envelope(not_a_message):
    with pytest.raises(TypeError):
        to_envelope(not_a_message)
