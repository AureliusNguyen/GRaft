"""A leader never puts more entries in one message than fit in its size limit, and a follower far behind still catches up."""

import random

import pytest

from graft.api import MAX_BODY_BYTES
from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.serialization import json_bytes
from graft.transport.grpc_protobuf.serde import to_envelope
from graft.transport.http_json.serde import serialize

LIMIT = 1000
DEFAULT_GRPC_LIMIT = 4 * 1024 * 1024


def size_of(entry):
    return len(json_bytes({"term": entry.term, "command": entry.command}))


def total_size(entries):
    return sum(size_of(entry) for entry in entries)


def make_node(node_id="a", **settings):
    peers = [other for other in "abc" if other != node_id]
    return RaftNode(Settings(node_id, peers, election_timeout=10, heartbeat_interval=1, **settings), random.Random(0))


def make_leader(commands, **settings):
    node = make_node(**settings)
    node.start_election()
    for peer in node.peers:
        node.handle(RequestVoteResponse(peer, "a", node.current_term, True))
    assert node.role == Role.LEADER
    for command in commands:
        node.log.append(LogEntry(node.current_term, command))
    return node


def message_to(node, peer):
    [message] = [message for message in node.send_heartbeat() if message.receiver == peer]
    assert isinstance(message, AppendEntries)
    return message


def text(length):
    return {"v": "x" * length}


def command_of_size(size):
    return text(size - size_of(LogEntry(1, text(0))))


def catch_up(leader, follower):
    messages = []
    while follower.log.last_index < leader.log.last_index:
        message = message_to(leader, follower.node_id)
        messages.append(message)
        for reply in follower.handle(message):
            leader.handle(reply)
        assert len(messages) <= 2 * leader.log.last_index, "the follower does not catch up"
    return messages


def test_entries_that_fit_together_travel_together():
    leader = make_leader([text(10)] * 5, max_entries_bytes=LIMIT)
    assert message_to(leader, "b").entries == tuple(leader.log.entries_from(1))


def test_a_message_stops_before_the_entry_that_no_longer_fits():
    leader = make_leader([text(400)] * 6, max_entries_bytes=LIMIT)
    entries = message_to(leader, "b").entries
    assert entries == tuple(leader.log.entries_from(1)[:3])


@pytest.mark.parametrize("extra, count", [(-1, 3), (0, 3), (1, 2)])
def test_the_limit_itself_still_fits(extra, count):
    first = size_of(LogEntry(1, None))
    commands = [command_of_size(500), command_of_size(LIMIT - 500 - first + extra), text(1)]
    leader = make_leader(commands, max_entries_bytes=LIMIT)
    assert len(message_to(leader, "b").entries) == count


def test_an_entry_larger_than_the_limit_travels_alone():
    leader = make_leader([text(5 * LIMIT), text(1)], max_entries_bytes=LIMIT)
    follower = make_node("b")
    assert [len(message.entries) for message in catch_up(leader, follower)] == [1, 1, 1]


def test_an_entry_after_one_that_does_not_fit_never_overtakes_it():
    leader = make_leader([text(900), text(900), text(1)], max_entries_bytes=LIMIT)
    message = message_to(leader, "b")
    assert message.entries == tuple(leader.log.entries_from(1)[:len(message.entries)])
    assert len(message.entries) == 2


@pytest.mark.parametrize("seed", range(20))
def test_a_follower_far_behind_gets_every_entry_in_order_and_no_message_is_too_large(seed):
    rng = random.Random(seed)
    leader = make_leader([text(rng.choice([1, 50, 300, 990, 2000])) for _ in range(60)], max_entries_bytes=LIMIT)
    follower = make_node("b")
    for message in catch_up(leader, follower):
        assert len(message.entries) == 1 or total_size(message.entries) <= LIMIT
        after = message.prev_log_index + len(message.entries) + 1
        if after <= leader.log.last_index:
            assert total_size(message.entries) + size_of(leader.log.entry_at(after)) > LIMIT
    assert follower.log.entries == leader.log.entries


def test_each_follower_gets_what_it_misses():
    leader = make_leader([text(400)] * 6, max_entries_bytes=LIMIT)
    leader.handle(AppendEntriesResponse("b", "a", leader.current_term, True, 5))
    ahead, behind = message_to(leader, "b"), message_to(leader, "c")
    assert (ahead.prev_log_index, len(ahead.entries)) == (5, 2)
    assert (behind.prev_log_index, len(behind.entries)) == (0, 3)


def test_the_answer_to_a_refusal_keeps_the_limit_too():
    leader = make_leader([text(400)] * 6, max_entries_bytes=LIMIT)
    leader.next_index["b"] = 3
    [again] = leader.handle(AppendEntriesResponse("b", "a", leader.current_term, False, 0))
    assert again.prev_log_index == 1
    assert len(again.entries) == 2


def test_a_write_commits_although_a_message_carries_only_part_of_the_log():
    leader = make_leader([text(400)] * 6, max_entries_bytes=LIMIT)
    follower = make_node("b")
    catch_up(leader, follower)
    assert leader.commit_index == leader.log.last_index


@pytest.mark.parametrize("command", [
    {"op": "set", "key": "x", "value": "x" * (MAX_BODY_BYTES - 100)},
    {"op": "set", "key": "x", "value": "\u00e9" * (MAX_BODY_BYTES // 2 - 100)},
    {"op": "set", "key": "x", "value": [1] * (MAX_BODY_BYTES // 2 - 100)},
])
def test_by_default_the_largest_writes_fit_in_one_grpc_message(command):
    message = message_to(make_leader([command] * 5), "b")
    assert to_envelope(message).ByteSize() < DEFAULT_GRPC_LIMIT


def test_by_default_many_tiny_entries_fit_in_one_message():
    message = message_to(make_leader([None] * 100_000), "b")
    assert len(message.entries) < 100_000
    assert to_envelope(message).ByteSize() < DEFAULT_GRPC_LIMIT
    assert len(serialize(message)) < DEFAULT_GRPC_LIMIT
