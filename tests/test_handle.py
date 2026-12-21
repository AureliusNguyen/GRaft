"""handle() routes each kind of message to its handler and rejects anything that is not a message."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import (
    AppendEntries,
    AppendEntriesResponse,
    RequestVote,
    RequestVoteResponse,
)
from graft.raft.node import RaftNode, Role, Settings

TIMEOUT = 10
HEARTBEAT = 3


def make_node(peers=("b", "c")):
    return RaftNode(
        Settings(
            node_id="a",
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
        ),
        rng=random.Random(0),
    )


def make_candidate(peers=("b", "c")):
    node = make_node(peers)
    for _ in range(2 * TIMEOUT):
        if node.role != Role.CANDIDATE:
            node.tick()
    assert node.role == Role.CANDIDATE
    return node


def make_leader():
    node = make_candidate()
    node.handle_request_vote_response(
        RequestVoteResponse(sender="b", receiver="a", term=1, vote_granted=True)
    )
    assert node.role == Role.LEADER
    return node


def state_of(node):
    return (node.role, node.current_term, node.voted_for, node.log.last_index)


CASES = [
    (make_node, RequestVote(sender="b", receiver="a", term=1, last_log_index=0, last_log_term=0), "handle_request_vote"),
    (make_node, RequestVote(sender="b", receiver="a", term=0, last_log_index=0, last_log_term=0), "handle_request_vote"),
    (make_candidate, RequestVoteResponse(sender="b", receiver="a", term=1, vote_granted=True), "handle_request_vote_response"),
    (make_candidate, RequestVoteResponse(sender="b", receiver="a", term=5, vote_granted=False), "handle_request_vote_response"),
    (make_node, AppendEntries(sender="b", receiver="a", term=2, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0), "handle_append_entries"),
    (make_candidate, AppendEntries(sender="b", receiver="a", term=0, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0), "handle_append_entries"),
    (make_leader, AppendEntriesResponse(sender="b", receiver="a", term=1, success=True, match_index=0), "handle_append_entries_response"),
    (make_leader, AppendEntriesResponse(sender="b", receiver="a", term=9, success=False, match_index=0), "handle_append_entries_response"),
]


@pytest.mark.parametrize("make, message, handler_name", CASES)
def test_handle_does_exactly_what_the_specific_handler_does(make, message, handler_name):
    through_handle, direct = make(), make()
    assert through_handle.handle(message) == getattr(direct, handler_name)(message)
    assert state_of(through_handle) == state_of(direct)


def test_handle_returns_the_vote_response():
    node = make_node()
    request = RequestVote(sender="b", receiver="a", term=1, last_log_index=0, last_log_term=0)
    assert node.handle(request) == [
        RequestVoteResponse(sender="a", receiver="b", term=1, vote_granted=True)
    ]


def test_handle_returns_the_heartbeats_of_a_new_leader():
    node = make_candidate()
    vote = RequestVoteResponse(sender="b", receiver="a", term=1, vote_granted=True)
    sent = node.handle(vote)
    assert node.role == Role.LEADER
    assert sorted(message.receiver for message in sent) == ["b", "c"]
    assert all(isinstance(message, AppendEntries) for message in sent)


def test_handle_returns_the_heartbeat_response():
    node = make_node()
    assert node.handle(AppendEntries(sender="b", receiver="a", term=1, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0)) == [
        AppendEntriesResponse(sender="a", receiver="b", term=1, success=True, match_index=0)
    ]


def test_handle_lets_a_leader_step_down_on_a_response():
    node = make_leader()
    response = AppendEntriesResponse(sender="b", receiver="a", term=4, success=False, match_index=0)
    assert node.handle(response) == []
    assert node.role == Role.FOLLOWER
    assert node.current_term == 4


@pytest.mark.parametrize("not_a_message", ["hello", 42, None, LogEntry(1, "cmd"), {"term": 1}])
def test_handle_rejects_anything_that_is_not_a_known_message(not_a_message):
    node = make_node()
    with pytest.raises(TypeError):
        node.handle(not_a_message)
    assert state_of(node) == (Role.FOLLOWER, 0, None, 0)
