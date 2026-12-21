"""A new leader adds one empty entry of its own term, and committing it commits everything before it."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.persistence.base import SavedState

TIMEOUT = 10
HEARTBEAT = 3
FIVE = ("b", "c", "d", "e")


def make_node(peers=("b", "c"), log_terms=(), current_term=0):
    node = RaftNode(
        Settings(
            node_id="a",
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
        ),
        rng=random.Random(0),
    )
    old = tuple(LogEntry(term, f"old{position}") for position, term in enumerate(log_terms, start=1))
    node.restore(SavedState(max(current_term, *log_terms, 0), None, old))
    return node


def start_election(node):
    for _ in range(3 * TIMEOUT):
        sent = node.tick()
        if sent or node.role != Role.FOLLOWER:
            return sent
    pytest.fail("the node never started an election")


def grant(node, sender):
    return node.handle(
        RequestVoteResponse(sender=sender, receiver="a", term=node.current_term, vote_granted=True)
    )


def elect(node):
    start_election(node)
    sent = []
    for peer in node.peers:
        if node.role != Role.LEADER:
            sent = grant(node, peer)
    assert node.role == Role.LEADER
    return sent


def confirm(node, sender, match_index):
    return node.handle(
        AppendEntriesResponse(
            sender=sender, receiver="a", term=node.current_term, success=True, match_index=match_index
        )
    )


def test_a_new_leader_with_an_empty_log_holds_exactly_one_empty_entry():
    node = make_node()
    elect(node)
    assert node.log.entries_from(1) == [LogEntry(1, None)]


def test_the_empty_entry_comes_after_everything_the_leader_already_held():
    node = make_node(log_terms=(1, 1, 3))
    old = node.log.entries_from(1)
    elect(node)
    assert node.log.entries_from(1) == old + [LogEntry(4, None)]


def test_the_empty_entry_carries_the_new_term_not_the_term_of_the_last_entry():
    node = make_node(log_terms=(1, 2), current_term=7)
    elect(node)
    assert node.current_term == 8
    assert node.log.entry_at(3) == LogEntry(8, None)


def test_the_first_messages_of_a_new_leader_carry_the_empty_entry():
    node = make_node(log_terms=(1, 1, 3))
    sent = elect(node)
    assert sorted(sent, key=lambda message: message.receiver) == [
        AppendEntries(
            sender="a",
            receiver=peer,
            term=4,
            prev_log_index=3,
            prev_log_term=3,
            entries=(LogEntry(4, None),),
            leader_commit=0,
        )
        for peer in ("b", "c")
    ]


def test_the_first_messages_of_a_leader_with_an_empty_log_start_from_nothing():
    node = make_node()
    sent = elect(node)
    assert all(message.prev_log_index == 0 and message.prev_log_term == 0 for message in sent)
    assert all(message.entries == (LogEntry(1, None),) for message in sent)
    assert len(sent) == 2


def test_followers_are_expected_to_need_the_empty_entry():
    node = make_node(log_terms=(1, 2))
    elect(node)
    assert node.next_index == {"b": 3, "c": 3}
    assert node.match_index == {"b": 0, "c": 0}


def test_the_empty_entry_is_unsaved_until_the_server_saves_it():
    node = make_node(log_terms=(1, 2))
    assert node.log.unsaved_from is None
    elect(node)
    assert node.log.unsaved_from == 3


def test_a_candidate_without_a_majority_adds_nothing():
    node = make_node(peers=FIVE, log_terms=(1,))
    start_election(node)
    grant(node, "b")
    assert node.role == Role.CANDIDATE
    assert node.log.last_index == 1


def test_a_follower_never_adds_an_empty_entry_by_itself():
    node = make_node(log_terms=(1, 1))
    for _ in range(TIMEOUT - 1):
        node.tick()
    assert node.role == Role.FOLLOWER
    assert node.log.last_index == 2


def test_votes_that_arrive_after_winning_add_no_second_empty_entry():
    node = make_node(peers=FIVE)
    start_election(node)
    for peer in FIVE:
        grant(node, peer)
        grant(node, peer)
    assert node.role == Role.LEADER
    assert node.log.entries_from(1) == [LogEntry(1, None)]


def test_heartbeats_add_no_further_empty_entries():
    node = make_node()
    elect(node)
    for _ in range(10 * HEARTBEAT):
        node.tick()
    assert node.log.entries_from(1) == [LogEntry(1, None)]


def test_a_node_that_wins_again_in_a_later_term_adds_another_empty_entry():
    node = make_node()
    elect(node)
    node.handle(
        AppendEntries(
            sender="b", receiver="a", term=2, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0
        )
    )
    assert node.role == Role.FOLLOWER
    elect(node)
    assert node.current_term == 3
    assert node.log.entries_from(1) == [LogEntry(1, None), LogEntry(3, None)]


def test_the_empty_entry_is_not_committed_before_a_majority_holds_it():
    node = make_node()
    elect(node)
    assert node.commit_index == 0
    for _ in range(5 * HEARTBEAT):
        node.tick()
    assert node.commit_index == 0


def test_the_empty_entry_is_committed_once_one_of_two_followers_confirms_it():
    node = make_node()
    elect(node)
    confirm(node, "b", 1)
    assert node.commit_index == 1


def test_in_a_cluster_of_five_the_empty_entry_needs_two_followers():
    node = make_node(peers=FIVE)
    elect(node)
    confirm(node, "b", 1)
    assert node.commit_index == 0
    confirm(node, "c", 1)
    assert node.commit_index == 1


def test_older_entries_alone_are_still_not_committed_by_a_new_leader():
    node = make_node(log_terms=(1, 1, 2))
    elect(node)
    confirm(node, "b", 3)
    confirm(node, "c", 3)
    assert node.commit_index == 0


def test_committing_the_empty_entry_commits_every_older_entry_with_it():
    node = make_node(log_terms=(1, 1, 2))
    elect(node)
    confirm(node, "b", 3)
    assert node.commit_index == 0
    confirm(node, "b", 4)
    assert node.commit_index == 4


def test_a_leader_tells_followers_the_new_commit_point_on_the_next_heartbeat():
    node = make_node(log_terms=(1, 2))
    elect(node)
    confirm(node, "b", 3)
    sent = []
    for _ in range(HEARTBEAT):
        sent += node.tick()
    assert {message.leader_commit for message in sent} == {3}
    to_b = next(message for message in sent if message.receiver == "b")
    assert to_b.entries == () and to_b.prev_log_index == 3 and to_b.prev_log_term == node.current_term


def test_a_node_alone_commits_its_empty_entry_at_once():
    node = make_node(peers=())
    start_election(node)
    assert node.role == Role.LEADER
    assert node.log.entries_from(1) == [LogEntry(1, None)]
    assert node.commit_index == 1


def test_a_node_alone_commits_its_whole_restored_log_by_becoming_leader():
    node = make_node(peers=(), log_terms=(1, 1, 4, 4))
    assert node.commit_index == 0
    start_election(node)
    assert node.log.last_index == 5
    assert node.commit_index == 5


def test_the_first_command_of_a_new_leader_lands_after_its_empty_entry():
    node = make_node(log_terms=(1, 1))
    elect(node)
    assert node.propose("first") == 4
    assert node.current_term == 2
    assert node.log.entries_from(3) == [LogEntry(2, None), LogEntry(2, "first")]


def test_a_follower_stores_and_confirms_the_empty_entry_like_any_other():
    follower = make_node(log_terms=(1, 1))
    answer = follower.handle(
        AppendEntries(
            sender="b",
            receiver="a",
            term=5,
            prev_log_index=2,
            prev_log_term=1,
            entries=(LogEntry(5, None),),
            leader_commit=0,
        )
    )
    assert answer == [AppendEntriesResponse(sender="a", receiver="b", term=5, success=True, match_index=3)]
    assert follower.log.entry_at(3) == LogEntry(5, None)
    assert follower.commit_index == 0


def test_a_follower_learns_from_the_leader_that_the_old_entries_are_committed():
    follower = make_node(log_terms=(1, 1))
    follower.handle(
        AppendEntries(
            sender="b",
            receiver="a",
            term=5,
            prev_log_index=2,
            prev_log_term=1,
            entries=(LogEntry(5, None),),
            leader_commit=0,
        )
    )
    follower.handle(
        AppendEntries(
            sender="b", receiver="a", term=5, prev_log_index=3, prev_log_term=5, entries=(), leader_commit=3
        )
    )
    assert follower.commit_index == 3
