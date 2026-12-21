"""A node restored from saved state remembers its term, its vote and its log, and starts again as a follower."""

import random

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVote, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.persistence.base import SavedState

TIMEOUT = 10


def make_node(peers=("b", "c")):
    return RaftNode(
        Settings(
            node_id="a",
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=3,
        ),
        rng=random.Random(0),
    )


def entries(*terms):
    return tuple(LogEntry(term, f"cmd{position}") for position, term in enumerate(terms, start=1))


def restored(current_term=0, voted_for=None, terms=(), peers=("b", "c")):
    node = make_node(peers)
    node.restore(SavedState(current_term, voted_for, entries(*terms)))
    return node


def vote_request(sender, term, last_log_index=0, last_log_term=0):
    return RequestVote(
        sender=sender, receiver="a", term=term, last_log_index=last_log_index, last_log_term=last_log_term
    )


def run_until_election(node):
    for _ in range(3 * TIMEOUT):
        sent = node.tick()
        if sent:
            return sent
    raise AssertionError("the node never started an election")


def test_restoring_brings_back_the_term_the_vote_and_the_log():
    node = restored(5, "b", (1, 1, 4))
    assert node.current_term == 5
    assert node.voted_for == "b"
    assert node.log.entries_from(1) == list(entries(1, 1, 4))
    assert node.log.last_index == 3
    assert node.log.last_term == 4


def test_restoring_returns_nothing():
    assert make_node().restore(SavedState(1, None, ())) is None


def test_restoring_an_empty_state_gives_a_fresh_node():
    node = restored()
    assert (node.current_term, node.voted_for, node.log.last_index) == (0, None, 0)
    assert node.role == Role.FOLLOWER


def test_a_restored_term_without_a_vote_stays_without_a_vote():
    node = restored(7, None, (1, 2))
    assert node.current_term == 7
    assert node.voted_for is None


def test_a_restored_log_counts_as_saved():
    node = restored(3, None, (1, 2, 3))
    assert node.log.unsaved_from is None


def test_an_entry_added_after_restoring_is_the_only_unsaved_one():
    node = restored(3, None, (1, 2, 3))
    node.log.append(LogEntry(3, "new"))
    assert node.log.unsaved_from == 4


def test_a_restored_node_is_a_follower_that_knows_no_leader_and_no_commit_point():
    node = restored(5, "a", (1, 5, 5))
    assert node.role == Role.FOLLOWER
    assert node.leader_id is None
    assert node.commit_index == 0


def test_a_restored_node_does_not_act_at_once():
    node = restored(5, "a", (1, 5))
    assert node.tick() == []
    assert node.role == Role.FOLLOWER
    assert node.current_term == 5


def test_a_restored_node_refuses_a_second_candidate_in_the_term_it_voted_in():
    node = restored(4, "b")
    assert node.handle(vote_request("c", term=4)) == [
        RequestVoteResponse(sender="a", receiver="c", term=4, vote_granted=False)
    ]
    assert node.voted_for == "b"


def test_a_restored_node_repeats_its_vote_to_the_same_candidate():
    node = restored(4, "b")
    assert node.handle(vote_request("b", term=4)) == [
        RequestVoteResponse(sender="a", receiver="b", term=4, vote_granted=True)
    ]


def test_a_restored_node_that_had_not_voted_can_still_vote_in_that_term():
    node = restored(4, None)
    assert node.handle(vote_request("c", term=4)) == [
        RequestVoteResponse(sender="a", receiver="c", term=4, vote_granted=True)
    ]
    assert node.voted_for == "c"


def test_a_restored_node_votes_again_in_a_higher_term():
    node = restored(4, "b")
    assert node.handle(vote_request("c", term=5)) == [
        RequestVoteResponse(sender="a", receiver="c", term=5, vote_granted=True)
    ]
    assert (node.current_term, node.voted_for) == (5, "c")


def test_a_restored_node_refuses_requests_from_before_its_term():
    node = restored(4, None, (1, 2))
    assert node.handle(vote_request("b", term=3, last_log_index=9, last_log_term=3)) == [
        RequestVoteResponse(sender="a", receiver="b", term=4, vote_granted=False)
    ]
    stale = AppendEntries(
        sender="b", receiver="a", term=3, prev_log_index=2, prev_log_term=2, entries=(), leader_commit=0
    )
    assert node.handle(stale) == [
        AppendEntriesResponse(sender="a", receiver="b", term=4, success=False, match_index=0)
    ]


def test_a_node_restored_as_its_own_voter_does_not_become_leader_from_old_answers():
    node = restored(4, "a")
    assert node.handle(RequestVoteResponse(sender="b", receiver="a", term=4, vote_granted=True)) == []
    assert node.handle(RequestVoteResponse(sender="c", receiver="a", term=4, vote_granted=True)) == []
    assert node.role == Role.FOLLOWER


def test_a_node_restored_as_its_own_voter_gives_that_term_to_nobody_else():
    node = restored(4, "a")
    assert node.handle(vote_request("b", term=4))[0].vote_granted is False


def test_a_restored_node_judges_candidates_by_its_restored_log():
    node = restored(5, None, (1, 3, 3))
    assert node.handle(vote_request("b", term=6, last_log_index=5, last_log_term=2))[0].vote_granted is False
    assert node.handle(vote_request("b", term=7, last_log_index=2, last_log_term=3))[0].vote_granted is False
    assert node.handle(vote_request("b", term=8, last_log_index=3, last_log_term=3))[0].vote_granted is True


def test_the_next_election_continues_from_the_restored_term_and_log():
    node = restored(6, "b", (1, 4))
    sent = run_until_election(node)
    assert node.current_term == 7
    assert node.voted_for == "a"
    assert sorted(sent, key=lambda message: message.receiver) == [
        RequestVote(sender="a", receiver="b", term=7, last_log_index=2, last_log_term=4),
        RequestVote(sender="a", receiver="c", term=7, last_log_index=2, last_log_term=4),
    ]


def test_a_leader_accepts_the_restored_log_as_matching():
    node = restored(3, None, (1, 2, 3))
    heartbeat = AppendEntries(
        sender="b", receiver="a", term=3, prev_log_index=3, prev_log_term=3, entries=(), leader_commit=2
    )
    assert node.handle(heartbeat) == [
        AppendEntriesResponse(sender="a", receiver="b", term=3, success=True, match_index=3)
    ]
    assert node.commit_index == 2
    assert node.leader_id == "b"
    assert node.log.unsaved_from is None


def test_new_entries_are_added_after_the_restored_ones():
    node = restored(3, None, (1, 2))
    more = AppendEntries(
        sender="b",
        receiver="a",
        term=3,
        prev_log_index=2,
        prev_log_term=2,
        entries=(LogEntry(3, "x"), LogEntry(3, "y")),
        leader_commit=0,
    )
    assert node.handle(more)[0].match_index == 4
    assert node.log.entries_from(1) == list(entries(1, 2)) + [LogEntry(3, "x"), LogEntry(3, "y")]
    assert node.log.unsaved_from == 3


def test_a_restored_entry_that_conflicts_with_the_leader_is_replaced():
    node = restored(3, None, (1, 2, 2))
    fix = AppendEntries(
        sender="b",
        receiver="a",
        term=4,
        prev_log_index=1,
        prev_log_term=1,
        entries=(LogEntry(4, "x"),),
        leader_commit=0,
    )
    assert node.handle(fix)[0].success is True
    assert node.log.entries_from(1) == [entries(1)[0], LogEntry(4, "x")]
    assert node.log.unsaved_from == 2


def test_a_restored_node_that_wins_an_election_leads_with_its_restored_log():
    node = restored(2, None, (1, 2))
    run_until_election(node)
    first = node.handle(RequestVoteResponse(sender="b", receiver="a", term=3, vote_granted=True))
    assert node.role == Role.LEADER
    assert all(message.prev_log_index == 2 and message.prev_log_term == 2 for message in first)
    assert node.log.entry_at(3) == LogEntry(3, None)
    assert node.propose("new") == 4
    assert node.log.entry_at(4) == LogEntry(3, "new")
    assert node.log.unsaved_from == 3


def test_restoring_one_node_does_not_touch_another():
    first, second = make_node(), make_node()
    first.restore(SavedState(3, "b", entries(1, 3)))
    assert (second.current_term, second.voted_for, second.log.last_index) == (0, None, 0)


def test_changing_the_restored_log_leaves_the_saved_state_alone():
    state = SavedState(2, None, entries(1, 2))
    node = make_node()
    node.restore(state)
    node.log.truncate_from(1)
    node.log.append(LogEntry(2, "other"))
    assert state == SavedState(2, None, entries(1, 2))
