"""With PreVote a node asks whether it could win before it raises its term, so a node that was cut off cannot disturb a working leader."""

import random
from dataclasses import FrozenInstanceError

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import (
    AppendEntries,
    PreVote,
    PreVoteResponse,
    RequestVote,
    RequestVoteResponse,
)
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.persistence.base import SavedState

TIMEOUT = 10
HEARTBEAT = 3
THREE = ("b", "c")
FIVE = ("b", "c", "d", "e")


def make_node(peers=THREE, node_id="a", **options):
    return RaftNode(
        Settings(
            node_id=node_id,
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
            **options,
        ),
        rng=random.Random(0),
    )


def restored(term=0, voted_for=None, terms=(), peers=THREE, **options):
    node = make_node(peers, **options)
    node.restore(SavedState(term, voted_for, tuple(LogEntry(entry_term, f"cmd{position}") for position, entry_term in enumerate(terms, 1))))
    return node


def run_out_the_timer(node):
    for _ in range(2 * TIMEOUT + 1):
        sent = node.tick()
        if sent:
            return sent
    return []


def pre_candidate(term=0, terms=(), peers=THREE):
    node = restored(term=term, terms=terms, peers=peers, pre_vote=True)
    run_out_the_timer(node)
    assert node.role == Role.PRE_CANDIDATE
    return node


def grant(node, sender="b", term=None):
    term = node.current_term + 1 if term is None else term
    return node.handle(PreVoteResponse(sender=sender, receiver="a", term=term, vote_granted=True))


def refuse(node, sender="b", term=None):
    term = node.current_term if term is None else term
    return node.handle(PreVoteResponse(sender=sender, receiver="a", term=term, vote_granted=False))


def ask(node, sender="b", term=None, last_log_index=0, last_log_term=0):
    term = node.current_term + 1 if term is None else term
    [reply] = node.handle(
        PreVote(sender=sender, receiver="a", term=term, last_log_index=last_log_index, last_log_term=last_log_term)
    )
    return reply


def follow_a_leader(node, leader="c"):
    node.handle(
        AppendEntries(
            sender=leader,
            receiver="a",
            term=node.current_term,
            prev_log_index=node.log.last_index,
            prev_log_term=node.log.last_term,
            entries=(),
            leader_commit=0,
        )
    )
    assert node.leader_id == leader


def state(node):
    return (node.role, node.current_term, node.voted_for, node.leader_id, node.ticks_remaining, node.log.last_index)


def test_the_two_messages_name_their_parts():
    asked = PreVote(sender="a", receiver="b", term=4, last_log_index=7, last_log_term=3)
    assert (asked.sender, asked.receiver, asked.term, asked.last_log_index, asked.last_log_term) == ("a", "b", 4, 7, 3)
    answered = PreVoteResponse(sender="b", receiver="a", term=4, vote_granted=True)
    assert (answered.sender, answered.receiver, answered.term, answered.vote_granted) == ("b", "a", 4, True)
    assert asked == PreVote("a", "b", 4, 7, 3) and answered == PreVoteResponse("b", "a", 4, True)
    assert asked != RequestVote("a", "b", 4, 7, 3) and answered != RequestVoteResponse("b", "a", 4, True)
    with pytest.raises(FrozenInstanceError):
        asked.term = 5
    with pytest.raises(FrozenInstanceError):
        answered.vote_granted = False


def test_a_node_does_not_use_pre_vote_unless_told_to():
    node = make_node()
    assert node.pre_vote is False
    sent = run_out_the_timer(node)
    assert node.role == Role.CANDIDATE
    assert node.current_term == 1
    assert all(isinstance(message, RequestVote) for message in sent) and len(sent) == 2


def test_with_pre_vote_a_node_whose_timer_runs_out_asks_first_and_keeps_its_term():
    node = restored(term=3, voted_for="b", terms=(1, 2, 2), pre_vote=True)
    assert node.pre_vote is True
    sent = run_out_the_timer(node)
    assert node.role == Role.PRE_CANDIDATE
    assert (node.current_term, node.voted_for) == (3, "b")
    assert sorted(sent, key=lambda message: message.receiver) == [
        PreVote(sender="a", receiver="b", term=4, last_log_index=3, last_log_term=2),
        PreVote(sender="a", receiver="c", term=4, last_log_index=3, last_log_term=2),
    ]


def test_a_node_that_starts_asking_no_longer_names_a_leader():
    node = restored(term=1, pre_vote=True)
    follow_a_leader(node)
    run_out_the_timer(node)
    assert node.role == Role.PRE_CANDIDATE
    assert node.leader_id is None


def test_asking_again_and_again_never_raises_the_term():
    node = pre_candidate(term=3)
    for _ in range(10):
        sent = run_out_the_timer(node)
        assert node.role == Role.PRE_CANDIDATE
        assert node.current_term == 3
        assert all(isinstance(message, PreVote) and message.term == 4 for message in sent) and len(sent) == 2


def test_a_majority_of_grants_starts_the_real_election():
    node = pre_candidate(term=3, terms=(1, 2))
    sent = grant(node)
    assert node.role == Role.CANDIDATE
    assert (node.current_term, node.voted_for) == (4, "a")
    assert sorted(sent, key=lambda message: message.receiver) == [
        RequestVote(sender="a", receiver="b", term=4, last_log_index=2, last_log_term=2),
        RequestVote(sender="a", receiver="c", term=4, last_log_index=2, last_log_term=2),
    ]


def test_the_real_election_is_then_won_as_usual():
    node = pre_candidate(term=3)
    grant(node)
    node.handle(RequestVoteResponse(sender="c", receiver="a", term=4, vote_granted=True))
    assert node.role == Role.LEADER
    assert node.current_term == 4


def test_in_a_cluster_of_five_one_grant_is_not_enough_and_two_are():
    node = pre_candidate(peers=FIVE)
    assert grant(node, "b") == []
    assert node.role == Role.PRE_CANDIDATE and node.current_term == 0
    sent = grant(node, "c")
    assert node.role == Role.CANDIDATE and node.current_term == 1
    assert len(sent) == 4


def test_the_same_grant_twice_counts_once():
    node = pre_candidate(peers=FIVE)
    grant(node, "b")
    assert grant(node, "b") == []
    assert node.role == Role.PRE_CANDIDATE and node.current_term == 0


def test_grants_from_an_earlier_round_of_the_same_term_still_count():
    node = pre_candidate(peers=FIVE)
    grant(node, "b")
    run_out_the_timer(node)
    assert grant(node, "c") == []
    assert node.role == Role.PRE_CANDIDATE


def test_a_new_round_starts_counting_from_the_node_itself():
    node = pre_candidate(peers=FIVE)
    grant(node, "b")
    run_out_the_timer(node)
    assert node.pre_votes_received == {"a"}


@pytest.mark.parametrize("term", [0, 3, 5, 9])
def test_a_grant_for_another_term_is_ignored(term):
    node = pre_candidate(term=3)
    assert grant(node, term=term) == []
    assert (node.role, node.current_term) == (Role.PRE_CANDIDATE, 3)


def test_a_refusal_changes_nothing():
    node = pre_candidate(term=3)
    assert refuse(node) == []
    assert refuse(node, "c") == []
    assert (node.role, node.current_term, node.voted_for) == (Role.PRE_CANDIDATE, 3, None)


def test_a_refusal_from_a_newer_term_makes_the_node_catch_up_and_follow():
    node = pre_candidate(term=3)
    assert refuse(node, term=7) == []
    assert (node.role, node.current_term, node.voted_for) == (Role.FOLLOWER, 7, None)
    sent = run_out_the_timer(node)
    assert all(message.term == 8 for message in sent)


def test_a_grant_never_changes_the_term_of_a_node_that_is_not_asking():
    node = restored(term=3, pre_vote=True)
    assert grant(node, term=9) == []
    assert (node.role, node.current_term) == (Role.FOLLOWER, 3)


def test_a_grant_is_ignored_by_a_candidate_and_by_a_leader():
    node = pre_candidate(term=3)
    grant(node)
    assert node.role == Role.CANDIDATE
    assert grant(node, "c", term=5) == []
    assert (node.role, node.current_term) == (Role.CANDIDATE, 4)
    node.handle(RequestVoteResponse(sender="c", receiver="a", term=4, vote_granted=True))
    assert grant(node, "c", term=5) == []
    assert (node.role, node.current_term) == (Role.LEADER, 4)


def test_a_candidate_whose_election_times_out_asks_again_before_raising_its_term_again():
    node = pre_candidate(term=3)
    grant(node)
    assert (node.role, node.current_term) == (Role.CANDIDATE, 4)
    sent = run_out_the_timer(node)
    assert (node.role, node.current_term) == (Role.PRE_CANDIDATE, 4)
    assert all(isinstance(message, PreVote) and message.term == 5 for message in sent) and len(sent) == 2


def test_a_node_that_is_alone_in_its_cluster_becomes_leader_at_once():
    node = make_node(peers=(), pre_vote=True)
    run_out_the_timer(node)
    assert (node.role, node.current_term) == (Role.LEADER, 1)


def test_a_node_that_is_asking_follows_a_leader_that_shows_up():
    node = pre_candidate(term=3)
    follow_a_leader(node)
    assert (node.role, node.current_term, node.leader_id) == (Role.FOLLOWER, 3, "c")
    assert grant(node) == []
    assert node.role == Role.FOLLOWER


def test_a_node_that_is_asking_still_votes_in_a_real_election():
    node = pre_candidate(term=3)
    [reply] = node.handle(RequestVote(sender="c", receiver="a", term=4, last_log_index=0, last_log_term=0))
    assert reply.vote_granted is True
    assert (node.role, node.current_term, node.voted_for) == (Role.FOLLOWER, 4, "c")


@pytest.mark.parametrize("options", [{}, {"pre_vote": True}])
def test_a_node_with_no_leader_grants_and_changes_nothing_about_itself(options):
    node = restored(term=3, voted_for="c", terms=(1, 2), **options)
    for _ in range(4):
        node.tick()
    before = state(node)
    reply = ask(node, last_log_index=2, last_log_term=2)
    assert reply == PreVoteResponse(sender="a", receiver="b", term=4, vote_granted=True)
    assert state(node) == before


def test_a_grant_is_not_a_vote_so_several_nodes_can_get_one():
    node = restored(term=3)
    assert ask(node, "b").vote_granted is True
    assert ask(node, "c").vote_granted is True
    assert ask(node, "b").vote_granted is True
    assert node.voted_for is None
    [vote] = node.handle(RequestVote(sender="c", receiver="a", term=4, last_log_index=0, last_log_term=0))
    assert vote.vote_granted is True


def test_a_node_that_already_voted_in_its_term_still_grants_for_the_next_term():
    node = restored(term=3, voted_for="c")
    assert ask(node, "b", term=4).vote_granted is True


def test_a_grant_can_be_for_a_term_far_ahead_and_still_changes_nothing():
    node = restored(term=3)
    before = state(node)
    assert ask(node, term=40) == PreVoteResponse(sender="a", receiver="b", term=40, vote_granted=True)
    assert state(node) == before


def test_a_follower_that_hears_its_leader_refuses():
    node = restored(term=3)
    follow_a_leader(node)
    before = state(node)
    assert ask(node, "b", term=40) == PreVoteResponse(sender="a", receiver="b", term=3, vote_granted=False)
    assert state(node) == before


def test_a_leader_refuses_and_stays_leader_in_its_term():
    node = restored(term=3)
    run_out_the_timer(node)
    node.handle(RequestVoteResponse(sender="c", receiver="a", term=4, vote_granted=True))
    assert node.role == Role.LEADER
    before = state(node)
    assert ask(node, "b", term=40) == PreVoteResponse(sender="a", receiver="b", term=4, vote_granted=False)
    assert state(node) == before


def test_a_follower_grants_again_once_it_stopped_hearing_its_leader():
    node = restored(term=3, pre_vote=True)
    follow_a_leader(node)
    assert ask(node, "b").vote_granted is False
    run_out_the_timer(node)
    assert ask(node, "b").vote_granted is True


@pytest.mark.parametrize("term", [3, 2, 0])
def test_a_request_for_a_term_the_node_already_reached_is_refused_with_its_own_term(term):
    node = restored(term=3)
    before = state(node)
    assert ask(node, term=term) == PreVoteResponse(sender="a", receiver="b", term=3, vote_granted=False)
    assert state(node) == before


@pytest.mark.parametrize(
    "last_log_index, last_log_term, granted",
    [(3, 2, True), (4, 2, True), (1, 3, True), (2, 2, False), (9, 1, False), (0, 0, False)],
)
def test_a_grant_needs_a_log_at_least_as_up_to_date(last_log_index, last_log_term, granted):
    node = restored(term=3, terms=(1, 2, 2))
    reply = ask(node, last_log_index=last_log_index, last_log_term=last_log_term)
    assert reply.vote_granted is granted
    assert reply.term == (4 if granted else 3)


@pytest.mark.parametrize("sender, receiver", [("b", "z"), ("z", "a"), ("a", "a")])
def test_pre_vote_messages_that_are_not_for_this_node_or_not_from_a_peer_are_ignored(sender, receiver):
    node = pre_candidate(term=3)
    assert node.handle(PreVote(sender=sender, receiver=receiver, term=9, last_log_index=0, last_log_term=0)) == []
    assert node.handle(PreVoteResponse(sender=sender, receiver=receiver, term=4, vote_granted=True)) == []
    assert node.handle(PreVoteResponse(sender=sender, receiver=receiver, term=9, vote_granted=False)) == []
    assert (node.role, node.current_term) == (Role.PRE_CANDIDATE, 3)


def test_two_nodes_that_ask_at_the_same_time_can_both_be_granted_and_one_wins():
    first, second = pre_candidate(term=3), restored(term=3, pre_vote=True)
    reply = ask(first, "b")
    assert reply.vote_granted is True
    sent = grant(first, "b")
    assert first.role == Role.CANDIDATE
    [vote] = second.handle(RequestVote(sender="b", receiver="a", term=4, last_log_index=0, last_log_term=0))
    assert vote.vote_granted is True
