"""A leader numbers its heartbeat rounds, followers echo the number, and the leader knows which rounds a majority has echoed."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.persistence.base import SavedState

TIMEOUT = 10
HEARTBEAT = 3
FIVE = ("b", "c", "d", "e")


def make_node(peers=("b", "c"), log_terms=()):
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
    node.restore(SavedState(max(log_terms, default=0), None, old))
    return node


def win(node):
    sent = []
    while node.role == Role.FOLLOWER:
        sent = node.tick()
    for peer in node.peers:
        if node.role != Role.LEADER:
            sent = node.handle(
                RequestVoteResponse(sender=peer, receiver="a", term=node.current_term, vote_granted=True)
            )
    assert node.role == Role.LEADER
    return sent


def answer(node, sender, heartbeat_round, success=True, match_index=None, term=None):
    return node.handle(
        AppendEntriesResponse(
            sender=sender,
            receiver="a",
            term=node.current_term if term is None else term,
            success=success,
            match_index=node.log.last_index if match_index is None else match_index,
            heartbeat_round=heartbeat_round,
        )
    )


def make_leader(peers=("b", "c"), log_terms=(), ready=True):
    node = make_node(peers, log_terms)
    win(node)
    if ready:
        for peer in node.peers:
            answer(node, peer, 0)
        assert node.commit_index == node.log.last_index
    return node


def heartbeat(sender, term, heartbeat_round, prev_log_index=0, prev_log_term=0, entries=()):
    return AppendEntries(
        sender=sender,
        receiver="a",
        term=term,
        prev_log_index=prev_log_index,
        prev_log_term=prev_log_term,
        entries=tuple(entries),
        leader_commit=0,
        heartbeat_round=heartbeat_round,
    )


def test_both_heartbeat_messages_carry_a_round_that_is_zero_unless_given():
    request = AppendEntries(
        sender="a", receiver="b", term=1, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0
    )
    response = AppendEntriesResponse(sender="b", receiver="a", term=1, success=True, match_index=0)
    assert request.heartbeat_round == 0 and response.heartbeat_round == 0
    numbered = AppendEntriesResponse(sender="b", receiver="a", term=1, success=True, match_index=0, heartbeat_round=9)
    assert numbered.heartbeat_round == 9
    assert numbered != response


@pytest.mark.parametrize("heartbeat_round", [0, 1, 7, 12345])
def test_a_follower_echoes_the_round_when_it_accepts(heartbeat_round):
    node = make_node()
    [response] = node.handle(heartbeat("b", term=1, heartbeat_round=heartbeat_round, entries=(LogEntry(1, "x"),)))
    assert response == AppendEntriesResponse(
        sender="a", receiver="b", term=1, success=True, match_index=1, heartbeat_round=heartbeat_round
    )


def test_a_follower_echoes_the_round_when_its_log_does_not_match():
    node = make_node()
    [response] = node.handle(heartbeat("b", term=1, heartbeat_round=6, prev_log_index=4, prev_log_term=1))
    assert (response.success, response.heartbeat_round) == (False, 6)


def test_a_follower_echoes_the_round_when_it_refuses_an_old_term():
    node = make_node(log_terms=(5,))
    [response] = node.handle(heartbeat("b", term=3, heartbeat_round=8))
    assert (response.success, response.term, response.heartbeat_round) == (False, 5, 8)


def test_a_new_leader_starts_with_round_zero_and_nothing_confirmed():
    node = make_node()
    sent = win(node)
    assert {message.heartbeat_round for message in sent} == {0}
    assert node.confirmed_round() == 0


def test_only_a_leader_can_start_a_read():
    follower = make_node()
    assert follower.start_read() is None
    candidate = make_node()
    while candidate.role == Role.FOLLOWER:
        candidate.tick()
    assert candidate.role == Role.CANDIDATE
    assert candidate.start_read() is None
    assert candidate.tick() == []


def test_a_leader_cannot_start_a_read_before_an_entry_of_its_own_term_is_committed():
    node = make_leader(log_terms=(1, 1), ready=False)
    assert node.commit_index == 0
    assert node.start_read() is None
    answer(node, "b", 0, match_index=2)
    assert node.commit_index == 0
    assert node.start_read() is None
    answer(node, "b", 0, match_index=3)
    assert node.commit_index == 3
    assert node.start_read() == 1


def test_a_read_that_cannot_start_sends_no_extra_heartbeat():
    node = make_leader(ready=False)
    assert node.start_read() is None
    assert node.tick() == []


def test_each_read_gets_the_next_round():
    node = make_leader()
    assert [node.start_read() for _ in range(4)] == [1, 2, 3, 4]


def test_starting_a_read_changes_nothing_that_would_have_to_be_saved():
    node = make_leader()
    node.log.mark_saved()
    before = (node.current_term, node.voted_for, node.log.entries_from(1), node.commit_index, node.role)
    node.start_read()
    assert (node.current_term, node.voted_for, node.log.entries_from(1), node.commit_index, node.role) == before
    assert node.log.unsaved_from is None


@pytest.mark.parametrize("peers", [("b", "c"), FIVE, ("b",)])
def test_starting_a_read_makes_the_very_next_tick_send_the_new_round_to_everyone(peers):
    node = make_leader(peers)
    assert node.tick() == []
    heartbeat_round = node.start_read()
    sent = node.tick()
    assert sorted(message.receiver for message in sent) == sorted(peers)
    assert all(isinstance(message, AppendEntries) and message.heartbeat_round == heartbeat_round for message in sent)
    assert all(message.entries == () for message in sent)


def test_without_a_read_heartbeats_keep_their_usual_rhythm():
    node = make_leader()
    quiet = [node.tick() for _ in range(HEARTBEAT - 1)]
    assert quiet == [[]] * (HEARTBEAT - 1)
    assert len(node.tick()) == 2


def test_the_rhythm_restarts_after_the_heartbeat_a_read_caused():
    node = make_leader()
    node.tick()
    node.start_read()
    assert len(node.tick()) == 2
    assert [node.tick() for _ in range(HEARTBEAT - 1)] == [[]] * (HEARTBEAT - 1)
    assert len(node.tick()) == 2


def test_later_heartbeats_and_resent_entries_carry_the_newest_round():
    node = make_leader()
    node.start_read()
    node.start_read()
    for _ in range(3 * HEARTBEAT):
        for message in node.tick():
            assert message.heartbeat_round == 2
    node.propose("x")
    [resent] = answer(node, "b", 2, success=False, match_index=0)
    assert resent.heartbeat_round == 2


def test_a_round_is_confirmed_once_one_of_two_followers_echoes_it():
    node = make_leader()
    heartbeat_round = node.start_read()
    assert node.confirmed_round() < heartbeat_round
    answer(node, "b", heartbeat_round)
    assert node.confirmed_round() == heartbeat_round


def test_in_a_cluster_of_five_two_followers_must_echo():
    node = make_leader(FIVE)
    heartbeat_round = node.start_read()
    answer(node, "b", heartbeat_round)
    assert node.confirmed_round() < heartbeat_round
    answer(node, "b", heartbeat_round)
    assert node.confirmed_round() < heartbeat_round
    answer(node, "e", heartbeat_round)
    assert node.confirmed_round() == heartbeat_round


def test_in_a_cluster_of_two_the_other_node_must_echo():
    node = make_leader(("b",))
    heartbeat_round = node.start_read()
    assert node.confirmed_round() < heartbeat_round
    answer(node, "b", heartbeat_round)
    assert node.confirmed_round() == heartbeat_round


def test_a_node_alone_confirms_its_own_round_at_once():
    node = make_node(peers=())
    while node.role != Role.LEADER:
        node.tick()
    assert node.start_read() == 1
    assert node.confirmed_round() == 1
    assert node.tick() == []


def test_an_echo_of_an_older_round_confirms_nothing_newer():
    node = make_leader()
    first = node.start_read()
    second = node.start_read()
    answer(node, "b", first)
    answer(node, "c", first)
    assert node.confirmed_round() == first
    assert node.confirmed_round() < second


def test_one_echo_of_the_newest_round_confirms_every_earlier_one():
    node = make_leader()
    rounds = [node.start_read() for _ in range(5)]
    answer(node, "c", rounds[-1])
    assert node.confirmed_round() == rounds[-1]


def test_a_refusal_counts_as_an_echo_too():
    node = make_leader()
    node.propose("x")
    heartbeat_round = node.start_read()
    answer(node, "b", heartbeat_round, success=False, match_index=0)
    assert node.confirmed_round() == heartbeat_round


def test_echoes_arriving_out_of_order_never_lower_what_is_confirmed():
    node = make_leader()
    first = node.start_read()
    second = node.start_read()
    answer(node, "b", second)
    answer(node, "b", first)
    answer(node, "b", 0)
    assert node.confirmed_round() == second


def test_an_echo_from_an_older_term_is_ignored():
    node = make_leader(log_terms=(1, 2))
    heartbeat_round = node.start_read()
    answer(node, "b", heartbeat_round, term=node.current_term - 1)
    assert node.confirmed_round() < heartbeat_round


@pytest.mark.parametrize("claimed", [2, 5, 10**9])
def test_an_echo_of_a_round_that_was_never_sent_is_ignored_completely(claimed):
    node = make_leader()
    node.propose("x")
    assert node.start_read() == 1
    before = (dict(node.match_index), dict(node.next_index), node.commit_index)
    assert answer(node, "b", claimed, match_index=2) == []
    assert node.confirmed_round() == 0
    assert (dict(node.match_index), dict(node.next_index), node.commit_index) == before


def test_echoes_from_before_a_node_lost_and_regained_leadership_do_not_count():
    node = make_leader()
    old = node.start_read()
    answer(node, "b", old)
    answer(node, "c", old)
    assert node.confirmed_round() == old
    node.handle(heartbeat("b", term=node.current_term + 1, heartbeat_round=0, prev_log_index=1, prev_log_term=1))
    assert node.role == Role.FOLLOWER
    win(node)
    for peer in ("b", "c"):
        answer(node, peer, 0)
    new = node.start_read()
    assert new is not None and new > old
    assert node.confirmed_round() < new
    answer(node, "b", new)
    assert node.confirmed_round() == new
