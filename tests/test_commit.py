"""An entry is committed once a majority holds it, and followers learn the commit point from the leader."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings

TIMEOUT = 10
HEARTBEAT = 3
FIVE = ("b", "c", "d", "e")
LEADER_TERM = 99


def make_node(seed=0, node_id="a", peers=("b", "c"), log_terms=()):
    node = RaftNode(
        Settings(
            node_id=node_id,
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
        ),
        rng=random.Random(seed),
    )
    for index, term in enumerate(log_terms, start=1):
        node.log.append(LogEntry(term, f"old{index}"))
    return node


def start_election(node):
    term_before = node.current_term
    for _ in range(3 * TIMEOUT):
        if node.current_term == term_before:
            node.tick()
    assert node.current_term == term_before + 1


def win_election(node):
    for peer in node.peers:
        node.handle_request_vote_response(
            RequestVoteResponse(
                sender=peer, receiver=node.node_id, term=node.current_term, vote_granted=True
            )
        )
    assert node.role == Role.LEADER


def make_leader(log_terms=(), peers=("b", "c"), term=1):
    node = make_node(peers=peers)
    for _ in range(term):
        start_election(node)
    for index, entry_term in enumerate(log_terms, start=1):
        node.log.append(LogEntry(entry_term, f"old{index}"))
    win_election(node)
    return node


def next_heartbeats(node):
    for _ in range(HEARTBEAT):
        sent = node.tick()
        if sent:
            return {message.receiver: message for message in sent}
    pytest.fail("the leader sent no heartbeat within one interval")


def respond(node, sender, success, match_index=0, term=None):
    return node.handle_append_entries_response(
        AppendEntriesResponse(
            sender=sender,
            receiver=node.node_id,
            term=node.current_term if term is None else term,
            success=success,
            match_index=match_index,
        )
    )


def confirm(node, sender, match_index, term=None):
    return respond(node, sender, True, match_index, term)


def refuse(node, sender, term=None):
    return respond(node, sender, False, term=term)


def deliver(node, prev_log_index, prev_log_term, entries=(), leader_commit=0, term=LEADER_TERM):
    [response] = node.handle_append_entries(
        AppendEntries(
            sender="b",
            receiver=node.node_id,
            term=term,
            prev_log_index=prev_log_index,
            prev_log_term=prev_log_term,
            entries=tuple(entries),
            leader_commit=leader_commit,
        )
    )
    return response


def test_a_new_node_has_committed_nothing():
    assert make_node().commit_index == 0
    assert make_node(log_terms=(1, 1)).commit_index == 0


def test_a_new_leader_has_committed_nothing_new():
    assert make_leader(log_terms=(1, 1), term=2).commit_index == 0


def test_append_entries_carries_the_leader_commit():
    message = AppendEntries(
        sender="a", receiver="b", term=3, prev_log_index=7, prev_log_term=2, entries=(), leader_commit=5
    )
    assert message.leader_commit == 5


def test_an_entry_held_only_by_the_leader_is_not_committed():
    node = make_leader()
    node.propose("one")
    next_heartbeats(node)
    assert node.commit_index == 0


def test_one_confirmation_commits_in_a_cluster_of_three():
    node = make_leader()
    node.propose("one")
    confirm(node, "b", 2)
    assert node.commit_index == 2


def test_one_confirmation_is_not_enough_in_a_cluster_of_five():
    node = make_leader(peers=FIVE)
    node.propose("one")
    confirm(node, "b", 2)
    assert node.commit_index == 0
    confirm(node, "c", 2)
    assert node.commit_index == 2


def test_a_confirmation_commits_everything_up_to_it():
    node = make_leader()
    for command in ("one", "two", "three"):
        node.propose(command)
    confirm(node, "c", 4)
    assert node.commit_index == 4


def test_the_commit_point_is_the_highest_index_a_majority_holds():
    node = make_leader(peers=FIVE)
    for command in ("one", "two", "three"):
        node.propose(command)
    confirm(node, "b", 4)
    assert node.commit_index == 0
    confirm(node, "c", 2)
    assert node.commit_index == 2
    confirm(node, "d", 3)
    assert node.commit_index == 3
    confirm(node, "e", 4)
    assert node.commit_index == 4


@pytest.mark.parametrize(
    "peers, confirmations_needed",
    [(("b",), 1), (("b", "c"), 1), (("b", "c", "d"), 2), (FIVE, 2), (("b", "c", "d", "e", "f"), 3)],
)
def test_commit_needs_more_than_half_of_the_whole_cluster(peers, confirmations_needed):
    node = make_leader(peers=peers)
    node.propose("one")
    for peer in peers[: confirmations_needed - 1]:
        confirm(node, peer, 2)
        assert node.commit_index == 0
    confirm(node, peers[confirmations_needed - 1], 2)
    assert node.commit_index == 2


def test_a_leader_with_no_peers_commits_at_once():
    node = make_node(peers=())
    start_election(node)
    assert node.role == Role.LEADER
    assert node.log.entries_from(1) == [LogEntry(1, None)]
    assert node.commit_index == 1
    assert node.propose("one") == 2
    assert node.commit_index == 2
    assert node.propose("two") == 3
    assert node.commit_index == 3


def test_the_same_follower_confirming_twice_counts_once():
    node = make_leader(peers=FIVE)
    node.propose("one")
    for _ in range(4):
        confirm(node, "b", 2)
    assert node.commit_index == 0


def test_refusals_commit_nothing():
    node = make_leader()
    node.propose("one")
    refuse(node, "b")
    refuse(node, "c")
    assert node.commit_index == 0


def test_a_confirmation_from_an_older_term_commits_nothing():
    node = make_leader(term=3)
    node.propose("one")
    confirm(node, "b", 2, term=2)
    assert node.commit_index == 0


def test_the_commit_point_never_moves_backwards_on_the_leader():
    node = make_leader()
    for command in ("one", "two", "three"):
        node.propose(command)
    confirm(node, "b", 4)
    confirm(node, "b", 2)
    confirm(node, "c", 2)
    refuse(node, "c")
    assert node.commit_index == 4


def test_entries_from_an_older_term_are_not_committed_by_counting():
    node = make_leader(log_terms=(1, 2), term=3)
    confirm(node, "b", 2)
    confirm(node, "c", 2)
    assert node.commit_index == 0


def test_older_entries_commit_together_with_an_entry_of_the_current_term():
    node = make_leader(log_terms=(1, 2), term=3)
    confirm(node, "b", 2)
    assert node.propose("new") == 4
    assert node.commit_index == 0
    confirm(node, "b", 4)
    assert node.commit_index == 4


def test_a_majority_on_an_older_entry_does_not_commit_while_the_current_one_lacks_it():
    node = make_leader(log_terms=(1, 1), peers=FIVE, term=2)
    node.propose("new")
    confirm(node, "b", 4)
    confirm(node, "c", 2)
    assert node.commit_index == 0
    confirm(node, "c", 4)
    assert node.commit_index == 4


def test_heartbeats_tell_followers_the_commit_point():
    node = make_leader()
    for command in ("one", "two"):
        node.propose(command)
    assert {message.leader_commit for message in next_heartbeats(node).values()} == {0}
    confirm(node, "b", 3)
    sent = next_heartbeats(node)
    assert sent["b"].leader_commit == 3
    assert sent["c"].leader_commit == 3


def test_a_retry_after_a_refusal_also_carries_the_commit_point():
    node = make_leader(log_terms=(1, 1), term=2)
    node.propose("new")
    confirm(node, "b", 4)
    [retry] = refuse(node, "c")
    assert retry.leader_commit == 4


def test_responses_do_not_move_the_commit_point_of_a_follower_or_candidate():
    follower = make_node(log_terms=(1, 1))
    confirm(follower, "b", 2)
    assert follower.commit_index == 0
    candidate = make_node(log_terms=(1, 1))
    start_election(candidate)
    confirm(candidate, "b", 2)
    confirm(candidate, "c", 2)
    assert candidate.commit_index == 0


def test_stepping_down_keeps_what_was_committed():
    node = make_leader()
    node.propose("one")
    confirm(node, "b", 2)
    refuse(node, "b", term=5)
    assert node.role == Role.FOLLOWER
    assert node.commit_index == 2


def test_a_leader_elected_again_keeps_what_was_committed():
    node = make_leader()
    node.propose("one")
    confirm(node, "b", 2)
    refuse(node, "b", term=5)
    start_election(node)
    win_election(node)
    assert node.commit_index == 2
    assert {message.leader_commit for message in next_heartbeats(node).values()} == {2}


def test_a_follower_adopts_the_leader_commit():
    node = make_node()
    deliver(node, 0, 0, [LogEntry(1, "x"), LogEntry(1, "y"), LogEntry(1, "z")], leader_commit=2)
    assert node.commit_index == 2


def test_a_follower_never_commits_past_the_last_entry_the_message_covered():
    node = make_node()
    deliver(node, 0, 0, [LogEntry(1, "x"), LogEntry(1, "y")], leader_commit=9)
    assert node.commit_index == 2


def test_a_heartbeat_moves_the_commit_point_too():
    node = make_node(log_terms=(1, 1, 2))
    deliver(node, 3, 2, leader_commit=2)
    assert node.commit_index == 2
    deliver(node, 3, 2, leader_commit=3)
    assert node.commit_index == 3


def test_leftover_entries_past_the_message_are_not_committed():
    node = make_node(log_terms=(1, 1, 2, 2))
    deliver(node, 2, 1, leader_commit=4)
    assert node.commit_index == 2


def test_a_heartbeat_pointing_at_the_start_commits_nothing():
    node = make_node(log_terms=(1, 1))
    deliver(node, 0, 0, leader_commit=2)
    assert node.commit_index == 0


def test_a_refused_message_does_not_move_the_commit_point():
    node = make_node(log_terms=(1, 1))
    response = deliver(node, 5, 1, leader_commit=2)
    assert response.success is False
    assert node.commit_index == 0


def test_a_message_from_an_older_term_does_not_move_the_commit_point():
    node = make_node(log_terms=(1, 1))
    deliver(node, 2, 1, term=5)
    response = deliver(node, 2, 1, leader_commit=2, term=3)
    assert response.success is False
    assert node.commit_index == 0


def test_the_commit_point_never_moves_backwards_on_a_follower():
    node = make_node(log_terms=(1, 1, 2))
    deliver(node, 3, 2, leader_commit=3)
    deliver(node, 3, 2, leader_commit=1)
    deliver(node, 1, 1, leader_commit=3)
    deliver(node, 0, 0, leader_commit=0)
    assert node.commit_index == 3


def test_a_candidate_that_gives_up_learns_the_commit_point():
    node = make_node(log_terms=(1, 1))
    start_election(node)
    deliver(node, 2, 1, leader_commit=2, term=node.current_term)
    assert node.role == Role.FOLLOWER
    assert node.commit_index == 2


def test_moving_the_commit_point_does_not_change_the_reply():
    plain, committing = make_node(), make_node()
    entries = [LogEntry(1, "x"), LogEntry(1, "y")]
    assert deliver(plain, 0, 0, entries, leader_commit=0) == deliver(committing, 0, 0, entries, leader_commit=2)
