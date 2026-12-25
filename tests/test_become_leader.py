"""A candidate counts granted votes and becomes leader once it has a majority of the cluster."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntriesResponse, RequestVote, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings

TIMEOUT = 10
HEARTBEAT = 3
SEEDS = range(200)
FIVE = ("b", "c", "d", "e")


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
    for term in log_terms:
        node.log.append(LogEntry(term, "cmd"))
    return node


def tick_quietly(node, ticks):
    for tick in range(1, ticks + 1):
        assert node.tick() == [], f"unexpected messages on tick {tick}"


def tick_until_election(node):
    term_before = node.current_term
    for ticks in range(1, 3 * TIMEOUT + 2):
        if node.tick() or node.current_term != term_before:
            return ticks
    pytest.fail(f"no election after {3 * TIMEOUT + 1} ticks")


def make_candidate(seed=0, peers=("b", "c"), log_terms=()):
    node = make_node(seed, peers=peers, log_terms=log_terms)
    tick_until_election(node)
    assert node.role == Role.CANDIDATE
    return node


def respond(node, sender, granted, term=None):
    message = RequestVoteResponse(
        sender=sender,
        receiver=node.node_id,
        term=node.current_term if term is None else term,
        vote_granted=granted,
    )
    result = node.handle_request_vote_response(message)
    assert isinstance(result, list)
    return result


def grant(node, sender, term=None):
    return respond(node, sender, True, term)


def refuse(node, sender, term=None):
    return respond(node, sender, False, term)


def make_leader(seed=0, peers=("b", "c")):
    node = make_candidate(seed, peers=peers)
    for peer in peers:
        grant(node, peer)
    assert node.role == Role.LEADER
    return node


def test_one_granted_vote_wins_a_cluster_of_three():
    node = make_candidate(peers=("b", "c"))
    grant(node, "b")
    assert node.role == Role.LEADER


def test_winning_keeps_the_term_and_the_self_vote():
    node = make_candidate(peers=("b", "c"))
    grant(node, "c")
    assert node.current_term == 1
    assert node.voted_for == "a"


def test_winning_adds_one_empty_entry_of_the_new_term_after_the_existing_log():
    node = make_candidate(peers=("b", "c"), log_terms=(1, 1))
    tick_until_election(node)
    grant(node, "b")
    assert node.current_term == 2
    assert node.log.entries_from(1) == [LogEntry(1, "cmd"), LogEntry(1, "cmd"), LogEntry(2, None)]


def test_one_granted_vote_is_not_enough_in_a_cluster_of_five():
    node = make_candidate(peers=FIVE)
    assert grant(node, "b") == []
    assert node.role == Role.CANDIDATE


def test_two_granted_votes_win_a_cluster_of_five():
    node = make_candidate(peers=FIVE)
    grant(node, "b")
    grant(node, "d")
    assert node.role == Role.LEADER


@pytest.mark.parametrize(
    "peers, votes_needed_from_peers",
    [
        (("b",), 1),
        (("b", "c"), 1),
        (("b", "c", "d"), 2),
        (("b", "c", "d", "e"), 2),
        (("b", "c", "d", "e", "f"), 3),
        (("b", "c", "d", "e", "f", "g"), 3),
    ],
)
def test_leader_needs_more_than_half_of_the_whole_cluster(peers, votes_needed_from_peers):
    node = make_candidate(peers=peers)
    for peer in peers[: votes_needed_from_peers - 1]:
        grant(node, peer)
        assert node.role == Role.CANDIDATE
    grant(node, peers[votes_needed_from_peers - 1])
    assert node.role == Role.LEADER


def test_a_node_with_no_peers_becomes_leader_at_its_first_timeout():
    node = make_node(peers=())
    assert tick_until_election(node) <= 2 * TIMEOUT
    assert node.role == Role.LEADER
    assert node.current_term == 1
    assert node.voted_for == "a"


def test_refused_votes_do_not_count():
    node = make_candidate(peers=("b", "c"))
    assert refuse(node, "b") == []
    assert refuse(node, "c") == []
    assert node.role == Role.CANDIDATE
    assert node.current_term == 1


def test_candidate_can_still_win_after_a_refusal():
    node = make_candidate(peers=FIVE)
    refuse(node, "b")
    grant(node, "c")
    assert node.role == Role.CANDIDATE
    grant(node, "d")
    assert node.role == Role.LEADER


def test_the_same_voter_is_counted_only_once():
    node = make_candidate(peers=FIVE)
    for _ in range(5):
        assert grant(node, "b") == []
    assert node.role == Role.CANDIDATE


def test_a_vote_from_an_older_election_does_not_count():
    node = make_candidate(peers=("b", "c"))
    tick_until_election(node)
    assert node.current_term == 2
    assert grant(node, "b", term=1) == []
    assert node.role == Role.CANDIDATE
    assert node.current_term == 2


def test_votes_do_not_carry_over_to_the_next_election():
    node = make_candidate(peers=FIVE)
    grant(node, "b")
    tick_until_election(node)
    assert node.current_term == 2
    grant(node, "c")
    assert node.role == Role.CANDIDATE
    grant(node, "d")
    assert node.role == Role.LEADER


def test_a_follower_ignores_vote_responses():
    node = make_node(peers=("b", "c"))
    assert grant(node, "b", term=0) == []
    assert grant(node, "c", term=0) == []
    assert node.role == Role.FOLLOWER
    assert node.current_term == 0
    assert node.voted_for is None


def test_a_candidate_that_stepped_down_ignores_late_votes():
    node = make_candidate(peers=("b", "c"))
    request = RequestVote(sender="c", receiver="a", term=2, last_log_index=0, last_log_term=0)
    node.handle_request_vote(request)
    assert node.role == Role.FOLLOWER
    assert grant(node, "b", term=1) == []
    assert grant(node, "b", term=2) == []
    assert node.role == Role.FOLLOWER
    assert node.voted_for == "c"


def test_candidate_steps_down_when_a_response_has_a_higher_term():
    node = make_candidate(peers=("b", "c"))
    assert refuse(node, "b", term=5) == []
    assert node.role == Role.FOLLOWER
    assert node.current_term == 5
    assert node.voted_for is None


def test_a_granted_response_from_a_higher_term_is_not_a_vote():
    node = make_candidate(peers=("b", "c"))
    assert grant(node, "b", term=5) == []
    assert node.role == Role.FOLLOWER
    assert node.current_term == 5
    assert node.voted_for is None


def test_leader_steps_down_when_a_response_has_a_higher_term():
    node = make_leader()
    assert refuse(node, "c", term=4) == []
    assert node.role == Role.FOLLOWER
    assert node.current_term == 4
    assert node.voted_for is None


def test_leader_stays_leader_when_more_votes_arrive():
    node = make_candidate(peers=FIVE)
    grant(node, "b")
    grant(node, "c")
    grant(node, "d")
    refuse(node, "e")
    assert node.role == Role.LEADER
    assert node.current_term == 1


def test_leader_does_not_start_elections():
    for seed in range(30):
        node = make_leader(seed)
        answer = AppendEntriesResponse(sender="b", receiver="a", term=1, success=True, match_index=0)
        for _ in range(5 * TIMEOUT):
            assert isinstance(node.tick(), list)
            node.handle(answer)
            assert node.role == Role.LEADER, f"seed {seed}"
            assert node.current_term == 1, f"seed {seed}"


def test_leader_refuses_a_candidate_from_its_own_term():
    node = make_leader()
    request = RequestVote(sender="b", receiver="a", term=1, last_log_index=1, last_log_term=1)
    [response] = node.handle_request_vote(request)
    assert response.vote_granted is False
    assert node.role == Role.LEADER
    assert node.voted_for == "a"


def test_leader_steps_down_for_a_candidate_from_a_higher_term():
    node = make_leader()
    request = RequestVote(sender="b", receiver="a", term=2, last_log_index=1, last_log_term=1)
    [response] = node.handle_request_vote(request)
    assert response.vote_granted is True
    assert node.role == Role.FOLLOWER
    assert node.current_term == 2
    assert node.voted_for == "b"


def test_a_former_leader_runs_for_election_again_later():
    for seed in range(30):
        node = make_leader(seed)
        refuse(node, "b", term=4)
        assert node.role == Role.FOLLOWER
        assert tick_until_election(node) <= 2 * TIMEOUT, f"seed {seed}"
        assert node.role == Role.CANDIDATE
        assert node.current_term == 5
        assert node.voted_for == "a"


def test_a_former_leader_needs_fresh_votes_to_win_again():
    node = make_leader(peers=FIVE)
    refuse(node, "b", term=4)
    tick_until_election(node)
    assert node.role == Role.CANDIDATE
    grant(node, "b")
    assert node.role == Role.CANDIDATE
    grant(node, "c")
    assert node.role == Role.LEADER


def test_a_refusal_does_not_restart_the_timer():
    for seed in SEEDS:
        node = make_candidate(seed, peers=FIVE)
        tick_quietly(node, TIMEOUT - 1)
        refuse(node, "b")
        ticks = TIMEOUT - 1 + tick_until_election(node)
        assert TIMEOUT <= ticks <= 2 * TIMEOUT, f"seed {seed}"
        assert node.current_term == 2


def test_a_vote_that_does_not_win_does_not_restart_the_timer():
    for seed in SEEDS:
        node = make_candidate(seed, peers=FIVE)
        tick_quietly(node, TIMEOUT - 1)
        grant(node, "b")
        ticks = TIMEOUT - 1 + tick_until_election(node)
        assert TIMEOUT <= ticks <= 2 * TIMEOUT, f"seed {seed}"
        assert node.current_term == 2


def test_stepping_down_on_a_response_does_not_restart_the_timer():
    for seed in SEEDS:
        node = make_candidate(seed, peers=FIVE)
        tick_quietly(node, TIMEOUT - 1)
        refuse(node, "b", term=5)
        ticks = TIMEOUT - 1 + tick_until_election(node)
        assert TIMEOUT <= ticks <= 2 * TIMEOUT, f"seed {seed}"
        assert node.current_term == 6
