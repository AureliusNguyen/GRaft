"""A leader announces itself with regular heartbeats, and the other nodes accept it and stay quiet."""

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


def win_election(node):
    for peer in node.peers:
        vote = RequestVoteResponse(
            sender=peer, receiver=node.node_id, term=node.current_term, vote_granted=True
        )
        was_leader = node.role == Role.LEADER
        sent = node.handle_request_vote_response(vote)
        if node.role == Role.LEADER and not was_leader:
            sent_on_winning = sent
    assert node.role == Role.LEADER
    return sent_on_winning


def make_leader(seed=0, peers=("b", "c"), log_terms=()):
    node = make_candidate(seed, peers=peers, log_terms=log_terms)
    win_election(node)
    return node


def heartbeat(sender, receiver, term):
    return AppendEntries(sender=sender, receiver=receiver, term=term, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0)


def deliver_heartbeat(node, sender="b", term=1):
    responses = node.handle_append_entries(heartbeat(sender, node.node_id, term))
    assert isinstance(responses, list)
    assert len(responses) == 1
    return responses[0]


def deliver_response(node, sender="b", term=1, success=True, match_index=0):
    message = AppendEntriesResponse(
        sender=sender, receiver=node.node_id, term=term, success=success, match_index=match_index
    )
    return node.handle_append_entries_response(message)


def confirm_whole_log(node):
    for peer in node.peers:
        deliver_response(node, sender=peer, term=node.current_term, match_index=node.log.last_index)


def assert_heartbeats_to_all_peers(messages, node, entries=()):
    prev_log_index = node.log.last_index - len(entries)
    assert all(isinstance(message, AppendEntries) for message in messages)
    assert sorted(message.receiver for message in messages) == sorted(node.peers)
    assert {message.sender for message in messages} == {node.node_id}
    assert {message.term for message in messages} == {node.current_term}
    assert {message.prev_log_index for message in messages} == {prev_log_index}
    assert {message.prev_log_term for message in messages} == {node.log.term_at(prev_log_index)}
    assert {message.entries for message in messages} == {tuple(entries)}


def test_append_entries_exposes_its_fields():
    entries = (LogEntry(2, "set x 1"), LogEntry(3, "set y 2"))
    message = AppendEntries(
        sender="a", receiver="b", term=3, prev_log_index=7, prev_log_term=2, entries=entries, leader_commit=0
    )
    assert (message.sender, message.receiver, message.term) == ("a", "b", 3)
    assert (message.prev_log_index, message.prev_log_term) == (7, 2)
    assert message.entries == entries


def test_append_entries_with_the_same_entries_are_equal_and_hashable():
    first = AppendEntries(
        sender="a", receiver="b", term=3, prev_log_index=1, prev_log_term=1, entries=(LogEntry(3, "x"),), leader_commit=0
    )
    same = AppendEntries(
        sender="a", receiver="b", term=3, prev_log_index=1, prev_log_term=1, entries=(LogEntry(3, "x"),), leader_commit=0
    )
    other = AppendEntries(
        sender="a", receiver="b", term=3, prev_log_index=1, prev_log_term=1, entries=(LogEntry(3, "y"),), leader_commit=0
    )
    assert first == same
    assert first != other
    assert hash(first) == hash(same)


def test_append_entries_is_an_immutable_value():
    message = AppendEntries(sender="a", receiver="b", term=3, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0)
    assert message == AppendEntries(sender="a", receiver="b", term=3, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0)
    assert message != AppendEntries(sender="a", receiver="c", term=3, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0)
    with pytest.raises(AttributeError):
        message.term = 4


def test_append_entries_response_exposes_its_fields():
    message = AppendEntriesResponse(sender="b", receiver="a", term=3, success=True, match_index=9)
    assert (message.sender, message.receiver, message.term) == ("b", "a", 3)
    assert message.success is True
    assert message.match_index == 9


def test_append_entries_response_is_an_immutable_value():
    message = AppendEntriesResponse(sender="b", receiver="a", term=3, success=True, match_index=0)
    assert message == AppendEntriesResponse(sender="b", receiver="a", term=3, success=True, match_index=0)
    assert message != AppendEntriesResponse(sender="b", receiver="a", term=3, success=False, match_index=0)
    with pytest.raises(AttributeError):
        message.success = False


@pytest.mark.parametrize("peers", [("b", "c"), FIVE, ("b",)])
def test_new_leader_sends_its_empty_entry_to_every_peer_at_once(peers):
    node = make_candidate(peers=peers)
    sent = win_election(node)
    assert len(sent) == len(peers)
    assert node.log.entries_from(1) == [LogEntry(1, None)]
    assert_heartbeats_to_all_peers(sent, node, entries=(LogEntry(1, None),))


def test_first_heartbeats_carry_the_leaders_term():
    node = make_candidate()
    tick_until_election(node)
    tick_until_election(node)
    sent = win_election(node)
    assert {message.term for message in sent} == {3}


def test_heartbeats_point_at_the_end_of_the_leaders_log():
    node = make_candidate()
    tick_until_election(node)
    tick_until_election(node)
    for term in (1, 1, 2):
        node.log.append(LogEntry(term, "cmd"))
    on_winning = win_election(node)
    assert len(on_winning) == 2
    for message in on_winning:
        assert message.term == 3
        assert message.prev_log_index == 3
        assert message.prev_log_term == 2
        assert message.entries == (LogEntry(3, None),)
    confirm_whole_log(node)
    tick_quietly(node, HEARTBEAT - 1)
    periodic = node.tick()
    assert len(periodic) == 2
    for message in periodic:
        assert message.term == 3
        assert message.prev_log_index == 4
        assert message.prev_log_term == 3
        assert message.entries == ()


def test_a_vote_that_does_not_win_sends_nothing():
    node = make_candidate(peers=FIVE)
    vote = RequestVoteResponse(sender="b", receiver="a", term=1, vote_granted=True)
    assert node.handle_request_vote_response(vote) == []


def test_votes_arriving_after_the_win_send_nothing():
    node = make_candidate(peers=FIVE)
    win_election(node)
    vote = RequestVoteResponse(sender="e", receiver="a", term=1, vote_granted=True)
    assert node.handle_request_vote_response(vote) == []


def test_a_leader_with_no_peers_sends_nothing():
    node = make_node(peers=())
    tick_until_election(node)
    assert node.role == Role.LEADER
    for _ in range(4 * HEARTBEAT):
        assert node.tick() == []


@pytest.mark.parametrize("peers", [("b", "c"), FIVE])
def test_leader_sends_heartbeats_at_a_steady_interval(peers):
    node = make_leader(peers=peers)
    confirm_whole_log(node)
    for _ in range(5):
        tick_quietly(node, HEARTBEAT - 1)
        sent = node.tick()
        assert len(sent) == len(peers)
        assert_heartbeats_to_all_peers(sent, node)


def test_the_interval_does_not_depend_on_the_seed():
    for seed in range(30):
        node = make_leader(seed)
        for _ in range(3):
            tick_quietly(node, HEARTBEAT - 1)
            assert len(node.tick()) == 2, f"seed {seed}"


def test_heartbeats_do_not_change_the_leader():
    node = make_leader(log_terms=(1,))
    for _ in range(4 * HEARTBEAT):
        node.tick()
        deliver_response(node)
    assert node.role == Role.LEADER
    assert node.current_term == 1
    assert node.voted_for == "a"
    assert node.log.last_index == 2


def test_a_leader_that_stepped_down_stops_sending_heartbeats():
    node = make_leader()
    deliver_response(node, sender="b", term=4, success=False)
    assert node.role == Role.FOLLOWER
    for _ in range(TIMEOUT - 1):
        assert node.tick() == []


def test_a_leader_elected_again_restarts_its_heartbeat_rhythm():
    for seed in range(30):
        node = make_leader(seed)
        tick_quietly(node, HEARTBEAT - 1)
        deliver_response(node, sender="b", term=4, success=False)
        tick_until_election(node)
        sent = win_election(node)
        assert node.current_term == 5
        assert_heartbeats_to_all_peers(sent, node, entries=(LogEntry(5, None),))
        tick_quietly(node, HEARTBEAT - 1)
        assert_heartbeats_to_all_peers(node.tick(), node, entries=(LogEntry(5, None),))


def test_follower_accepts_a_heartbeat():
    node = make_node(node_id="a")
    responses = node.handle_append_entries(heartbeat("b", "a", term=1))
    assert responses == [AppendEntriesResponse(sender="a", receiver="b", term=1, success=True, match_index=0)]


def test_response_goes_back_to_the_leader():
    node = make_node(node_id="a")
    response = deliver_heartbeat(node, sender="c", term=1)
    assert (response.sender, response.receiver) == ("a", "c")


def test_heartbeat_from_a_higher_term_moves_the_follower_to_that_term():
    node = make_node()
    response = deliver_heartbeat(node, sender="b", term=6)
    assert response.success is True
    assert response.term == 6
    assert node.current_term == 6
    assert node.role == Role.FOLLOWER


def test_heartbeat_from_a_higher_term_frees_the_vote():
    node = make_node()
    node.handle_request_vote(
        RequestVote(sender="b", receiver="a", term=1, last_log_index=0, last_log_term=0)
    )
    assert node.voted_for == "b"
    deliver_heartbeat(node, sender="c", term=3)
    assert node.voted_for is None


def test_heartbeat_from_the_same_term_keeps_the_vote():
    node = make_node()
    node.handle_request_vote(
        RequestVote(sender="b", receiver="a", term=1, last_log_index=0, last_log_term=0)
    )
    deliver_heartbeat(node, sender="c", term=1)
    assert node.voted_for == "b"
    assert node.current_term == 1


def test_heartbeat_does_not_touch_the_log():
    node = make_node(log_terms=(1, 1))
    deliver_heartbeat(node, sender="b", term=2)
    assert node.log.last_index == 2


def test_candidate_gives_up_when_a_leader_of_its_term_appears():
    node = make_candidate()
    response = deliver_heartbeat(node, sender="b", term=1)
    assert response.success is True
    assert node.role == Role.FOLLOWER
    assert node.current_term == 1


def test_candidate_that_gave_up_keeps_its_vote_spent():
    node = make_candidate()
    deliver_heartbeat(node, sender="b", term=1)
    assert node.voted_for == "a"
    [response] = node.handle_request_vote(
        RequestVote(sender="c", receiver="a", term=1, last_log_index=0, last_log_term=0)
    )
    assert response.vote_granted is False


def test_candidate_that_gave_up_ignores_late_votes():
    node = make_candidate()
    deliver_heartbeat(node, sender="b", term=1)
    vote = RequestVoteResponse(sender="c", receiver="a", term=1, vote_granted=True)
    assert node.handle_request_vote_response(vote) == []
    assert node.role == Role.FOLLOWER


def test_candidate_gives_up_for_a_leader_of_a_higher_term():
    node = make_candidate()
    response = deliver_heartbeat(node, sender="b", term=4)
    assert response.success is True
    assert node.role == Role.FOLLOWER
    assert node.current_term == 4
    assert node.voted_for is None


def test_leader_steps_down_for_a_leader_of_a_higher_term():
    node = make_leader()
    response = deliver_heartbeat(node, sender="b", term=2)
    assert response.success is True
    assert response.term == 2
    assert node.role == Role.FOLLOWER
    assert node.current_term == 2
    assert node.voted_for is None


def test_heartbeat_from_an_older_term_is_rejected():
    node = make_node()
    deliver_heartbeat(node, sender="b", term=5)
    response = deliver_heartbeat(node, sender="c", term=3)
    assert response == AppendEntriesResponse(sender="a", receiver="c", term=5, success=False, match_index=0)


def test_heartbeat_from_an_older_term_changes_nothing():
    node = make_candidate()
    tick_until_election(node)
    response = deliver_heartbeat(node, sender="b", term=1)
    assert response.success is False
    assert response.term == 2
    assert node.role == Role.CANDIDATE
    assert node.current_term == 2
    assert node.voted_for == "a"


def test_leader_rejects_an_old_leader_and_stays_leader():
    node = make_candidate()
    tick_until_election(node)
    win_election(node)
    response = deliver_heartbeat(node, sender="b", term=1)
    assert response.success is False
    assert response.term == 2
    assert node.role == Role.LEADER


def test_leader_ignores_a_successful_response():
    node = make_leader()
    assert deliver_response(node, sender="b", term=1, success=True) == []
    assert node.role == Role.LEADER
    assert node.current_term == 1


def test_leader_stays_leader_after_a_failed_response_from_its_own_term():
    node = make_leader()
    deliver_response(node, sender="b", term=1, success=False)
    assert node.role == Role.LEADER
    assert node.current_term == 1
    assert node.voted_for == "a"


def test_leader_steps_down_when_a_response_has_a_higher_term():
    node = make_leader()
    assert deliver_response(node, sender="b", term=7, success=False) == []
    assert node.role == Role.FOLLOWER
    assert node.current_term == 7
    assert node.voted_for is None


def test_response_from_an_older_term_is_ignored():
    node = make_candidate()
    tick_until_election(node)
    win_election(node)
    assert deliver_response(node, sender="b", term=1, success=False) == []
    assert node.role == Role.LEADER
    assert node.current_term == 2


def test_follower_adopts_a_higher_term_from_a_response():
    node = make_node()
    assert deliver_response(node, sender="b", term=3, success=False) == []
    assert node.role == Role.FOLLOWER
    assert node.current_term == 3


def test_an_accepted_heartbeat_restarts_the_election_timer():
    for seed in SEEDS:
        node = make_node(seed)
        tick_quietly(node, TIMEOUT - 1)
        assert deliver_heartbeat(node, sender="b", term=1).success is True
        try:
            tick_quietly(node, TIMEOUT - 1)
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: timer was not restarted") from error
        ticks = TIMEOUT - 1 + tick_until_election(node)
        assert TIMEOUT <= ticks <= 2 * TIMEOUT, f"seed {seed}"


def test_a_candidate_that_gives_up_restarts_its_timer():
    for seed in SEEDS:
        node = make_candidate(seed)
        tick_quietly(node, TIMEOUT - 1)
        deliver_heartbeat(node, sender="b", term=1)
        try:
            tick_quietly(node, TIMEOUT - 1)
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: timer was not restarted") from error
        assert node.role == Role.FOLLOWER


def test_a_rejected_heartbeat_does_not_restart_the_timer():
    for seed in SEEDS:
        node = make_node(seed)
        deliver_heartbeat(node, sender="b", term=5)
        tick_quietly(node, TIMEOUT - 1)
        assert deliver_heartbeat(node, sender="c", term=2).success is False
        ticks = TIMEOUT - 1 + tick_until_election(node)
        assert TIMEOUT <= ticks <= 2 * TIMEOUT, f"seed {seed}"


def test_steady_heartbeats_prevent_elections():
    for seed in range(30):
        node = make_node(seed)
        for tick in range(10 * TIMEOUT):
            if tick % HEARTBEAT == 0:
                deliver_heartbeat(node, sender="b", term=1)
            assert node.tick() == [], f"seed {seed}, tick {tick}"
        assert node.role == Role.FOLLOWER
        assert node.current_term == 1


def test_follower_runs_for_election_once_heartbeats_stop():
    node = make_node()
    for _ in range(5):
        deliver_heartbeat(node, sender="b", term=1)
        tick_quietly(node, HEARTBEAT)
    assert tick_until_election(node) <= 2 * TIMEOUT
    assert node.role == Role.CANDIDATE
    assert node.current_term == 2


def test_a_leader_that_steps_down_for_a_new_leader_waits_a_full_timeout():
    for seed in range(30):
        node = make_leader(seed)
        for _ in range(4 * TIMEOUT):
            node.tick()
            deliver_response(node)
        deliver_heartbeat(node, sender="b", term=2)
        try:
            tick_quietly(node, TIMEOUT - 1)
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: started an election too early") from error
        assert node.role == Role.FOLLOWER
