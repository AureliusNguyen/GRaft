"""A leader accepts commands, tracks the progress of each follower, and sends exactly what is missing."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings

TIMEOUT = 10
HEARTBEAT = 3
FIVE = ("b", "c", "d", "e")


def make_node(seed=0, node_id="a", peers=("b", "c")):
    return RaftNode(
        Settings(
            node_id=node_id,
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
        ),
        rng=random.Random(seed),
    )


def start_election(node):
    term_before = node.current_term
    for _ in range(3 * TIMEOUT):
        if node.current_term == term_before:
            node.tick()
    assert node.current_term == term_before + 1
    assert node.role == Role.CANDIDATE


def win_election(node):
    for peer in node.peers:
        node.handle_request_vote_response(
            RequestVoteResponse(
                sender=peer, receiver=node.node_id, term=node.current_term, vote_granted=True
            )
        )
    assert node.role == Role.LEADER


def make_leader(log_terms=(), peers=("b", "c"), term=1, seed=0):
    node = make_node(seed, peers=peers)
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
            assert all(isinstance(message, AppendEntries) for message in sent)
            assert sorted(message.receiver for message in sent) == sorted(node.peers)
            return {message.receiver: message for message in sent}
    pytest.fail("the leader sent no heartbeat within one interval")


def respond(node, sender, success, match_index=0, term=None):
    message = AppendEntriesResponse(
        sender=sender,
        receiver=node.node_id,
        term=node.current_term if term is None else term,
        success=success,
        match_index=match_index,
    )
    result = node.handle_append_entries_response(message)
    assert isinstance(result, list)
    return result


def refuse(node, sender, term=None):
    return respond(node, sender, False, term=term)


def confirm(node, sender, match_index, term=None):
    return respond(node, sender, True, match_index, term=term)


def empty_entry(term):
    return LogEntry(term, None)


def stored(node):
    return node.log.entries_from(1)


def shape(message):
    return (message.prev_log_index, message.prev_log_term, message.entries)


def test_a_leader_appends_a_proposed_command_with_its_current_term():
    node = make_leader(term=3)
    node.propose("set x 1")
    assert stored(node) == [empty_entry(3), LogEntry(3, "set x 1")]


def test_propose_returns_the_index_of_the_new_entry():
    node = make_leader(log_terms=(1, 1), term=2)
    assert node.propose("first") == 4
    assert node.propose("second") == 5
    assert stored(node)[2:] == [empty_entry(2), LogEntry(2, "first"), LogEntry(2, "second")]


def test_a_command_can_be_any_value():
    node = make_leader()
    command = {"op": "set", "key": "x", "value": 1}
    node.propose(command)
    node.propose(None)
    assert stored(node) == [empty_entry(1), LogEntry(1, command), LogEntry(1, None)]


def test_a_follower_does_not_accept_commands():
    node = make_node()
    assert node.propose("set x 1") is None
    assert stored(node) == []


def test_a_candidate_does_not_accept_commands():
    node = make_node()
    start_election(node)
    assert node.propose("set x 1") is None
    assert stored(node) == []


def test_a_former_leader_does_not_accept_commands():
    node = make_leader()
    refuse(node, "b", term=5)
    assert node.role == Role.FOLLOWER
    assert node.propose("set x 1") is None
    assert stored(node) == [empty_entry(1)]


def test_proposing_does_not_change_role_term_or_vote():
    node = make_leader(term=2)
    node.propose("set x 1")
    assert (node.role, node.current_term, node.voted_for) == (Role.LEADER, 2, "a")


def test_the_next_heartbeat_carries_a_proposed_command_to_every_follower():
    node = make_leader(log_terms=(1, 1), term=2)
    node.propose("new")
    sent = next_heartbeats(node)
    for peer in ("b", "c"):
        assert shape(sent[peer]) == (2, 1, (empty_entry(2), LogEntry(2, "new")))
        assert sent[peer].term == 2
        assert sent[peer].sender == "a"


def test_several_commands_travel_together_in_order():
    node = make_leader()
    for command in ("one", "two", "three"):
        node.propose(command)
    sent = next_heartbeats(node)
    expected = (empty_entry(1), LogEntry(1, "one"), LogEntry(1, "two"), LogEntry(1, "three"))
    assert shape(sent["b"]) == (0, 0, expected)
    assert shape(sent["c"]) == (0, 0, expected)


def test_entries_are_sent_as_a_tuple():
    node = make_leader()
    node.propose("one")
    assert type(next_heartbeats(node)["b"].entries) is tuple


def test_a_new_leader_assumes_followers_have_everything_but_its_empty_entry():
    node = make_leader(log_terms=(1, 1, 2), term=3)
    sent = next_heartbeats(node)
    assert shape(sent["b"]) == (3, 2, (empty_entry(3),))
    assert shape(sent["c"]) == (3, 2, (empty_entry(3),))


def test_unconfirmed_entries_are_sent_again_with_every_heartbeat():
    node = make_leader()
    node.propose("one")
    for _ in range(3):
        assert shape(next_heartbeats(node)["b"]) == (0, 0, (empty_entry(1), LogEntry(1, "one")))
        confirm(node, "b", 0)
    node.propose("two")
    assert shape(next_heartbeats(node)["b"]) == (0, 0, (empty_entry(1), LogEntry(1, "one"), LogEntry(1, "two")))


def test_a_confirmation_sends_nothing_by_itself():
    node = make_leader()
    node.propose("one")
    next_heartbeats(node)
    assert confirm(node, "b", 2) == []


def test_confirmed_entries_are_not_sent_again():
    node = make_leader()
    node.propose("one")
    next_heartbeats(node)
    confirm(node, "b", 2)
    sent = next_heartbeats(node)
    assert shape(sent["b"]) == (2, 1, ())


def test_each_follower_is_tracked_separately():
    node = make_leader()
    node.propose("one")
    next_heartbeats(node)
    confirm(node, "b", 2)
    sent = next_heartbeats(node)
    assert shape(sent["b"]) == (2, 1, ())
    assert shape(sent["c"]) == (0, 0, (empty_entry(1), LogEntry(1, "one")))


def test_each_of_four_followers_is_tracked_separately():
    node = make_leader(peers=FIVE)
    for command in ("one", "two", "three"):
        node.propose(command)
    next_heartbeats(node)
    confirm(node, "b", 4)
    confirm(node, "c", 3)
    confirm(node, "d", 2)
    sent = next_heartbeats(node)
    entries = (empty_entry(1), LogEntry(1, "one"), LogEntry(1, "two"), LogEntry(1, "three"))
    assert shape(sent["b"]) == (4, 1, ())
    assert shape(sent["c"]) == (3, 1, entries[3:])
    assert shape(sent["d"]) == (2, 1, entries[2:])
    assert shape(sent["e"]) == (0, 0, entries)


def test_a_partial_confirmation_resumes_right_after_it():
    node = make_leader(log_terms=(1, 1), term=2)
    node.propose("four")
    node.propose("five")
    next_heartbeats(node)
    confirm(node, "b", 4)
    assert shape(next_heartbeats(node)["b"]) == (4, 2, (LogEntry(2, "five"),))


def test_commands_proposed_after_a_confirmation_are_sent_next():
    node = make_leader()
    node.propose("one")
    next_heartbeats(node)
    confirm(node, "b", 2)
    node.propose("two")
    assert shape(next_heartbeats(node)["b"]) == (2, 1, (LogEntry(1, "two"),))


def test_an_old_confirmation_does_not_move_a_follower_backwards():
    node = make_leader()
    for command in ("one", "two", "three"):
        node.propose(command)
    next_heartbeats(node)
    confirm(node, "b", 4)
    confirm(node, "b", 2)
    assert shape(next_heartbeats(node)["b"]) == (4, 1, ())


def test_a_refusal_is_answered_at_once_with_one_entry_earlier():
    node = make_leader(log_terms=(1, 1, 2), term=3)
    [retry] = refuse(node, "b")
    assert isinstance(retry, AppendEntries)
    assert (retry.sender, retry.receiver, retry.term) == ("a", "b", 3)
    assert shape(retry) == (2, 1, (LogEntry(2, "old3"), empty_entry(3)))


def test_every_further_refusal_backs_up_one_more_entry():
    node = make_leader(log_terms=(1, 1, 2), term=3)
    entries = tuple(stored(node))
    assert shape(refuse(node, "b")[0]) == (2, 1, entries[2:])
    assert shape(refuse(node, "b")[0]) == (1, 1, entries[1:])
    assert shape(refuse(node, "b")[0]) == (0, 0, entries)


def test_backing_up_stops_at_the_start_of_the_log():
    node = make_leader(log_terms=(1,), term=2)
    refuse(node, "b")
    for _ in range(3):
        assert shape(refuse(node, "b")[0]) == (0, 0, (LogEntry(1, "old1"), empty_entry(2)))


def test_a_refusal_from_one_follower_does_not_affect_another():
    node = make_leader(log_terms=(1, 1, 2), term=3)
    refuse(node, "b")
    refuse(node, "b")
    sent = next_heartbeats(node)
    assert shape(sent["b"])[0] == 1
    assert shape(sent["c"]) == (3, 2, (empty_entry(3),))


def test_the_backed_up_position_is_kept_for_the_next_heartbeat():
    node = make_leader(log_terms=(1, 1, 2), term=3)
    refuse(node, "b")
    assert shape(next_heartbeats(node)["b"]) == (2, 1, (LogEntry(2, "old3"), empty_entry(3)))


def test_a_confirmation_after_backing_up_moves_forward_again():
    node = make_leader(log_terms=(1, 1, 2), term=3)
    refuse(node, "b")
    refuse(node, "b")
    confirm(node, "b", 4)
    assert shape(next_heartbeats(node)["b"]) == (4, 3, ())


def test_a_late_refusal_never_backs_up_past_what_was_confirmed():
    node = make_leader(log_terms=(1, 1, 2), term=3)
    confirm(node, "b", 4)
    for _ in range(3):
        assert shape(refuse(node, "b")[0]) == (4, 3, ())
    confirm(node, "c", 2)
    for _ in range(3):
        assert shape(refuse(node, "c")[0]) == (2, 1, (LogEntry(2, "old3"), empty_entry(3)))


def test_a_retry_does_not_disturb_the_heartbeat_rhythm():
    node = make_leader(log_terms=(1, 1), term=2)
    assert node.tick() == []
    refuse(node, "b")
    assert node.tick() == []
    sent = node.tick()
    assert sorted(message.receiver for message in sent) == ["b", "c"]


def test_a_confirmation_from_an_older_term_is_ignored():
    node = make_leader(term=3)
    node.propose("one")
    next_heartbeats(node)
    assert confirm(node, "b", 2, term=2) == []
    assert shape(next_heartbeats(node)["b"]) == (0, 0, (empty_entry(3), LogEntry(3, "one")))


def test_a_refusal_from_an_older_term_is_ignored():
    node = make_leader(log_terms=(1, 1, 2), term=3)
    assert refuse(node, "b", term=2) == []
    assert shape(next_heartbeats(node)["b"]) == (3, 2, (empty_entry(3),))


def test_a_follower_ignores_responses():
    node = make_node()
    assert confirm(node, "b", 3) == []
    assert refuse(node, "b") == []
    assert node.role == Role.FOLLOWER


def test_a_candidate_ignores_responses():
    node = make_node()
    start_election(node)
    assert confirm(node, "b", 3) == []
    assert refuse(node, "b") == []
    assert node.role == Role.CANDIDATE


def test_a_response_from_a_higher_term_ends_the_leadership_without_a_retry():
    node = make_leader(log_terms=(1, 1), term=2)
    assert refuse(node, "b", term=6) == []
    assert node.role == Role.FOLLOWER
    assert node.current_term == 6


def test_progress_is_forgotten_when_leadership_is_lost_and_won_again():
    node = make_leader(log_terms=(1, 1, 2), term=3)
    refuse(node, "b")
    refuse(node, "b")
    confirm(node, "c", 4)
    refuse(node, "b", term=5)
    assert node.role == Role.FOLLOWER

    start_election(node)
    win_election(node)
    assert node.current_term == 6
    sent = next_heartbeats(node)
    assert shape(sent["b"]) == (4, 3, (empty_entry(6),))
    assert shape(sent["c"]) == (4, 3, (empty_entry(6),))
    assert shape(refuse(node, "c")[0]) == (3, 2, (empty_entry(3), empty_entry(6)))


def random_leader_and_follower_logs(rng):
    leader, term = [], 2
    for index in range(1, rng.randint(0, 8) + 1):
        term += 2 * rng.randint(0, 1)
        leader.append(LogEntry(term, f"leader{index}"))

    shared = rng.randint(0, len(leader))
    follower = list(leader[:shared])
    term = (follower[-1].term if follower else 0) + 1
    term += term % 2 == 0
    for index in range(shared + 1, shared + rng.randint(0, 4) + 1):
        term += 2 * rng.randint(0, 1)
        follower.append(LogEntry(term, f"follower{index}"))
    return leader, follower


def exchange_until_quiet(leader, follower, messages):
    for _ in range(100):
        if not messages:
            return
        replies = []
        for message in messages:
            if message.receiver == follower.node_id:
                replies += follower.handle(message)
            elif message.receiver == leader.node_id:
                replies += leader.handle(message)
        messages = replies
    pytest.fail("leader and follower never stopped talking")


def test_a_leader_repairs_any_diverged_follower():
    for seed in range(300):
        rng = random.Random(seed)
        leader_log, follower_log = random_leader_and_follower_logs(rng)

        leader = make_node(seed, node_id="a", peers=("b", "c"))
        for _ in range(40):
            start_election(leader)
        for entry in leader_log:
            leader.log.append(entry)
        win_election(leader)
        leader.propose("fresh")
        expected = leader_log + [empty_entry(40), LogEntry(40, "fresh")]

        follower = make_node(seed, node_id="b", peers=("a", "c"))
        for entry in follower_log:
            follower.log.append(entry)

        exchange_until_quiet(leader, follower, list(next_heartbeats(leader).values()))
        assert stored(follower) == expected, f"seed {seed}: follower started with {follower_log}"
        assert shape(next_heartbeats(leader)["b"]) == (len(expected), 40, ()), f"seed {seed}"
