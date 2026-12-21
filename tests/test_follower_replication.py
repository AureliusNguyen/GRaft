"""A follower appends entries that attach to its log, repairs conflicts, and refuses the rest."""

import random

import pytest

from graft.raft.log import Log, LogEntry
from graft.raft.messages import AppendEntries
from graft.raft.node import RaftNode, Role, Settings

TIMEOUT = 10
HEARTBEAT = 3
SEEDS = range(200)
LEADER_TERM = 99


def entry(term, command):
    return LogEntry(term, command)


def make_node(seed=0, log=()):
    node = RaftNode(
        Settings(
            node_id="a",
            peers=["b", "c"],
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
        ),
        rng=random.Random(seed),
    )
    for log_entry in log:
        node.log.append(log_entry)
    return node


def old_log(*terms):
    return [entry(term, f"old{index}") for index, term in enumerate(terms, start=1)]


def deliver(node, prev_log_index, prev_log_term, entries=(), term=LEADER_TERM, sender="b"):
    message = AppendEntries(
        sender=sender,
        receiver=node.node_id,
        term=term,
        prev_log_index=prev_log_index,
        prev_log_term=prev_log_term,
        entries=tuple(entries),
        leader_commit=0,
    )
    responses = node.handle_append_entries(message)
    assert len(responses) == 1
    return responses[0]


def contents(node):
    return node.log.entries_from(1)


def tick_quietly(node, ticks):
    for tick in range(1, ticks + 1):
        assert node.tick() == [], f"unexpected messages on tick {tick}"


def tick_until_election(node):
    term_before = node.current_term
    for ticks in range(1, 3 * TIMEOUT + 2):
        if node.tick() or node.current_term != term_before:
            return ticks
    pytest.fail(f"no election after {3 * TIMEOUT + 1} ticks")


def test_index_zero_always_matches():
    assert Log().matches(0, 0) is True
    log = Log()
    log.append(entry(1, "a"))
    assert log.matches(0, 0) is True


def test_an_existing_entry_matches_only_with_its_own_term():
    log = Log()
    for term in (1, 1, 3):
        log.append(entry(term, "cmd"))
    assert log.matches(1, 1) is True
    assert log.matches(2, 1) is True
    assert log.matches(3, 3) is True
    assert log.matches(3, 1) is False
    assert log.matches(2, 3) is False
    assert log.matches(1, 0) is False


def test_an_index_past_the_end_never_matches():
    log = Log()
    log.append(entry(1, "a"))
    assert log.matches(2, 1) is False
    assert log.matches(9, 1) is False
    assert log.matches(2, 0) is False
    assert Log().matches(1, 0) is False
    assert Log().matches(1, 1) is False


def test_entries_are_appended_to_an_empty_log():
    node = make_node()
    response = deliver(node, 0, 0, [entry(1, "x"), entry(1, "y")])
    assert response.success is True
    assert contents(node) == [entry(1, "x"), entry(1, "y")]


def test_entries_are_appended_after_a_matching_entry():
    node = make_node(log=old_log(1, 1))
    response = deliver(node, 2, 1, [entry(2, "x"), entry(3, "y")])
    assert response.success is True
    assert contents(node) == old_log(1, 1) + [entry(2, "x"), entry(3, "y")]


def test_success_reports_the_index_of_the_last_entry_sent():
    node = make_node(log=old_log(1, 1))
    assert deliver(node, 2, 1, [entry(2, "x"), entry(3, "y")]).match_index == 4


def test_a_heartbeat_that_matches_changes_nothing():
    node = make_node(log=old_log(1, 1, 2))
    response = deliver(node, 3, 2)
    assert response.success is True
    assert response.match_index == 3
    assert contents(node) == old_log(1, 1, 2)


def test_a_heartbeat_pointing_at_the_start_matches_any_log():
    node = make_node(log=old_log(1, 1, 2))
    response = deliver(node, 0, 0)
    assert response.success is True
    assert response.match_index == 0
    assert contents(node) == old_log(1, 1, 2)


def test_the_response_goes_back_to_the_leader_with_the_current_term():
    node = make_node()
    response = deliver(node, 0, 0, [entry(1, "x")], term=4, sender="c")
    assert (response.sender, response.receiver, response.term) == ("a", "c", 4)
    assert node.current_term == 4


def test_the_same_message_twice_appends_only_once():
    node = make_node(log=old_log(1))
    first = deliver(node, 1, 1, [entry(2, "x"), entry(2, "y")])
    second = deliver(node, 1, 1, [entry(2, "x"), entry(2, "y")])
    assert first == second
    assert contents(node) == old_log(1) + [entry(2, "x"), entry(2, "y")]


def test_an_older_shorter_message_does_not_cut_the_log():
    node = make_node(log=old_log(1, 1, 2, 2))
    response = deliver(node, 1, 1, [entry(1, "old2")])
    assert response.success is True
    assert contents(node) == old_log(1, 1, 2, 2)


def test_match_index_covers_only_what_the_message_confirmed():
    node = make_node(log=old_log(1, 1, 2, 2))
    assert deliver(node, 1, 1, [entry(1, "old2")]).match_index == 2
    assert deliver(node, 0, 0).match_index == 0


def test_only_the_missing_entries_are_appended():
    node = make_node(log=old_log(1, 1, 2))
    sent = [entry(1, "old2"), entry(2, "old3"), entry(2, "new4"), entry(3, "new5")]
    response = deliver(node, 1, 1, sent)
    assert response.match_index == 5
    assert contents(node) == old_log(1, 1, 2) + [entry(2, "new4"), entry(3, "new5")]


def test_a_conflicting_entry_and_everything_after_it_is_replaced():
    node = make_node(log=old_log(1, 1, 2, 2))
    response = deliver(node, 2, 1, [entry(3, "x")])
    assert response.success is True
    assert response.match_index == 3
    assert contents(node) == old_log(1, 1) + [entry(3, "x")]


def test_a_conflict_in_the_middle_of_the_message_is_repaired():
    node = make_node(log=old_log(1, 1, 2, 2))
    response = deliver(node, 1, 1, [entry(1, "old2"), entry(3, "x"), entry(3, "y")])
    assert response.match_index == 4
    assert contents(node) == old_log(1, 1) + [entry(3, "x"), entry(3, "y")]


def test_a_conflict_at_the_very_first_entry_replaces_the_whole_log():
    node = make_node(log=old_log(1, 1))
    response = deliver(node, 0, 0, [entry(2, "x")])
    assert response.success is True
    assert contents(node) == [entry(2, "x")]


def test_a_conflict_on_the_last_entry_replaces_only_that_entry():
    node = make_node(log=old_log(1, 1, 2))
    deliver(node, 2, 1, [entry(4, "x"), entry(4, "y")])
    assert contents(node) == old_log(1, 1) + [entry(4, "x"), entry(4, "y")]


@pytest.mark.parametrize(
    "own_terms, prev_log_index, prev_log_term",
    [
        ((), 1, 1),
        ((1,), 2, 1),
        ((1,), 5, 1),
        ((1, 1, 2), 3, 3),
        ((1, 1, 2), 3, 1),
        ((1, 1, 2), 2, 2),
        ((1, 1, 2), 1, 2),
    ],
)
def test_a_message_that_does_not_attach_is_refused(own_terms, prev_log_index, prev_log_term):
    node = make_node(log=old_log(*own_terms))
    response = deliver(node, prev_log_index, prev_log_term, [entry(5, "x")])
    assert response.success is False
    assert response.match_index == 0
    assert response.term == LEADER_TERM
    assert contents(node) == old_log(*own_terms)


def test_a_refused_message_does_not_cut_the_log_either():
    node = make_node(log=old_log(1, 1, 2, 2))
    deliver(node, 3, 3)
    deliver(node, 2, 4, [entry(5, "x")])
    assert contents(node) == old_log(1, 1, 2, 2)


def test_a_leader_that_backs_up_one_step_at_a_time_is_eventually_accepted():
    node = make_node(log=old_log(1, 1, 2, 2))
    leader_log = old_log(1, 1) + [entry(3, "x"), entry(3, "y"), entry(4, "z")]
    assert deliver(node, 4, 3, leader_log[4:]).success is False
    assert deliver(node, 3, 3, leader_log[3:]).success is False
    response = deliver(node, 2, 1, leader_log[2:])
    assert response.success is True
    assert response.match_index == 5
    assert contents(node) == leader_log


def test_a_message_from_an_older_term_is_refused_even_if_it_would_attach():
    node = make_node(log=old_log(1))
    deliver(node, 1, 1, term=5)
    response = deliver(node, 1, 1, [entry(2, "x")], term=3)
    assert response.success is False
    assert response.match_index == 0
    assert response.term == 5
    assert contents(node) == old_log(1)


def test_a_message_from_an_older_term_cannot_cut_the_log():
    node = make_node(log=old_log(1, 1, 4))
    deliver(node, 3, 4, term=5)
    deliver(node, 2, 1, [entry(2, "x")], term=3)
    assert contents(node) == old_log(1, 1, 4)


def test_a_candidate_gives_up_even_when_its_log_does_not_attach():
    node = make_node(log=old_log(1))
    tick_until_election(node)
    assert node.role == Role.CANDIDATE
    response = deliver(node, 3, 1, term=node.current_term)
    assert response.success is False
    assert node.role == Role.FOLLOWER
    assert node.voted_for == "a"


def test_a_message_that_does_not_attach_still_moves_to_the_leaders_term():
    node = make_node(log=old_log(1))
    response = deliver(node, 3, 1, term=7)
    assert response.success is False
    assert node.current_term == 7
    assert node.voted_for is None


def test_a_message_that_does_not_attach_still_restarts_the_election_timer():
    for seed in SEEDS:
        node = make_node(seed, log=old_log(1))
        tick_quietly(node, TIMEOUT - 1)
        assert deliver(node, 3, 1).success is False
        try:
            tick_quietly(node, TIMEOUT - 1)
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: timer was not restarted") from error
        ticks = TIMEOUT - 1 + tick_until_election(node)
        assert TIMEOUT <= ticks <= 2 * TIMEOUT, f"seed {seed}"


def test_an_accepted_message_with_entries_restarts_the_election_timer():
    for seed in SEEDS:
        node = make_node(seed)
        tick_quietly(node, TIMEOUT - 1)
        assert deliver(node, 0, 0, [entry(1, "x")]).success is True
        try:
            tick_quietly(node, TIMEOUT - 1)
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: timer was not restarted") from error


def random_leader_and_follower_logs(rng):
    leader, term = [], 2
    for index in range(1, rng.randint(0, 8) + 1):
        term += 2 * rng.randint(0, 1)
        leader.append(entry(term, f"leader{index}"))

    shared = rng.randint(0, len(leader))
    follower = list(leader[:shared])
    term = (follower[-1].term if follower else 0) + 1
    term += term % 2 == 0
    for index in range(shared + 1, shared + rng.randint(0, 4) + 1):
        term += 2 * rng.randint(0, 1)
        follower.append(entry(term, f"follower{index}"))
    return leader, follower


def expected_log(follower, leader, prev_log_index, sent):
    attaches = prev_log_index <= len(follower) and (
        prev_log_index == 0 or follower[prev_log_index - 1].term == leader[prev_log_index - 1].term
    )
    if not attaches:
        return False, list(follower)
    result = list(follower)
    for offset, new in enumerate(sent):
        position = prev_log_index + offset
        if position < len(result) and result[position].term != new.term:
            del result[position:]
        if position >= len(result):
            result.append(new)
    return True, result


def test_random_messages_follow_the_rule():
    for seed in range(400):
        rng = random.Random(seed)
        leader, follower = random_leader_and_follower_logs(rng)
        node = make_node(log=follower)
        for _ in range(6):
            before = contents(node)
            prev_log_index = rng.randint(0, len(leader))
            sent = leader[prev_log_index : prev_log_index + rng.randint(0, 4)]
            prev_log_term = leader[prev_log_index - 1].term if prev_log_index else 0
            success, after = expected_log(before, leader, prev_log_index, sent)

            response = deliver(node, prev_log_index, prev_log_term, sent)
            context = f"seed {seed}: follower {before}, prev {prev_log_index}, sent {sent}"
            assert response.success is success, context
            assert response.match_index == (prev_log_index + len(sent) if success else 0), context
            assert contents(node) == after, context


def test_backing_up_until_accepted_makes_the_follower_equal_to_the_leader():
    for seed in range(400):
        rng = random.Random(seed)
        leader, follower = random_leader_and_follower_logs(rng)
        node = make_node(log=follower)
        prev_log_index = len(leader)
        while True:
            prev_log_term = leader[prev_log_index - 1].term if prev_log_index else 0
            response = deliver(node, prev_log_index, prev_log_term, leader[prev_log_index:])
            if response.success:
                break
            assert prev_log_index > 0, f"seed {seed}: refused even at the start of the log"
            prev_log_index -= 1
        assert response.match_index == len(leader), f"seed {seed}"
        assert contents(node)[: len(leader)] == leader, f"seed {seed}"
