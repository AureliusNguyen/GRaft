"""A node that hears nothing times out, becomes a candidate and asks every peer for its vote."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import RequestVote
from graft.raft.node import RaftNode, Role, Settings

TIMEOUT = 10
HEARTBEAT = 3
SEEDS = range(200)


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


def tick_until_election(node):
    term_before = node.current_term
    for ticks in range(1, 2 * TIMEOUT + 2):
        messages = node.tick()
        if messages or node.current_term != term_before:
            return ticks, messages
    pytest.fail(f"no election after {2 * TIMEOUT + 1} ticks")


def test_request_vote_exposes_its_fields():
    message = RequestVote(sender="a", receiver="b", term=3, last_log_index=7, last_log_term=2)
    assert message.sender == "a"
    assert message.receiver == "b"
    assert message.term == 3
    assert message.last_log_index == 7
    assert message.last_log_term == 2


def test_request_votes_compare_by_value():
    first = RequestVote(sender="a", receiver="b", term=3, last_log_index=7, last_log_term=2)
    same = RequestVote(sender="a", receiver="b", term=3, last_log_index=7, last_log_term=2)
    other = RequestVote(sender="a", receiver="c", term=3, last_log_index=7, last_log_term=2)
    assert first == same
    assert first != other


def test_request_vote_is_immutable():
    message = RequestVote(sender="a", receiver="b", term=3, last_log_index=7, last_log_term=2)
    with pytest.raises(AttributeError):
        message.term = 4


def test_new_node_is_a_follower():
    assert make_node().role == Role.FOLLOWER


def test_new_node_is_in_term_zero():
    assert make_node().current_term == 0


def test_new_node_has_voted_for_nobody():
    assert make_node().voted_for is None


def test_new_node_has_an_empty_log():
    assert make_node().log.last_index == 0


def test_new_node_remembers_its_id_and_peers():
    node = make_node(node_id="n1", peers=("n2", "n3", "n4", "n5"))
    assert node.node_id == "n1"
    assert sorted(node.peers) == ["n2", "n3", "n4", "n5"]


def test_there_are_exactly_four_roles():
    assert {role.name for role in Role} == {"FOLLOWER", "PRE_CANDIDATE", "CANDIDATE", "LEADER"}


def test_nothing_happens_before_the_minimum_timeout():
    for seed in SEEDS:
        node = make_node(seed)
        for tick in range(1, TIMEOUT):
            assert node.tick() == [], f"seed {seed}, tick {tick}"
            assert node.role == Role.FOLLOWER, f"seed {seed}, tick {tick}"
            assert node.current_term == 0, f"seed {seed}, tick {tick}"
            assert node.voted_for is None, f"seed {seed}, tick {tick}"


def test_election_starts_between_one_and_two_timeouts():
    for seed in SEEDS:
        ticks, _ = tick_until_election(make_node(seed))
        assert TIMEOUT <= ticks <= 2 * TIMEOUT, f"seed {seed}"


def test_election_makes_the_node_a_candidate():
    node = make_node()
    tick_until_election(node)
    assert node.role == Role.CANDIDATE


def test_election_moves_to_term_one():
    node = make_node()
    tick_until_election(node)
    assert node.current_term == 1


def test_candidate_votes_for_itself():
    node = make_node(node_id="n1", peers=("n2", "n3"))
    tick_until_election(node)
    assert node.voted_for == "n1"


def test_election_does_not_touch_the_log():
    node = make_node()
    tick_until_election(node)
    assert node.log.last_index == 0


@pytest.mark.parametrize("peers", [("b", "c"), ("b", "c", "d", "e"), ("b",)])
def test_candidate_asks_every_peer_exactly_once(peers):
    node = make_node(peers=peers)
    _, messages = tick_until_election(node)
    assert sorted(message.receiver for message in messages) == sorted(peers)


def test_candidate_does_not_ask_itself():
    node = make_node(node_id="a", peers=("b", "c"))
    _, messages = tick_until_election(node)
    assert "a" not in [message.receiver for message in messages]


def test_request_votes_on_an_empty_log():
    node = make_node(node_id="a", peers=("b", "c"))
    _, messages = tick_until_election(node)
    expected = [
        RequestVote(sender="a", receiver="b", term=1, last_log_index=0, last_log_term=0),
        RequestVote(sender="a", receiver="c", term=1, last_log_index=0, last_log_term=0),
    ]
    assert sorted(messages, key=lambda message: message.receiver) == expected


def test_request_votes_describe_the_end_of_the_log():
    node = make_node(node_id="a", peers=("b", "c"))
    tick_until_election(node)
    tick_until_election(node)
    for term in (1, 1, 2, 2):
        node.log.append(LogEntry(term, "cmd"))
    _, messages = tick_until_election(node)
    expected = [
        RequestVote(sender="a", receiver="b", term=3, last_log_index=4, last_log_term=2),
        RequestVote(sender="a", receiver="c", term=3, last_log_index=4, last_log_term=2),
    ]
    assert sorted(messages, key=lambda message: message.receiver) == expected


def test_candidate_times_out_again_and_starts_a_new_election():
    for seed in SEEDS:
        node = make_node(seed, node_id="a", peers=("b", "c"))
        tick_until_election(node)
        ticks, messages = tick_until_election(node)
        assert TIMEOUT <= ticks <= 2 * TIMEOUT, f"seed {seed}"
        assert node.role == Role.CANDIDATE
        assert node.current_term == 2
        assert node.voted_for == "a"
        assert sorted(message.receiver for message in messages) == ["b", "c"]
        assert {message.term for message in messages} == {2}


def test_candidate_is_quiet_between_elections():
    for seed in SEEDS:
        node = make_node(seed)
        tick_until_election(node)
        for tick in range(1, TIMEOUT):
            assert node.tick() == [], f"seed {seed}, tick {tick}"
            assert node.current_term == 1, f"seed {seed}, tick {tick}"


def test_term_goes_up_by_one_per_election():
    node = make_node()
    for expected_term in range(1, 8):
        tick_until_election(node)
        assert node.current_term == expected_term


def test_timeouts_cover_the_whole_range_including_both_ends():
    observed = {tick_until_election(make_node(seed))[0] for seed in SEEDS}
    assert observed == set(range(TIMEOUT, 2 * TIMEOUT + 1))


def test_a_new_timeout_is_drawn_for_every_election():
    differing = 0
    for seed in SEEDS:
        node = make_node(seed)
        first, _ = tick_until_election(node)
        second, _ = tick_until_election(node)
        differing += first != second
    assert differing > len(SEEDS) // 2


def test_same_seed_gives_the_same_timeouts():
    for seed in range(30):
        first, second = make_node(seed), make_node(seed)
        for _ in range(3):
            assert tick_until_election(first)[0] == tick_until_election(second)[0], f"seed {seed}"


def test_nodes_keep_separate_timers():
    waiting, ticking = make_node(seed=1), make_node(seed=2)
    tick_until_election(ticking)
    assert waiting.role == Role.FOLLOWER
    assert waiting.current_term == 0
