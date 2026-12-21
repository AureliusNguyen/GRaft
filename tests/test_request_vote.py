"""A node grants its vote at most once per term, and only to a candidate whose log is up to date."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import RequestVote, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings

TIMEOUT = 10
HEARTBEAT = 3
SEEDS = range(200)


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


def request(sender="b", receiver="a", term=1, last_log_index=0, last_log_term=0):
    return RequestVote(
        sender=sender,
        receiver=receiver,
        term=term,
        last_log_index=last_log_index,
        last_log_term=last_log_term,
    )


def ask(node, **fields):
    replies = node.handle_request_vote(request(receiver=node.node_id, **fields))
    assert len(replies) == 1
    return replies[0]


def tick_quietly(node, ticks):
    for tick in range(1, ticks + 1):
        assert node.tick() == [], f"unexpected election on tick {tick}"


def tick_until_election(node):
    term_before = node.current_term
    for ticks in range(1, 3 * TIMEOUT + 2):
        if node.tick() or node.current_term != term_before:
            return ticks
    pytest.fail(f"no election after {3 * TIMEOUT + 1} ticks")


def make_candidate(seed=0, log_terms=()):
    node = make_node(seed, log_terms=log_terms)
    tick_until_election(node)
    assert node.role == Role.CANDIDATE
    return node


def test_reply_exposes_its_fields():
    reply = RequestVoteResponse(sender="a", receiver="b", term=3, vote_granted=True)
    assert reply.sender == "a"
    assert reply.receiver == "b"
    assert reply.term == 3
    assert reply.vote_granted is True


def test_replies_compare_by_value():
    first = RequestVoteResponse(sender="a", receiver="b", term=3, vote_granted=True)
    same = RequestVoteResponse(sender="a", receiver="b", term=3, vote_granted=True)
    other = RequestVoteResponse(sender="a", receiver="b", term=3, vote_granted=False)
    assert first == same
    assert first != other


def test_reply_is_immutable():
    reply = RequestVoteResponse(sender="a", receiver="b", term=3, vote_granted=True)
    with pytest.raises(AttributeError):
        reply.vote_granted = False


def test_fresh_follower_grants_its_vote():
    node = make_node(node_id="a")
    replies = node.handle_request_vote(request(sender="b", receiver="a", term=1))
    assert replies == [RequestVoteResponse(sender="a", receiver="b", term=1, vote_granted=True)]


def test_granting_records_who_got_the_vote():
    node = make_node()
    ask(node, sender="c", term=1)
    assert node.voted_for == "c"


def test_granting_moves_to_the_candidates_term():
    node = make_node()
    reply = ask(node, sender="b", term=4)
    assert node.current_term == 4
    assert reply.term == 4


def test_granting_keeps_the_node_a_follower():
    node = make_node()
    ask(node, sender="b", term=1)
    assert node.role == Role.FOLLOWER


def test_reply_goes_back_to_whoever_asked():
    node = make_node(node_id="a")
    reply = ask(node, sender="c", term=1)
    assert (reply.sender, reply.receiver) == ("a", "c")


def test_voting_does_not_touch_the_log():
    node = make_node(log_terms=(1, 1))
    ask(node, sender="b", term=2, last_log_index=2, last_log_term=1)
    assert node.log.last_index == 2


def test_second_candidate_in_the_same_term_is_refused():
    node = make_node()
    ask(node, sender="b", term=1)
    reply = ask(node, sender="c", term=1)
    assert reply.vote_granted is False
    assert reply.term == 1
    assert node.voted_for == "b"


def test_same_candidate_asking_again_is_granted_again():
    node = make_node()
    ask(node, sender="b", term=1)
    reply = ask(node, sender="b", term=1)
    assert reply.vote_granted is True
    assert node.voted_for == "b"


def test_a_new_term_gives_a_new_vote():
    node = make_node()
    ask(node, sender="b", term=1)
    reply = ask(node, sender="c", term=2)
    assert reply.vote_granted is True
    assert node.voted_for == "c"
    assert node.current_term == 2


def test_vote_stays_spent_for_the_whole_term():
    node = make_node()
    ask(node, sender="b", term=3)
    for _ in range(3):
        assert ask(node, sender="c", term=3).vote_granted is False
    assert node.voted_for == "b"


def test_request_from_an_older_term_is_refused():
    node = make_node()
    ask(node, sender="b", term=3)
    reply = ask(node, sender="c", term=2)
    assert reply.vote_granted is False


def test_refusal_of_an_older_term_reports_the_current_term():
    node = make_node()
    ask(node, sender="b", term=3)
    reply = ask(node, sender="c", term=2)
    assert reply.term == 3


def test_request_from_an_older_term_changes_nothing():
    node = make_node()
    ask(node, sender="b", term=3)
    ask(node, sender="c", term=2)
    assert node.current_term == 3
    assert node.voted_for == "b"
    assert node.role == Role.FOLLOWER


def test_older_term_is_refused_even_with_a_free_vote_and_a_better_log():
    node = make_node(log_terms=(1,))
    assert ask(node, sender="b", term=3).vote_granted is False
    assert node.voted_for is None
    reply = ask(node, sender="c", term=2, last_log_index=9, last_log_term=2)
    assert reply.vote_granted is False
    assert reply.term == 3
    assert node.voted_for is None
    assert node.current_term == 3


@pytest.mark.parametrize(
    "own_log_terms, last_log_index, last_log_term, granted",
    [
        ((), 0, 0, True),
        ((), 3, 2, True),
        ((1, 1), 0, 0, False),
        ((1, 1), 1, 1, False),
        ((1, 1), 2, 1, True),
        ((1, 1), 3, 1, True),
        ((1, 1, 1), 1, 2, True),
        ((1, 1, 1), 3, 2, True),
        ((1, 2), 5, 1, False),
        ((1, 2), 2, 1, False),
        ((1, 2), 1, 2, False),
        ((1, 2), 2, 2, True),
        ((2,), 1, 3, True),
        ((1, 1, 3), 2, 3, False),
        ((1, 1, 3), 9, 2, False),
    ],
)
def test_vote_depends_on_whose_log_is_more_up_to_date(
    own_log_terms, last_log_index, last_log_term, granted
):
    node = make_node(log_terms=own_log_terms)
    reply = ask(
        node, sender="b", term=10, last_log_index=last_log_index, last_log_term=last_log_term
    )
    assert reply.vote_granted is granted
    assert node.voted_for == ("b" if granted else None)


def test_refusal_for_a_stale_log_still_moves_to_the_higher_term():
    node = make_node(log_terms=(1, 1))
    reply = ask(node, sender="b", term=7)
    assert reply.vote_granted is False
    assert reply.term == 7
    assert node.current_term == 7


def test_refusal_for_a_stale_log_keeps_the_vote_free_for_a_better_candidate():
    node = make_node(log_terms=(1, 1))
    assert ask(node, sender="b", term=5).vote_granted is False
    reply = ask(node, sender="c", term=5, last_log_index=2, last_log_term=1)
    assert reply.vote_granted is True
    assert node.voted_for == "c"


def test_higher_term_alone_does_not_earn_the_vote():
    node = make_node(log_terms=(1, 2))
    ask(node, sender="b", term=3, last_log_index=2, last_log_term=2)
    reply = ask(node, sender="c", term=9, last_log_index=1, last_log_term=1)
    assert reply.vote_granted is False
    assert node.voted_for is None


def test_candidate_refuses_a_rival_in_the_same_term():
    node = make_candidate()
    reply = ask(node, sender="b", term=1)
    assert reply.vote_granted is False
    assert reply.term == 1


def test_candidate_stays_candidate_after_refusing_a_rival():
    node = make_candidate()
    ask(node, sender="b", term=1)
    assert node.role == Role.CANDIDATE
    assert node.current_term == 1
    assert node.voted_for == "a"


def test_candidate_steps_down_for_a_higher_term():
    node = make_candidate()
    reply = ask(node, sender="b", term=2)
    assert node.role == Role.FOLLOWER
    assert node.current_term == 2
    assert reply.vote_granted is True
    assert node.voted_for == "b"


def test_candidate_steps_down_for_a_higher_term_even_when_it_refuses():
    node = make_candidate(log_terms=(1,))
    reply = ask(node, sender="b", term=6)
    assert reply.vote_granted is False
    assert reply.term == 6
    assert node.role == Role.FOLLOWER
    assert node.current_term == 6
    assert node.voted_for is None


def test_candidate_ignores_a_rival_from_an_older_term():
    node = make_candidate()
    tick_until_election(node)
    reply = ask(node, sender="b", term=1)
    assert reply.vote_granted is False
    assert reply.term == 2
    assert node.role == Role.CANDIDATE
    assert node.voted_for == "a"


def test_granting_a_vote_restarts_the_election_timer():
    for seed in SEEDS:
        node = make_node(seed)
        tick_quietly(node, TIMEOUT - 1)
        assert ask(node, sender="b", term=1).vote_granted is True
        try:
            tick_quietly(node, TIMEOUT - 1)
        except AssertionError as error:
            raise AssertionError(f"seed {seed}: timer was not restarted") from error
        assert node.role == Role.FOLLOWER
        ticks = TIMEOUT - 1 + tick_until_election(node)
        assert TIMEOUT <= ticks <= 2 * TIMEOUT, f"seed {seed}"


def test_refusing_for_a_stale_log_does_not_restart_the_timer():
    for seed in SEEDS:
        node = make_node(seed, log_terms=(1,))
        tick_quietly(node, TIMEOUT - 1)
        assert ask(node, sender="b", term=1).vote_granted is False
        ticks = TIMEOUT - 1 + tick_until_election(node)
        assert TIMEOUT <= ticks <= 2 * TIMEOUT, f"seed {seed}"


def test_refusing_an_older_term_does_not_restart_the_timer():
    for seed in SEEDS:
        node = make_node(seed)
        ask(node, sender="b", term=5)
        tick_quietly(node, TIMEOUT - 1)
        assert ask(node, sender="c", term=2).vote_granted is False
        ticks = TIMEOUT - 1 + tick_until_election(node)
        assert TIMEOUT <= ticks <= 2 * TIMEOUT, f"seed {seed}"


def test_refusing_a_spent_vote_does_not_restart_the_timer():
    for seed in SEEDS:
        node = make_node(seed)
        ask(node, sender="b", term=1)
        tick_quietly(node, TIMEOUT - 1)
        assert ask(node, sender="c", term=1).vote_granted is False
        ticks = TIMEOUT - 1 + tick_until_election(node)
        assert TIMEOUT <= ticks <= 2 * TIMEOUT, f"seed {seed}"


def test_stepping_down_without_granting_does_not_restart_the_timer():
    for seed in SEEDS:
        node = make_candidate(seed, log_terms=(1,))
        tick_quietly(node, TIMEOUT - 1)
        assert ask(node, sender="b", term=6).vote_granted is False
        ticks = TIMEOUT - 1 + tick_until_election(node)
        assert TIMEOUT <= ticks <= 2 * TIMEOUT, f"seed {seed}"
        assert node.current_term == 7


def test_follower_that_voted_still_runs_for_election_later():
    node = make_node(node_id="a", peers=("b", "c"))
    ask(node, sender="b", term=4)
    term_before = node.current_term
    messages = []
    for _ in range(2 * TIMEOUT):
        if node.current_term == term_before:
            messages = node.tick()
    assert node.role == Role.CANDIDATE
    assert node.current_term == 5
    assert node.voted_for == "a"
    assert sorted(message.receiver for message in messages) == ["b", "c"]
    assert {message.term for message in messages} == {5}
