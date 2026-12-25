"""A cluster changes its members one node at a time through a configuration entry in the log, and each node follows the newest one it holds."""

import json
import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import (
    AppendEntries,
    AppendEntriesResponse,
    InstallSnapshot,
    PreVote,
    PreVoteResponse,
    RequestVote,
    RequestVoteResponse,
)
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.persistence.base import SavedState
from tests.snapshots import install_whole

TIMEOUT = 10
HEARTBEAT = 3


def configuration(*members):
    return {"op": "configuration", "members": list(members)}


def make_node(node_id="a", peers=("b", "c"), non_voters=("d", "e"), **options):
    return RaftNode(
        Settings(
            node_id=node_id,
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
            non_voters=[other for other in non_voters if other != node_id and other not in peers],
            **options,
        ),
        rng=random.Random(0),
    )


def restored(commands=(), term=1, node_id="a", peers=("b", "c"), snapshot_index=0, snapshot_term=0, snapshot=None, **options):
    node = make_node(node_id, peers, **options)
    held = tuple(LogEntry(1, command) for command in commands)
    node.restore(SavedState(term, None, held, snapshot_index, snapshot_term, snapshot))
    return node


def run_out_the_timer(node):
    for _ in range(2 * TIMEOUT + 1):
        sent = node.tick()
        if sent:
            return sent
    return []


def elect(node, *voters):
    run_out_the_timer(node)
    assert node.role == Role.CANDIDATE
    for voter in voters or node.peers[:1]:
        node.handle(RequestVoteResponse(sender=voter, receiver=node.node_id, term=node.current_term, vote_granted=True))
    assert node.role == Role.LEADER
    return node


def acknowledge(leader, peer, match_index=None, heartbeat_round=0):
    match_index = leader.log.last_index if match_index is None else match_index
    return leader.handle(
        AppendEntriesResponse(
            sender=peer,
            receiver=leader.node_id,
            term=leader.current_term,
            success=True,
            match_index=match_index,
            heartbeat_round=heartbeat_round,
        )
    )


def settled_leader(peers=("b", "c")):
    leader = elect(make_node(peers=peers))
    for peer in leader.peers:
        acknowledge(leader, peer)
    assert leader.commit_index == leader.log.last_index == 1
    return leader


def heartbeat(leader):
    sent = []
    while not sent:
        sent = leader.tick()
    return {message.receiver: message for message in sent}


def give(node, *commands, sender="b", term=1, leader_commit=0):
    sent = tuple(LogEntry(term, command) for command in commands)
    [reply] = node.handle(
        AppendEntries(
            sender=sender,
            receiver=node.node_id,
            term=term,
            prev_log_index=node.log.last_index,
            prev_log_term=node.log.last_term,
            entries=sent,
            leader_commit=leader_commit,
        )
    )
    assert reply.success is True
    return reply


def test_a_node_starts_with_itself_and_its_peers_as_members():
    node = make_node()
    assert sorted(node.members) == ["a", "b", "c"]
    assert list(node.peers) == ["b", "c"]
    assert node.configuration_index == 0


def test_a_joining_node_is_not_a_member_until_the_log_says_so():
    node = make_node("d", peers=("a", "b", "c"), joining=True)
    assert sorted(node.members) == ["a", "b", "c"]
    assert list(node.peers) == ["a", "b", "c"]
    assert node.configuration_index == 0


def test_a_node_works_as_before_when_it_is_told_of_no_other_nodes():
    node = RaftNode(
        Settings(
            node_id="a",
            peers=["b", "c"],
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
        ),
        rng=random.Random(0),
    )
    assert sorted(node.members) == ["a", "b", "c"]
    assert node.handle(RequestVote(sender="d", receiver="a", term=5, last_log_index=0, last_log_term=0)) == []
    assert node.current_term == 0


def test_a_node_that_is_not_a_member_never_starts_an_election():
    for options in ({}, {"pre_vote": True}):
        node = make_node("d", peers=("a", "b", "c"), joining=True, **options)
        for _ in range(20 * TIMEOUT):
            assert node.tick() == []
        assert (node.role, node.current_term, node.voted_for) == (Role.FOLLOWER, 0, None)


def test_a_joining_node_takes_entries_from_the_leader():
    node = make_node("d", peers=("a", "b", "c"), joining=True)
    reply = give(node, None, {"op": "set", "key": "x", "value": 1}, sender="a")
    assert reply.match_index == 2
    assert (node.leader_id, node.log.last_index) == ("a", 2)


def test_a_node_that_is_not_the_leader_cannot_change_the_configuration():
    node = make_node()
    assert node.propose_configuration(["a", "b", "c", "d"]) is None
    assert node.log.last_index == 0
    assert sorted(node.members) == ["a", "b", "c"]


def test_adding_a_node_writes_a_configuration_entry_and_takes_effect_at_once():
    leader = settled_leader()
    assert leader.propose_configuration(["a", "b", "c", "d"]) == 2
    assert leader.log.entry_at(2) == LogEntry(leader.current_term, configuration("a", "b", "c", "d"))
    assert leader.members == ["a", "b", "c", "d"]
    assert list(leader.peers) == ["b", "c", "d"]
    assert leader.configuration_index == 2
    assert leader.commit_index == 1
    assert leader.role == Role.LEADER


def test_the_new_node_is_sent_the_whole_log_from_its_start():
    leader = settled_leader()
    leader.propose_configuration(["a", "b", "c", "d"])
    to_new = heartbeat(leader)["d"]
    assert isinstance(to_new, AppendEntries)
    assert (to_new.prev_log_index, to_new.prev_log_term) == (0, 0)
    assert to_new.entries == tuple(leader.log.entries_from(1))
    assert set(heartbeat(leader)) == {"b", "c", "d"}


def test_a_new_node_behind_a_snapshot_is_sent_the_snapshot():
    leader = settled_leader()
    for value in range(4):
        leader.propose({"op": "set", "key": "k", "value": value})
    for peer in ("b", "c"):
        acknowledge(leader, peer)
    leader.log.mark_saved()
    leader.compact(4, {"last_applied": 4, "data": {"k": 2}, "requests": {}})
    leader.propose_configuration(["a", "b", "c", "d"])
    first = heartbeat(leader)["d"]
    assert isinstance(first, AppendEntries) and first.prev_log_index == 4
    [second] = leader.handle(AppendEntriesResponse(sender="d", receiver="a", term=leader.current_term, success=False, match_index=0))
    assert isinstance(second, InstallSnapshot)
    assert second.snapshot_index == 4
    assert json.loads(second.data)["members"] == ["a", "b", "c"]


def test_with_four_members_three_must_hold_an_entry_before_it_is_committed():
    leader = settled_leader()
    leader.propose_configuration(["a", "b", "c", "d"])
    acknowledge(leader, "b")
    assert leader.commit_index == 1
    acknowledge(leader, "d")
    assert leader.commit_index == 2


def test_the_new_node_counts_toward_the_majority_right_away():
    leader = settled_leader()
    leader.propose_configuration(["a", "b", "c", "d"])
    acknowledge(leader, "d")
    assert leader.commit_index == 1
    acknowledge(leader, "c")
    assert leader.commit_index == 2


def test_removing_a_node_takes_effect_at_once_and_it_is_sent_nothing_more():
    leader = settled_leader()
    assert leader.propose_configuration(["a", "b"]) == 2
    assert leader.members == ["a", "b"]
    assert list(leader.peers) == ["b"]
    assert set(heartbeat(leader)) == {"b"}


def test_a_removed_node_no_longer_counts_and_its_replies_are_ignored():
    leader = settled_leader()
    leader.propose_configuration(["a", "b"])
    assert acknowledge(leader, "c") == []
    assert leader.commit_index == 1
    assert leader.handle(AppendEntriesResponse(sender="c", receiver="a", term=99, success=False, match_index=0)) == []
    assert leader.current_term < 99 and leader.role == Role.LEADER
    acknowledge(leader, "b")
    assert leader.commit_index == 2


def test_with_two_members_both_must_hold_an_entry():
    leader = settled_leader()
    leader.propose_configuration(["a", "b"])
    acknowledge(leader, "b")
    index = leader.propose({"op": "set", "key": "x", "value": 1})
    assert leader.commit_index == index - 1
    acknowledge(leader, "b")
    assert leader.commit_index == index


def test_a_cluster_can_shrink_to_a_single_node_that_commits_alone():
    leader = settled_leader(peers=("b",))
    leader.propose_configuration(["a"])
    assert leader.commit_index == 2
    assert leader.propose({"op": "set", "key": "x", "value": 1}) == 3
    assert leader.commit_index == 3


@pytest.mark.parametrize(
    "members",
    [
        ["a", "b", "c"],
        ["c", "b", "a"],
        ["a", "b", "c", "d", "e"],
        ["a"],
        ["a", "b", "d"],
        ["a", "b", "c", "c"],
        ["a", "b", "c", "d", "d"],
        ["a", "b", "c", ""],
        ["a", "b", "c", 4],
        ["a", "b", "c", None],
        [],
        "abcd",
        None,
        {"a": 1, "b": 2, "c": 3, "d": 4},
    ],
)
def test_a_change_that_is_not_exactly_one_node_added_or_removed_is_refused(members):
    leader = settled_leader()
    with pytest.raises(ValueError):
        leader.propose_configuration(members)
    assert leader.log.last_index == 1
    assert leader.members == ["a", "b", "c"]
    assert leader.configuration_index == 0
    assert leader.log.unsaved_from == 1 or leader.log.unsaved_from is None


def test_the_last_member_cannot_be_removed():
    leader = settled_leader(peers=("b",))
    leader.propose_configuration(["a"])
    with pytest.raises(ValueError):
        leader.propose_configuration([])
    assert leader.members == ["a"]


def test_a_second_change_is_refused_until_the_first_is_committed():
    leader = settled_leader()
    leader.propose_configuration(["a", "b", "c", "d"])
    with pytest.raises(ValueError):
        leader.propose_configuration(["a", "b", "c", "d", "e"])
    with pytest.raises(ValueError):
        leader.propose_configuration(["a", "b", "c"])
    assert leader.log.last_index == 2
    acknowledge(leader, "b")
    acknowledge(leader, "c")
    assert leader.commit_index == 2
    assert leader.propose_configuration(["a", "b", "c", "d", "e"]) == 3
    assert leader.members == ["a", "b", "c", "d", "e"]


def test_a_new_leader_cannot_change_the_configuration_before_it_committed_an_entry_of_its_own_term():
    leader = elect(make_node())
    assert leader.commit_index == 0
    with pytest.raises(ValueError):
        leader.propose_configuration(["a", "b", "c", "d"])
    assert leader.log.last_index == 1
    acknowledge(leader, "b")
    assert leader.propose_configuration(["a", "b", "c", "d"]) == 2


def test_ordinary_commands_are_still_taken_while_a_change_is_in_progress():
    leader = settled_leader()
    leader.propose_configuration(["a", "b", "c", "d"])
    assert leader.propose({"op": "set", "key": "x", "value": 1}) == 3
    acknowledge(leader, "b")
    acknowledge(leader, "c")
    assert leader.commit_index == 3


def test_a_follower_uses_a_new_configuration_as_soon_as_it_holds_it():
    follower = make_node("b", peers=("a", "c"))
    give(follower, None, configuration("a", "b", "c", "d"), sender="a")
    assert follower.commit_index == 0
    assert follower.members == ["a", "b", "c", "d"]
    assert list(follower.peers) == ["a", "c", "d"]
    assert follower.configuration_index == 2


def test_a_follower_goes_back_to_the_older_configuration_when_the_newer_entry_is_cut():
    follower = make_node("b", peers=("a", "c"))
    give(follower, None, configuration("a", "b", "c", "d"), {"op": "set", "key": "x", "value": 1}, sender="a")
    assert follower.members == ["a", "b", "c", "d"]
    [reply] = follower.handle(
        AppendEntries(
            sender="c", receiver="b", term=2, prev_log_index=1, prev_log_term=1, entries=(LogEntry(2, None),), leader_commit=0
        )
    )
    assert reply.success is True
    assert sorted(follower.members) == ["a", "b", "c"]
    assert list(follower.peers) == ["a", "c"]
    assert follower.configuration_index == 0


def test_cutting_the_newest_of_two_configurations_goes_back_to_the_one_before():
    follower = make_node("b", peers=("a", "c"))
    give(follower, None, configuration("a", "b", "c", "d"), configuration("a", "b", "c", "d", "e"), sender="a")
    assert follower.configuration_index == 3
    follower.handle(
        AppendEntries(
            sender="a", receiver="b", term=2, prev_log_index=2, prev_log_term=1, entries=(LogEntry(2, None),), leader_commit=0
        )
    )
    assert follower.members == ["a", "b", "c", "d"]
    assert follower.configuration_index == 2


def test_the_newest_of_several_configurations_is_the_one_in_use():
    follower = make_node("b", peers=("a", "c"))
    give(follower, configuration("a", "b", "c", "d"), {"op": "set", "key": "x", "value": 1}, configuration("a", "b", "d"), sender="a")
    assert follower.members == ["a", "b", "d"]
    assert follower.configuration_index == 3


def test_a_command_that_only_looks_like_a_configuration_changes_nothing():
    follower = make_node("b", peers=("a", "c"))
    give(
        follower,
        {"op": "configuration"},
        {"op": "configuration", "members": []},
        {"op": "configuration", "members": "abc"},
        {"op": "configuration", "members": ["a", 2]},
        {"op": "set", "key": "members", "value": ["x", "y"]},
        "configuration",
        sender="a",
    )
    assert sorted(follower.members) == ["a", "b", "c"]
    assert follower.configuration_index == 0


def test_a_joining_node_becomes_a_member_when_it_receives_the_configuration_that_names_it():
    node = make_node("d", peers=("a", "b", "c"), joining=True)
    give(node, None, configuration("a", "b", "c", "d"), sender="a")
    assert node.members == ["a", "b", "c", "d"]
    assert list(node.peers) == ["a", "b", "c"]
    requests = run_out_the_timer(node)
    assert node.role == Role.CANDIDATE
    assert sorted(request.receiver for request in requests) == ["a", "b", "c"]


def test_in_a_cluster_of_four_a_candidate_needs_three_votes():
    node = make_node("b", peers=("a", "c"))
    give(node, None, configuration("a", "b", "c", "d"), sender="a")
    run_out_the_timer(node)
    term = node.current_term
    node.handle(RequestVoteResponse(sender="d", receiver="b", term=term, vote_granted=True))
    assert node.role == Role.CANDIDATE
    node.handle(RequestVoteResponse(sender="c", receiver="b", term=term, vote_granted=True))
    assert node.role == Role.LEADER
    assert set(heartbeat(node)) == {"a", "c", "d"}


def test_in_a_cluster_of_four_a_pre_vote_needs_three_grants():
    node = make_node("b", peers=("a", "c"), pre_vote=True)
    give(node, None, configuration("a", "b", "c", "d"), sender="a")
    asked = run_out_the_timer(node)
    assert sorted(message.receiver for message in asked) == ["a", "c", "d"] and isinstance(asked[0], PreVote)
    term = node.current_term + 1
    node.handle(PreVoteResponse(sender="d", receiver="b", term=term, vote_granted=True))
    assert node.role == Role.PRE_CANDIDATE
    node.handle(PreVoteResponse(sender="a", receiver="b", term=term, vote_granted=True))
    assert node.role == Role.CANDIDATE


def test_in_a_cluster_of_four_a_read_needs_three_nodes_to_confirm_the_round():
    leader = settled_leader()
    leader.propose_configuration(["a", "b", "c", "d"])
    for peer in ("b", "c", "d"):
        acknowledge(leader, peer)
    heartbeat_round = leader.start_read()
    acknowledge(leader, "b", heartbeat_round=heartbeat_round)
    assert leader.confirmed_round() < heartbeat_round
    acknowledge(leader, "d", heartbeat_round=heartbeat_round)
    assert leader.confirmed_round() == heartbeat_round


def test_a_leader_that_removes_itself_keeps_leading_until_the_change_is_committed():
    leader = settled_leader()
    assert leader.propose_configuration(["b", "c"]) == 2
    assert leader.role == Role.LEADER
    assert leader.members == ["b", "c"] and list(leader.peers) == ["b", "c"]
    assert set(heartbeat(leader)) == {"b", "c"}
    acknowledge(leader, "b")
    assert leader.role == Role.LEADER and leader.commit_index == 1
    assert leader.propose({"op": "set", "key": "x", "value": 1}) == 3


def test_a_leader_that_removed_itself_does_not_count_itself_and_steps_down_once_committed():
    leader = settled_leader()
    leader.propose_configuration(["b", "c"])
    acknowledge(leader, "b")
    assert leader.commit_index == 1
    acknowledge(leader, "c")
    assert leader.commit_index == 2
    assert (leader.role, leader.leader_id) == (Role.FOLLOWER, None)
    assert leader.propose({"op": "set", "key": "x", "value": 1}) is None
    for _ in range(20 * TIMEOUT):
        assert leader.tick() == []
    assert leader.role == Role.FOLLOWER


def test_a_follower_that_learns_it_was_removed_stops_asking_for_votes():
    follower = make_node("c", peers=("a", "b"))
    give(follower, None, configuration("a", "b"), sender="a")
    assert follower.members == ["a", "b"]
    for _ in range(20 * TIMEOUT):
        assert follower.tick() == []
    assert (follower.role, follower.current_term) == (Role.FOLLOWER, 1)


def test_a_removed_node_still_answers_the_members_it_knows():
    follower = make_node("c", peers=("a", "b"))
    give(follower, None, configuration("a", "b"), sender="a")
    [vote] = follower.handle(RequestVote(sender="b", receiver="c", term=5, last_log_index=2, last_log_term=1))
    assert vote.vote_granted is True


def test_restoring_a_log_with_a_configuration_entry_restores_the_members():
    node = restored([None, configuration("a", "b", "c", "d"), {"op": "set", "key": "x", "value": 1}])
    assert node.members == ["a", "b", "c", "d"]
    assert list(node.peers) == ["b", "c", "d"]
    assert node.configuration_index == 2


def test_restoring_a_log_without_a_configuration_entry_keeps_the_starting_members():
    node = restored([None, {"op": "set", "key": "x", "value": 1}])
    assert sorted(node.members) == ["a", "b", "c"]
    assert node.configuration_index == 0


def test_restoring_a_joining_node_makes_it_a_member_if_its_log_says_so():
    node = restored([None, configuration("a", "b", "c", "d")], node_id="d", peers=("a", "b", "c"), joining=True)
    assert node.members == ["a", "b", "c", "d"]
    assert run_out_the_timer(node) != []


def test_a_snapshot_remembers_the_members_as_of_its_index():
    node = restored([None, configuration("a", "b", "c", "d"), None, configuration("a", "b", "d"), None])
    node.compact(3, {"last_applied": 3, "data": {}, "requests": {}})
    assert node.snapshot["members"] == ["a", "b", "c", "d"]
    assert node.members == ["a", "b", "d"]
    assert node.configuration_index == 4
    node.compact(5, {"last_applied": 5, "data": {}, "requests": {}})
    assert node.snapshot["members"] == ["a", "b", "d"]
    assert node.members == ["a", "b", "d"]


def test_a_snapshot_taken_before_any_change_remembers_the_starting_members():
    node = restored([None, None, configuration("a", "b", "c", "d")])
    node.compact(2, {"last_applied": 2, "data": {}, "requests": {}})
    assert sorted(node.snapshot["members"]) == ["a", "b", "c"]
    assert node.members == ["a", "b", "c", "d"]


def test_a_later_snapshot_keeps_the_members_of_an_earlier_one_when_nothing_changed_in_between():
    node = restored([configuration("a", "b", "c", "d"), None, None, None])
    node.compact(2, {"last_applied": 2, "data": {}, "requests": {}})
    node.compact(4, {"last_applied": 4, "data": {}, "requests": {}})
    assert node.snapshot["members"] == ["a", "b", "c", "d"]
    assert node.members == ["a", "b", "c", "d"]


def test_restoring_from_a_snapshot_restores_its_members():
    snapshot = {"last_applied": 5, "data": {}, "requests": {}, "members": ["a", "b", "c", "d"]}
    node = restored(snapshot_index=5, snapshot_term=1, snapshot=snapshot)
    assert node.members == ["a", "b", "c", "d"]
    assert list(node.peers) == ["b", "c", "d"]


def test_a_configuration_entry_after_the_snapshot_wins_over_the_snapshot():
    snapshot = {"last_applied": 5, "data": {}, "requests": {}, "members": ["a", "b", "c", "d"]}
    node = restored([None, configuration("a", "b", "c")], snapshot_index=5, snapshot_term=1, snapshot=snapshot)
    assert node.members == ["a", "b", "c"]
    assert node.configuration_index == 7


def test_installing_a_snapshot_brings_its_members():
    node = make_node("d", peers=("a", "b", "c"), joining=True)
    snapshot = {"last_applied": 5, "data": {}, "requests": {}, "members": ["a", "b", "c", "d"]}
    [reply] = node.handle(
        install_whole(sender="a", receiver="d", term=2, snapshot_index=5, snapshot_term=2, snapshot=snapshot)
    )
    assert reply.success is True
    assert node.members == ["a", "b", "c", "d"]
    assert run_out_the_timer(node) != []


def test_installing_a_snapshot_without_members_keeps_the_starting_members():
    node = make_node()
    node.handle(
        install_whole(
            sender="b", receiver="a", term=2, snapshot_index=5, snapshot_term=2, snapshot={"last_applied": 5, "data": {}, "requests": {}}
        )
    )
    assert node.log.snapshot_index == 5
    assert sorted(node.members) == ["a", "b", "c"]


@pytest.mark.parametrize("members", [[], "abcd", ["a", 2], ["a", "a"], [""], {"a": 1}, None, 5])
def test_a_snapshot_with_members_that_cannot_be_true_is_ignored(members):
    node = make_node()
    snapshot = {"last_applied": 5, "data": {}, "requests": {}, "members": members}
    assert node.handle(install_whole(sender="b", receiver="a", term=2, snapshot_index=5, snapshot_term=2, snapshot=snapshot)) == []
    assert node.log.snapshot_index == 0
    assert sorted(node.members) == ["a", "b", "c"]


def test_a_new_leader_elected_under_a_changed_configuration_serves_all_its_members():
    node = make_node("b", peers=("a", "c"))
    give(node, None, configuration("a", "b", "c", "d"), configuration("a", "b", "c", "d", "e"), sender="a")
    leader = elect(node, "c", "e")
    sent = heartbeat(leader)
    assert set(sent) == {"a", "c", "d", "e"}
    for peer in ("a", "c"):
        acknowledge(leader, peer)
    assert leader.commit_index == leader.log.last_index


def test_a_node_follows_a_leader_that_is_not_in_the_configuration_it_knows():
    node = make_node("b", peers=("a", "c"))
    reply = give(node, None, configuration("a", "b", "c", "d"), configuration("b", "c", "d"), sender="d", term=3)
    assert reply.match_index == 3
    assert (node.leader_id, node.current_term) == ("d", 3)
    assert node.members == ["b", "c", "d"]


def test_a_node_installs_a_snapshot_from_a_leader_that_is_not_in_the_configuration_it_knows():
    node = make_node("b", peers=("a", "c"))
    snapshot = {"last_applied": 5, "data": {}, "requests": {}, "members": ["b", "d", "e"]}
    [reply] = node.handle(install_whole(sender="e", receiver="b", term=2, snapshot_index=5, snapshot_term=2, snapshot=snapshot))
    assert reply.success is True and reply.receiver == "e"
    assert node.members == ["b", "d", "e"]


@pytest.mark.parametrize("pre_vote", [False, True])
def test_a_node_answers_a_request_for_its_vote_from_a_node_outside_its_configuration(pre_vote):
    node = make_node("b", peers=("a", "c"))
    if pre_vote:
        [reply] = node.handle(PreVote(sender="d", receiver="b", term=1, last_log_index=0, last_log_term=0))
    else:
        [reply] = node.handle(RequestVote(sender="d", receiver="b", term=1, last_log_index=0, last_log_term=0))
    assert reply.vote_granted is True and reply.receiver == "d"


def test_votes_and_grants_from_nodes_outside_the_configuration_are_not_counted():
    node = make_node("a", peers=("b", "c"))
    run_out_the_timer(node)
    term = node.current_term
    for outsider in ("d", "e", "z"):
        assert node.handle(RequestVoteResponse(sender=outsider, receiver="a", term=term, vote_granted=True)) == []
    assert node.role == Role.CANDIDATE
    asking = make_node("a", peers=("b", "c"), pre_vote=True)
    run_out_the_timer(asking)
    for outsider in ("d", "e", "z"):
        assert asking.handle(PreVoteResponse(sender=outsider, receiver="a", term=1, vote_granted=True)) == []
    assert asking.role == Role.PRE_CANDIDATE


def test_a_refusal_from_a_node_outside_the_configuration_does_not_raise_the_term():
    node = make_node("a", peers=("b", "c"))
    run_out_the_timer(node)
    term = node.current_term
    for outsider in ("d", "z"):
        assert node.handle(RequestVoteResponse(sender=outsider, receiver="a", term=99, vote_granted=False)) == []
        assert node.handle(PreVoteResponse(sender=outsider, receiver="a", term=99, vote_granted=False)) == []
        assert node.handle(AppendEntriesResponse(sender=outsider, receiver="a", term=99, success=False, match_index=0)) == []
    assert node.current_term == term


def test_a_message_a_node_seems_to_have_sent_to_itself_is_ignored():
    node = make_node("a", peers=("b", "c"))
    assert node.handle(RequestVote(sender="a", receiver="a", term=5, last_log_index=0, last_log_term=0)) == []
    assert node.handle(AppendEntries(sender="a", receiver="a", term=5, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0)) == []
    assert node.current_term == 0


def test_a_node_that_is_in_no_address_book_is_ignored_whatever_it_sends():
    node = make_node("b", peers=("a", "c"))
    stranger = "z"
    assert node.handle(RequestVote(sender=stranger, receiver="b", term=5, last_log_index=9, last_log_term=5)) == []
    assert node.handle(PreVote(sender=stranger, receiver="b", term=5, last_log_index=9, last_log_term=5)) == []
    assert node.handle(AppendEntries(sender=stranger, receiver="b", term=5, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0)) == []
    snapshot = {"last_applied": 5, "data": {}, "requests": {}, "members": ["b", "z"]}
    assert node.handle(install_whole(sender=stranger, receiver="b", term=5, snapshot_index=5, snapshot_term=2, snapshot=snapshot)) == []
    assert (node.current_term, node.leader_id, node.log.last_index) == (0, None, 0)


def test_a_node_that_no_one_has_an_address_for_cannot_be_added():
    leader = settled_leader()
    with pytest.raises(ValueError):
        leader.propose_configuration(["a", "b", "c", "z"])
    assert leader.log.last_index == 1
    assert leader.propose_configuration(["a", "b", "c", "e"]) == 2


def test_a_leader_that_removed_itself_does_not_count_itself_toward_a_read():
    leader = settled_leader()
    leader.propose_configuration(["b", "c"])
    heartbeat_round = leader.start_read()
    acknowledge(leader, "b", match_index=1, heartbeat_round=heartbeat_round)
    assert leader.confirmed_round() < heartbeat_round
    acknowledge(leader, "c", match_index=1, heartbeat_round=heartbeat_round)
    assert leader.confirmed_round() == heartbeat_round


def leader_again_after_losing_its_tail_and_b():
    node = elect(make_node(peers=("b", "c", "d", "e"), non_voters=()), "b", "c")
    for number in range(5):
        node.propose(f"lost{number}")
    acknowledge(node, "b")
    assert (node.match_index["b"], node.commit_index) == (6, 0)
    node.handle(
        AppendEntries(
            sender="c",
            receiver="a",
            term=2,
            prev_log_index=1,
            prev_log_term=1,
            entries=(LogEntry(2, None), LogEntry(2, configuration("a", "c", "d", "e"))),
            leader_commit=3,
        )
    )
    assert node.members == ["a", "c", "d", "e"] and node.log.last_index == 3
    elect(node, "c", "d")
    acknowledge(node, "c")
    acknowledge(node, "d")
    assert node.commit_index == node.log.last_index == 4
    return node


def test_a_node_forgets_the_progress_of_a_node_that_left_the_configuration():
    node = leader_again_after_losing_its_tail_and_b()
    for progress in (node.match_index, node.next_index, node.acked_round):
        assert set(progress) == {"c", "d", "e"}


def test_a_member_that_is_added_again_starts_with_no_progress():
    node = leader_again_after_losing_its_tail_and_b()
    node.propose_configuration(["a", "c", "d", "e", "b"])
    assert node.match_index["b"] == 0
    assert node.acked_round["b"] == 0
    assert node.next_index["b"] <= node.log.last_index + 1


def test_an_old_acknowledgement_of_a_member_added_again_does_not_commit_the_new_configuration():
    node = leader_again_after_losing_its_tail_and_b()
    node.propose_configuration(["a", "c", "d", "e", "b"])
    acknowledge(node, "c")
    assert node.commit_index == 4
    sent = heartbeat(node)
    assert sent["b"].prev_log_index <= node.log.last_index
    acknowledge(node, "d")
    assert node.commit_index == 5


def test_a_leader_that_removes_and_adds_a_member_again_asks_it_anew_what_it_holds():
    leader = settled_leader()
    leader.propose("x")
    acknowledge(leader, "b")
    acknowledge(leader, "c")
    leader.propose_configuration(["a", "c"])
    acknowledge(leader, "c")
    assert "b" not in leader.match_index and "b" not in leader.next_index and "b" not in leader.acked_round
    leader.propose_configuration(["a", "c", "b"])
    assert leader.match_index["b"] == 0
    acknowledge(leader, "c")
    assert leader.commit_index == leader.log.last_index == 4


def test_storing_many_entries_does_not_search_the_log_for_its_configuration_each_time():
    node = make_node()
    searched = []
    entry_at = node.log.entry_at
    node.log.entry_at = lambda index: searched.append(index) or entry_at(index)
    give(node, *[f"command{number}" for number in range(300)])
    give(node, "one more", configuration("a", "b", "c", "d"), "after")
    assert node.log.last_index == 303
    assert node.members == ["a", "b", "c", "d"]
    assert len(searched) <= 303


def test_a_configuration_cut_off_the_log_is_still_replaced_by_the_one_before_it():
    node = make_node()
    give(node, "x", configuration("a", "b", "c", "d"))
    assert node.members == ["a", "b", "c", "d"]
    node.handle(AppendEntries(sender="b", receiver="a", term=2, prev_log_index=1, prev_log_term=1, entries=(LogEntry(2, "y"),), leader_commit=0))
    assert node.members == ["a", "b", "c"]
    assert node.configuration_index == 0
