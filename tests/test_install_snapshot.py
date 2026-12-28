"""A leader sends its snapshot to a follower whose next entry is no longer in the leader's log, and the follower starts its log from it."""

import random
from dataclasses import FrozenInstanceError

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import (
    AppendEntries,
    AppendEntriesResponse,
    InstallSnapshot,
    RequestVote,
    RequestVoteResponse,
)
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.persistence.base import SavedState
from tests.snapshots import install_whole

TIMEOUT = 10
HEARTBEAT = 3


def snapshot_at(index, **data):
    return {"last_applied": index, "data": data, "requests": {}}


def entries(*terms, start=1):
    return tuple(LogEntry(term, f"cmd{position}") for position, term in enumerate(terms, start=start))


def make_node(node_id="a", peers=("b", "c")):
    return RaftNode(
        Settings(
            node_id=node_id,
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
        ),
        rng=random.Random(0),
    )


def restored(node_id="a", peers=("b", "c"), term=0, voted_for=None, terms=(), snapshot_index=0, snapshot_term=0, snapshot=None):
    node = make_node(node_id, peers)
    held = entries(*terms, start=snapshot_index + 1)
    node.restore(SavedState(term, voted_for, held, snapshot_index, snapshot_term, snapshot))
    return node


def elect(node):
    while node.role != Role.CANDIDATE:
        node.tick()
    voter = node.peers[0]
    sent = node.handle(RequestVoteResponse(sender=voter, receiver=node.node_id, term=node.current_term, vote_granted=True))
    assert node.role == Role.LEADER
    return sent


def compacted_leader():
    node = restored(term=2, terms=(2, 2), snapshot_index=5, snapshot_term=2, snapshot=snapshot_at(5, x=1))
    elect(node)
    return node


def refuse(leader, peer="b"):
    return leader.handle(
        AppendEntriesResponse(sender=peer, receiver=leader.node_id, term=leader.current_term, success=False, match_index=0)
    )


def walk_back_to_the_snapshot(leader, peer="b"):
    replies = []
    for _ in range(20):
        [reply] = refuse(leader, peer)
        replies.append(reply)
        if isinstance(reply, InstallSnapshot):
            break
    return replies


def install(snapshot_index=5, snapshot_term=2, term=3, sender="b", receiver="a", snapshot=None, heartbeat_round=0):
    return install_whole(
        sender=sender,
        receiver=receiver,
        term=term,
        snapshot_index=snapshot_index,
        snapshot_term=snapshot_term,
        snapshot=snapshot_at(snapshot_index, x=1) if snapshot is None else snapshot,
        heartbeat_round=heartbeat_round,
    )


def test_an_install_snapshot_message_names_its_parts():
    message = InstallSnapshot(sender="a", receiver="b", term=3, snapshot_index=5, snapshot_term=2, offset=10, data="{}", done=True)
    assert (message.sender, message.receiver, message.term) == ("a", "b", 3)
    assert (message.snapshot_index, message.snapshot_term) == (5, 2)
    assert (message.offset, message.data, message.done, message.heartbeat_round) == (10, "{}", True, 0)
    assert message == InstallSnapshot("a", "b", 3, 5, 2, 10, "{}", True, 0)
    with pytest.raises(FrozenInstanceError):
        message.term = 4


def test_a_new_node_holds_no_snapshot():
    assert make_node().snapshot is None


def test_restoring_from_a_snapshot_starts_the_log_after_it():
    node = restored(term=4, voted_for="b", terms=(2, 3), snapshot_index=5, snapshot_term=2, snapshot=snapshot_at(5, x=1))
    assert (node.log.snapshot_index, node.log.snapshot_term) == (5, 2)
    assert node.log.last_index == 7
    assert node.log.entries_from(6) == list(entries(2, 3, start=6))
    assert node.log.unsaved_from is None
    assert node.snapshot == snapshot_at(5, x=1)
    assert (node.current_term, node.voted_for) == (4, "b")


def test_restoring_from_a_snapshot_counts_it_as_committed():
    node = restored(term=4, terms=(2, 3), snapshot_index=5, snapshot_term=2, snapshot=snapshot_at(5))
    assert node.commit_index == 5


def test_restoring_without_a_snapshot_commits_nothing():
    node = restored(term=4, terms=(2, 3))
    assert node.commit_index == 0
    assert node.snapshot is None
    assert node.log.snapshot_index == 0


def test_restoring_only_a_snapshot_gives_a_log_that_ends_at_it():
    node = restored(term=2, snapshot_index=9, snapshot_term=2, snapshot=snapshot_at(9))
    assert (node.log.last_index, node.log.last_term) == (9, 2)
    assert node.log.unsaved_from is None


def test_compacting_a_node_cuts_its_log_and_keeps_the_snapshot():
    node = restored(term=2, terms=(1, 1, 2, 2))
    node.compact(3, snapshot_at(3, x=1))
    assert (node.log.snapshot_index, node.log.snapshot_term) == (3, 2)
    assert node.log.entries_from(4) == list(entries(1, 1, 2, 2)[3:])
    assert {**node.snapshot, **snapshot_at(3, x=1)} == node.snapshot
    assert node.snapshot["data"] == {"x": 1}


def test_compacting_past_the_end_of_the_log_is_refused_and_keeps_the_old_snapshot():
    node = restored(term=2, terms=(1, 1))
    with pytest.raises(ValueError):
        node.compact(3, snapshot_at(3))
    assert node.snapshot is None
    assert node.log.snapshot_index == 0


def test_a_restored_leader_can_commit_and_start_reads():
    leader = compacted_leader()
    assert leader.start_read() is None
    leader.handle(AppendEntriesResponse(sender="c", receiver="a", term=3, success=True, match_index=8))
    assert leader.commit_index == 8
    assert leader.start_read() == 1


def test_a_follower_that_is_up_to_date_gets_entries_and_no_snapshot():
    node = restored(term=2, terms=(2, 2), snapshot_index=5, snapshot_term=2, snapshot=snapshot_at(5, x=1))
    sent = elect(node)
    assert len(sent) == 2
    for message in sent:
        assert isinstance(message, AppendEntries)
        assert (message.prev_log_index, message.prev_log_term) == (7, 2)


def test_entries_right_after_the_snapshot_are_sent_with_the_snapshot_as_the_previous_entry():
    leader = compacted_leader()
    replies = walk_back_to_the_snapshot(leader)
    last_entries_message = replies[-2]
    assert isinstance(last_entries_message, AppendEntries)
    assert (last_entries_message.prev_log_index, last_entries_message.prev_log_term) == (5, 2)
    assert last_entries_message.entries == entries(2, 2, start=6) + (LogEntry(3, None),)


def test_a_follower_that_needs_entries_the_leader_dropped_gets_the_snapshot():
    leader = compacted_leader()
    replies = walk_back_to_the_snapshot(leader)
    for reply in replies[:-1]:
        assert isinstance(reply, AppendEntries)
        assert reply.prev_log_index >= 5
    assert replies[-1] == install_whole(
        sender="a", receiver="b", term=3, snapshot_index=5, snapshot_term=2, snapshot=snapshot_at(5, x=1), heartbeat_round=0
    )


def test_heartbeats_keep_sending_the_snapshot_until_the_follower_confirms_it():
    leader = compacted_leader()
    walk_back_to_the_snapshot(leader)
    for _ in range(3):
        sent = []
        while not sent:
            sent = leader.tick()
        by_receiver = {message.receiver: message for message in sent}
        assert isinstance(by_receiver["b"], InstallSnapshot)
        assert isinstance(by_receiver["c"], AppendEntries)


def test_the_snapshot_carries_the_heartbeat_round():
    leader = compacted_leader()
    walk_back_to_the_snapshot(leader)
    leader.handle(AppendEntriesResponse(sender="c", receiver="a", term=3, success=True, match_index=8))
    heartbeat_round = leader.start_read()
    sent = []
    while not sent:
        sent = leader.tick()
    by_receiver = {message.receiver: message for message in sent}
    assert isinstance(by_receiver["b"], InstallSnapshot)
    assert by_receiver["b"].heartbeat_round == heartbeat_round == 1


def test_a_confirmed_snapshot_is_followed_by_the_entries_after_it():
    leader = compacted_leader()
    walk_back_to_the_snapshot(leader)
    assert leader.handle(AppendEntriesResponse(sender="b", receiver="a", term=3, success=True, match_index=5)) == []
    assert leader.match_index["b"] == 5
    sent = []
    while not sent:
        sent = leader.tick()
    to_b = {message.receiver: message for message in sent}["b"]
    assert isinstance(to_b, AppendEntries)
    assert (to_b.prev_log_index, to_b.prev_log_term) == (5, 2)
    assert to_b.entries == entries(2, 2, start=6) + (LogEntry(3, None),)


def test_a_confirmed_snapshot_counts_toward_reads():
    leader = compacted_leader()
    walk_back_to_the_snapshot(leader)
    leader.handle(AppendEntriesResponse(sender="c", receiver="a", term=3, success=True, match_index=8))
    heartbeat_round = leader.start_read()
    assert leader.confirmed_round() < heartbeat_round
    leader.handle(
        AppendEntriesResponse(sender="b", receiver="a", term=3, success=True, match_index=5, heartbeat_round=heartbeat_round)
    )
    assert leader.confirmed_round() == heartbeat_round


def test_a_follower_with_an_empty_log_starts_from_the_snapshot():
    follower = make_node()
    replies = follower.handle(install(heartbeat_round=4))
    assert replies == [
        AppendEntriesResponse(sender="a", receiver="b", term=3, success=True, match_index=5, heartbeat_round=4)
    ]
    assert (follower.log.snapshot_index, follower.log.snapshot_term) == (5, 2)
    assert (follower.log.last_index, follower.log.last_term) == (5, 2)
    assert follower.snapshot == snapshot_at(5, x=1)
    assert follower.commit_index == 5
    assert follower.log.unsaved_from == 6


def test_installing_a_snapshot_follows_the_sender_as_leader():
    follower = make_node()
    follower.handle(install())
    assert (follower.role, follower.current_term, follower.leader_id) == (Role.FOLLOWER, 3, "b")


def test_a_follower_whose_log_disagrees_with_the_snapshot_drops_its_entries():
    follower = restored(term=1, terms=(1, 1, 1, 1, 1, 1, 1))
    follower.handle(install())
    assert (follower.log.snapshot_index, follower.log.snapshot_term) == (5, 2)
    assert follower.log.last_index == 5
    assert follower.log.unsaved_from == 6
    assert follower.commit_index == 5


def test_a_follower_whose_log_is_shorter_than_the_snapshot_drops_its_entries():
    follower = restored(term=2, terms=(1, 2))
    follower.handle(install())
    assert (follower.log.last_index, follower.log.last_term) == (5, 2)
    assert follower.snapshot == snapshot_at(5, x=1)


def test_a_follower_whose_log_agrees_with_the_snapshot_keeps_what_follows_it():
    follower = restored(term=3, terms=(1, 1, 2, 2, 2, 3, 3))
    [reply] = follower.handle(install())
    assert reply.success is True and reply.match_index == 5
    assert (follower.log.snapshot_index, follower.log.snapshot_term) == (5, 2)
    assert follower.log.entries_from(6) == list(entries(1, 1, 2, 2, 2, 3, 3)[5:])
    assert follower.log.unsaved_from is None
    assert follower.commit_index == 5
    assert follower.snapshot == snapshot_at(5, x=1)


@pytest.mark.parametrize("snapshot_index", [5, 4, 1])
def test_a_snapshot_of_what_the_follower_already_committed_is_confirmed_and_not_installed(snapshot_index):
    follower = restored(term=3, terms=(1, 1, 2, 2, 2, 3, 3))
    follower.handle(
        AppendEntries(sender="b", receiver="a", term=3, prev_log_index=7, prev_log_term=3, entries=(), leader_commit=5)
    )
    assert follower.commit_index == 5
    [reply] = follower.handle(install(snapshot_index=snapshot_index, snapshot_term=follower.log.term_at(snapshot_index)))
    assert reply == AppendEntriesResponse(sender="a", receiver="b", term=3, success=True, match_index=snapshot_index)
    assert follower.log.snapshot_index == 0
    assert follower.log.last_index == 7
    assert follower.snapshot is None
    assert follower.commit_index == 5


def test_an_older_snapshot_does_not_replace_a_newer_one():
    follower = make_node()
    follower.handle(install(snapshot_index=9, snapshot_term=3, snapshot=snapshot_at(9, x=9)))
    [reply] = follower.handle(install(snapshot_index=5, snapshot_term=2))
    assert reply.success is True and reply.match_index == 5
    assert (follower.log.snapshot_index, follower.log.snapshot_term) == (9, 3)
    assert follower.snapshot == snapshot_at(9, x=9)
    assert follower.commit_index == 9


def test_a_snapshot_from_an_old_term_is_refused():
    follower = restored(term=5, terms=(1,))
    [reply] = follower.handle(install(term=3, heartbeat_round=2))
    assert reply == AppendEntriesResponse(sender="a", receiver="b", term=5, success=False, match_index=0, heartbeat_round=2)
    assert follower.log.snapshot_index == 0
    assert follower.log.last_index == 1
    assert follower.snapshot is None
    assert follower.commit_index == 0
    assert follower.leader_id is None


def test_a_snapshot_from_an_old_term_does_not_put_off_the_election():
    follower = restored(term=5)
    for _ in range(TIMEOUT - 1):
        follower.tick()
    follower.handle(install(term=3))
    for _ in range(TIMEOUT + 1):
        follower.tick()
    assert follower.role != Role.FOLLOWER


def test_a_snapshot_from_the_leader_puts_off_the_election():
    follower = make_node()
    for _ in range(TIMEOUT - 1):
        assert follower.tick() == []
    follower.handle(install())
    for _ in range(TIMEOUT - 1):
        assert follower.tick() == []
    assert follower.role == Role.FOLLOWER


def test_a_leader_that_gets_a_snapshot_from_a_newer_term_steps_down_and_installs_it():
    leader = restored(term=2, terms=(1, 1))
    elect(leader)
    assert leader.current_term == 3
    [reply] = leader.handle(install(snapshot_index=9, snapshot_term=4, term=4))
    assert reply == AppendEntriesResponse(sender="a", receiver="b", term=4, success=True, match_index=9)
    assert (leader.role, leader.current_term, leader.voted_for, leader.leader_id) == (Role.FOLLOWER, 4, None, "b")
    assert (leader.log.snapshot_index, leader.log.last_index) == (9, 9)


def test_a_candidate_that_gets_a_snapshot_in_its_own_term_becomes_a_follower():
    candidate = make_node()
    while candidate.role != Role.CANDIDATE:
        candidate.tick()
    candidate.handle(install(term=candidate.current_term, snapshot_term=1))
    assert (candidate.role, candidate.leader_id) == (Role.FOLLOWER, "b")
    assert candidate.log.snapshot_index == 5


@pytest.mark.parametrize("sender, receiver", [("b", "z"), ("z", "a"), ("a", "a")])
def test_a_snapshot_that_is_not_for_this_node_or_not_from_a_peer_is_ignored(sender, receiver):
    follower = make_node()
    assert follower.handle(install(sender=sender, receiver=receiver)) == []
    assert follower.log.snapshot_index == 0
    assert follower.snapshot is None
    assert follower.current_term == 0


def test_entries_that_follow_the_snapshot_are_accepted_after_it():
    follower = make_node()
    follower.handle(install())
    more = entries(3, 3, start=6)
    [reply] = follower.handle(
        AppendEntries(sender="b", receiver="a", term=3, prev_log_index=5, prev_log_term=2, entries=more, leader_commit=6)
    )
    assert reply.success is True and reply.match_index == 7
    assert follower.log.entries_from(6) == list(more)
    assert follower.commit_index == 6


def test_entries_that_name_the_wrong_term_for_the_snapshot_are_refused():
    follower = make_node()
    follower.handle(install())
    [reply] = follower.handle(
        AppendEntries(sender="b", receiver="a", term=3, prev_log_index=5, prev_log_term=1, entries=entries(3, start=6), leader_commit=5)
    )
    assert reply.success is False
    assert follower.log.last_index == 5


def test_entries_that_start_inside_the_snapshot_are_accepted_and_only_the_new_ones_kept():
    follower = make_node()
    follower.handle(install())
    resent = entries(1, 2, 2, 3, start=3)
    [reply] = follower.handle(
        AppendEntries(sender="b", receiver="a", term=3, prev_log_index=2, prev_log_term=1, entries=resent, leader_commit=5)
    )
    assert reply.success is True and reply.match_index == 6
    assert follower.log.snapshot_index == 5
    assert follower.log.entries_from(6) == [resent[-1]]


def test_votes_compare_logs_by_the_snapshot_when_no_entry_follows_it():
    follower = make_node()
    follower.handle(install())
    [behind] = follower.handle(RequestVote(sender="c", receiver="a", term=4, last_log_index=9, last_log_term=1))
    assert behind.vote_granted is False
    [shorter] = follower.handle(RequestVote(sender="c", receiver="a", term=4, last_log_index=4, last_log_term=2))
    assert shorter.vote_granted is False
    [level] = follower.handle(RequestVote(sender="c", receiver="a", term=4, last_log_index=5, last_log_term=2))
    assert level.vote_granted is True


def test_a_candidate_asks_for_votes_with_the_snapshot_as_its_last_entry():
    node = make_node()
    node.handle(install())
    requests = []
    while not requests:
        requests = node.tick()
    assert all((request.last_log_index, request.last_log_term) == (5, 2) for request in requests)


def test_a_node_that_installed_a_snapshot_can_lead_and_send_it_on():
    node = make_node()
    node.handle(install())
    elect(node)
    replies = walk_back_to_the_snapshot(node, peer="c")
    assert replies[-1] == install_whole(
        sender="a",
        receiver="c",
        term=node.current_term,
        snapshot_index=5,
        snapshot_term=2,
        snapshot=snapshot_at(5, x=1),
        heartbeat_round=0,
    )


@pytest.mark.parametrize(
    "snapshot",
    [
        {},
        [],
        "text",
        0,
        {"last_applied": 4, "data": {}, "requests": {}},
        {"last_applied": "5", "data": {}, "requests": {}},
        {"last_applied": 5.0, "data": {}, "requests": {}},
        {"last_applied": True, "data": {}, "requests": {}},
        {"last_applied": 5, "requests": {}},
        {"last_applied": 5, "data": {}},
        {"last_applied": 5, "data": [], "requests": {}},
        {"last_applied": 5, "data": {}, "requests": []},
        {"last_applied": 5, "data": {}, "requests": {"r1": "done"}},
        {"last_applied": 5, "data": {}, "requests": {"r1": [1]}},
        {"last_applied": 5, "data": {}, "requests": {"r1": [1, {}, 3]}},
        {"last_applied": 5, "data": {}, "requests": {"r1": ["1", {}]}},
        {"last_applied": 5, "data": {}, "requests": {"r1": [6, {}]}},
    ],
)
def test_a_snapshot_that_no_store_could_have_produced_is_ignored(snapshot):
    follower = restored(term=3, terms=(1, 1))
    assert follower.handle(install(snapshot=snapshot)) == []
    assert follower.log.snapshot_index == 0
    assert follower.log.last_index == 2
    assert follower.snapshot is None
    assert follower.commit_index == 0


@pytest.mark.parametrize("snapshot_index, snapshot_term", [(0, 0), (-1, 1), (5, 0), (5, -2), (5, 4)])
def test_a_snapshot_with_an_impossible_index_or_term_is_ignored(snapshot_index, snapshot_term):
    follower = restored(term=3, terms=(1, 1))
    message = install(snapshot_index=snapshot_index, snapshot_term=snapshot_term, snapshot=snapshot_at(snapshot_index))
    assert follower.handle(message) == []
    assert follower.log.snapshot_index == 0
    assert follower.snapshot is None
    assert follower.commit_index == 0


def test_a_snapshot_that_remembers_requests_is_installed():
    follower = make_node()
    snapshot = {"last_applied": 5, "data": {"x": 1}, "requests": {"r1": [2, {"ok": True}], "r2": [5, None]}}
    [reply] = follower.handle(install(snapshot=snapshot))
    assert reply.success is True
    assert follower.snapshot == snapshot
