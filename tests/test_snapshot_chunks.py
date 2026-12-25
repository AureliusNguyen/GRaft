"""A leader sends a snapshot in chunks, the follower puts them together, and trouble on the way costs time but never the data."""

import json
import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, InstallSnapshot, InstallSnapshotResponse, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.persistence.base import SavedState
from graft.serialization import json_bytes
from graft.transport.grpc_protobuf.serde import to_envelope
from tests.cluster import ELECTION_TIMEOUT, Cluster
from tests.snapshots import install_whole
from tests.test_server_requests import confirm, make_leader_server

CHUNK = 50
SNAPSHOT = {"last_applied": 5, "data": {f"k{number}": "caf\u00e9 \"" * 5 for number in range(6)}, "requests": {"r1": [2, {"ok": True}]}, "members": ["a", "b", "c"]}
TEXT = json_bytes(SNAPSHOT).decode()


def make_node(node_id, chunk=CHUNK):
    peers = [other for other in "abc" if other != node_id]
    return RaftNode(Settings(node_id, peers, election_timeout=10, heartbeat_interval=3, snapshot_chunk_bytes=chunk), random.Random(0))


def make_leader(chunk=CHUNK, snapshot=SNAPSHOT, node_id="a", term=2):
    leader = make_node(node_id, chunk)
    leader.restore(SavedState(term, None, (), snapshot["last_applied"], 2, snapshot))
    leader.start_election()
    for peer in leader.peers:
        leader.handle(RequestVoteResponse(peer, node_id, leader.current_term, True))
    assert leader.role == Role.LEADER
    for peer in leader.peers:
        leader.next_index[peer] = 1
    return leader


def message_to(leader, peer="b"):
    [message] = [message for message in leader.send_heartbeat() if message.receiver == peer]
    return message


def transfer(leader, follower, message=None, limit=1000):
    message = message or message_to(leader, follower.node_id)
    sent = []
    while isinstance(message, InstallSnapshot):
        sent.append(message)
        assert len(sent) < limit, "the snapshot never arrives"
        [reply] = follower.handle(message)
        following = leader.handle(reply)
        if not following:
            break
        [message] = following
    return sent


def chunk(offset, data, done=False, term=3, snapshot_index=5, sender="a", heartbeat_round=0):
    return InstallSnapshot(sender, "b", term, snapshot_index, 2, offset, data, done, heartbeat_round)


def response(offset, sender="b", term=3, snapshot_index=5, heartbeat_round=0):
    return InstallSnapshotResponse(sender, "a", term, snapshot_index, offset, heartbeat_round)


def test_a_snapshot_travels_in_chunks_that_follow_each_other():
    leader, follower = make_leader(), make_node("b")
    sent = transfer(leader, follower)
    assert "".join(message.data for message in sent) == TEXT
    assert [message.offset for message in sent] == list(range(0, len(TEXT), CHUNK))
    assert all(len(message.data) <= CHUNK for message in sent)
    assert [message.done for message in sent] == [False] * (len(sent) - 1) + [True]
    assert follower.snapshot == SNAPSHOT
    assert (follower.commit_index, follower.log.snapshot_index, follower.log.snapshot_term) == (5, 5, 2)
    assert leader.match_index["b"] == 5


@pytest.mark.parametrize("size, count", [(len(TEXT), 1), (len(TEXT) + 1, 1), (len(TEXT) - 1, 2), (1, len(TEXT))])
def test_the_last_chunk_is_marked_whatever_the_chunk_size(size, count):
    follower = make_node("b")
    assert len(transfer(make_leader(chunk=size), follower)) == count
    assert follower.snapshot == SNAPSHOT


def test_the_follower_changes_nothing_until_the_last_chunk():
    follower = make_node("b")
    assert follower.handle(chunk(0, TEXT[:50])) == [InstallSnapshotResponse("b", "a", 3, 5, 50, 0)]
    assert (follower.snapshot, follower.commit_index, follower.log.snapshot_index) == (None, 0, 0)
    assert follower.handle(chunk(50, TEXT[50:], done=True, heartbeat_round=4)) == [AppendEntriesResponse("b", "a", 3, True, 5, 4)]
    assert follower.snapshot == SNAPSHOT
    assert follower.partial_snapshot is None


def test_a_chunk_that_arrives_twice_counts_once():
    follower = make_node("b")
    follower.handle(chunk(0, TEXT[:50]))
    [reply] = follower.handle(chunk(0, TEXT[:50]))
    assert reply.offset == 50
    follower.handle(chunk(50, TEXT[50:], done=True))
    assert follower.snapshot == SNAPSHOT


def test_a_chunk_that_arrives_too_early_is_not_kept_and_the_follower_says_what_it_needs():
    follower = make_node("b")
    follower.handle(chunk(0, TEXT[:50]))
    [reply] = follower.handle(chunk(100, TEXT[100:], done=True))
    assert isinstance(reply, InstallSnapshotResponse) and reply.offset == 50
    assert follower.snapshot is None


@pytest.mark.parametrize("other", [{"term": 4}, {"snapshot_index": 6}])
def test_chunks_of_different_snapshots_are_never_mixed(other):
    follower = make_node("b")
    follower.handle(chunk(0, TEXT[:50]))
    [reply] = follower.handle(chunk(50, TEXT[50:], done=True, **other))
    assert isinstance(reply, InstallSnapshotResponse) and reply.offset == 0
    assert follower.snapshot is None


@pytest.mark.parametrize("text", ["", "{", "[1]", "NaN", "[" * 100_000, json.dumps({**SNAPSHOT, "last_applied": 4}), TEXT.replace('"ok":true', '"ok":NaN'), TEXT.replace('"ok":true', '"ok":1e999')])
def test_a_finished_snapshot_that_makes_no_sense_is_dropped(text):
    follower = make_node("b")
    assert follower.handle(chunk(0, text, done=True)) == []
    assert (follower.snapshot, follower.commit_index) == (None, 0)
    [reply] = follower.handle(chunk(0, TEXT, done=True))
    assert reply.success is True


def test_every_chunk_puts_off_the_election():
    follower = make_node("b")
    for start in range(0, 5 * CHUNK, CHUNK):
        for _ in range(9):
            assert follower.tick() == []
        follower.handle(chunk(start, TEXT[start:start + CHUNK]))
    assert (follower.role, follower.leader_id) == (Role.FOLLOWER, "a")


def test_a_chunk_from_an_old_term_is_refused_and_not_kept():
    follower = make_node("b")
    follower.handle(chunk(0, TEXT[:50], term=4))
    [reply] = follower.handle(chunk(50, TEXT[50:], done=True, term=3))
    assert (reply.success, reply.term) == (False, 4)
    assert follower.partial_snapshot.size == 50


def test_a_follower_that_already_has_everything_does_not_need_the_chunks():
    follower = make_node("b")
    follower.handle(install_whole("a", "b", 3, 5, 2, SNAPSHOT))
    assert follower.handle(chunk(0, TEXT[:50])) == [AppendEntriesResponse("b", "a", 3, True, 5, 0)]


def test_a_heartbeat_sends_the_current_chunk_again():
    leader = make_leader()
    assert message_to(leader) == message_to(leader)
    leader.handle(response(50))
    assert message_to(leader).offset == 50


def test_the_answer_to_a_repeated_chunk_does_not_start_a_second_stream():
    leader = make_leader()
    message_to(leader)
    assert len(leader.handle(response(50))) == 1
    assert leader.handle(response(50)) == []


def test_a_follower_that_lost_its_chunks_in_a_restart_gets_them_again():
    leader, follower = make_leader(), make_node("b")
    message = message_to(leader)
    for _ in range(3):
        [message] = leader.handle(follower.handle(message)[0])
    assert message.offset == 150
    restarted = make_node("b")
    sent = transfer(leader, restarted, message)
    assert [sent[0].offset, sent[1].offset] == [150, 0]
    assert restarted.snapshot == SNAPSHOT


def test_two_followers_are_served_at_their_own_pace():
    leader = make_leader()
    leader.handle(response(50, sender="b"))
    leader.handle(response(100, sender="c"))
    assert (message_to(leader, "b").offset, message_to(leader, "c").offset) == (50, 100)


@pytest.mark.parametrize("strange", [{"snapshot_index": 4}, {"term": 2}, {"heartbeat_round": 1}])
def test_an_answer_that_does_not_belong_to_this_transfer_is_ignored(strange):
    leader = make_leader()
    assert leader.handle(response(50, **strange)) == []
    assert message_to(leader).offset == 0


def test_a_late_answer_after_the_snapshot_arrived_is_ignored():
    leader, follower = make_leader(), make_node("b")
    transfer(leader, follower)
    assert leader.handle(response(50)) == []
    assert not leader.is_sending_snapshot()


def test_an_answer_from_a_newer_term_makes_the_leader_step_down():
    leader = make_leader()
    leader.handle(response(50))
    assert leader.is_sending_snapshot()
    assert leader.handle(response(100, term=9)) == []
    assert (leader.role, leader.current_term) == (Role.FOLLOWER, 9)
    assert not leader.is_sending_snapshot()


def test_chunks_are_forgotten_once_the_log_brought_the_follower_further():
    follower = make_node("b")
    follower.handle(chunk(0, TEXT[:50]))
    entries = tuple(LogEntry(2, None) for _ in range(5))
    follower.handle(AppendEntries("a", "b", 3, 0, 0, entries, leader_commit=5))
    [reply] = follower.handle(chunk(50, TEXT[50:100]))
    assert reply == AppendEntriesResponse("b", "a", 3, True, 5, 0)
    assert follower.partial_snapshot is None


def test_a_leader_takes_no_new_snapshot_while_it_sends_one():
    server = make_leader_server()
    server.snapshot_threshold = 2
    server.node.is_sending_snapshot = lambda: True
    for number in range(4):
        server.submit({"op": "set", "key": "x", "value": number})
    server.step()
    for peer in ("b", "c"):
        confirm(server, peer, server.node.log.last_index)
    server.step()
    assert server.store.last_applied == 5
    assert server.node.log.snapshot_index == 0
    server.node.is_sending_snapshot = lambda: False
    server.step()
    assert server.node.log.snapshot_index == 5


def test_an_answer_to_a_chunk_counts_as_hearing_from_the_follower():
    leader = make_leader()
    for tick in range(100):
        leader.tick()
        leader.handle(response(50, heartbeat_round=leader.heartbeat_round))
    assert leader.role == Role.LEADER
    assert leader.acked_round["b"] == leader.heartbeat_round


def test_a_new_leader_starts_the_transfer_from_the_beginning():
    leader = make_leader()
    leader.handle(response(50))
    leader.role = Role.FOLLOWER
    leader.start_election()
    for peer in leader.peers:
        leader.handle(RequestVoteResponse(peer, "a", leader.current_term, True))
    leader.next_index["b"] = 1
    assert message_to(leader).offset == 0


def test_the_leader_is_sending_only_until_the_follower_has_everything():
    leader, follower = make_leader(), make_node("b")
    assert not leader.is_sending_snapshot()
    leader.handle(follower.handle(message_to(leader))[0])
    assert leader.is_sending_snapshot()
    transfer(leader, follower)
    assert not leader.is_sending_snapshot()


def test_a_follower_that_goes_silent_in_the_middle_does_not_hold_the_leader_up_forever():
    leader = make_leader()
    leader.handle(response(50, sender="b"))
    for _ in range(20):
        leader.tick()
        leader.handle(AppendEntriesResponse("c", "a", leader.current_term, True, leader.log.last_index))
    assert leader.role == Role.LEADER
    assert not leader.is_sending_snapshot()


def test_a_new_snapshot_is_sent_from_its_own_beginning():
    leader = make_leader()
    message_to(leader)
    leader.handle(response(50))
    leader.log.mark_saved()
    leader.compact(6, {"last_applied": 6, "data": {}, "requests": {}})
    message = message_to(leader)
    assert (message.snapshot_index, message.offset) == (6, 0)
    assert message.data == json_bytes(leader.snapshot).decode()[:CHUNK]


def test_by_default_a_chunk_fits_in_one_grpc_message():
    snapshot = {"last_applied": 5, "data": {"k": "\"\\" * 3_000_000}, "requests": {}}
    leader = make_leader(chunk=Settings("a", [], 10, 3).snapshot_chunk_bytes, snapshot=snapshot)
    message = message_to(leader)
    assert not message.done
    assert to_envelope(message).ByteSize() < 4 * 1024 * 1024


@pytest.mark.parametrize("seed", range(8))
def test_a_follower_catches_up_although_chunks_are_lost_and_writes_go_on(monkeypatch, tmp_path, seed):
    monkeypatch.setattr("tests.cluster.Settings", lambda **settings: Settings(**settings, snapshot_chunk_bytes=40))
    cluster = Cluster(("a", "b", "c"), seed, drop_rate=0.1, max_delay=3, folder=tmp_path, snapshot_threshold=5)
    assert cluster.run_until(cluster.is_stable, 50 * ELECTION_TIMEOUT)
    [leader] = cluster.leaders()
    away = next(node_id for node_id in cluster.node_ids if node_id != leader)
    cluster.crash(away)
    number = 0

    def write():
        nonlocal number
        number += 1
        cluster.propose({"op": "set", "key": f"k{number % 7}", "value": number})
        cluster.step()

    for _ in range(40):
        write()
    cluster.restart(away)
    for _ in range(600):
        write()
    chunks = [message for _, message in cluster.sent_log if isinstance(message, InstallSnapshot) and message.receiver == away]
    assert any(message.offset > 0 for message in chunks)
    assert cluster.nodes[away].log.snapshot_index > 0
    last = max(node.log.last_index for node in cluster.nodes.values())
    assert cluster.run_until(lambda: cluster.everyone_applied(last), 100 * ELECTION_TIMEOUT), f"seed {seed}"
    assert not cluster.failed
