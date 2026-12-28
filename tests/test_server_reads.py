"""A server answers a read from its store without a log entry, but only after a majority confirmed it is still the leader."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVote, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.server import RaftServer
from graft.store.in_memory import MemoryStore
from graft.transport.base import Transport
from tests.fakes import FakePersistence

TIMEOUT = 10
HEARTBEAT = 3


class ScriptedTransport(Transport):
    def __init__(self):
        self.arriving = []
        self.sent = []

    def send_to(self, receiver, message):
        self.sent.append(message)

    def receive(self):
        arrived, self.arriving = self.arriving, []
        return arrived


def get_command(key):
    return {"op": "get", "key": key}


def set_command(key, value):
    return {"op": "set", "key": key, "value": value}


def make_server(peers=("b", "c")):
    node = RaftNode(
        Settings(
            node_id="a",
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
        ),
        rng=random.Random(0),
    )
    return RaftServer(node, ScriptedTransport(), MemoryStore(), FakePersistence())


def echo(server, sender, message=None, success=True):
    sent = message or [m for m in server.transport.sent if isinstance(m, AppendEntries) and m.receiver == sender][-1]
    server.transport.arriving.append(
        AppendEntriesResponse(
            sender=sender,
            receiver="a",
            term=sent.term,
            success=success,
            match_index=sent.prev_log_index + len(sent.entries) if success else 0,
            heartbeat_round=sent.heartbeat_round,
        )
    )


def make_leader(peers=("b", "c"), ready=True):
    server = make_server(peers)
    for _ in range(3 * TIMEOUT):
        if server.node.role == Role.FOLLOWER:
            server.step()
    for peer in peers[: len(peers) // 2 + len(peers) % 2]:
        server.transport.arriving.append(
            RequestVoteResponse(sender=peer, receiver="a", term=server.node.current_term, vote_granted=True)
        )
    if peers:
        server.step()
    assert server.node.role == Role.LEADER
    if ready and peers:
        for peer in peers:
            echo(server, peer)
        server.step()
        assert server.node.commit_index == server.node.log.last_index
    return server


def write(server, key, value):
    future = server.submit(set_command(key, value))
    server.step()
    for _ in range(3 * HEARTBEAT):
        if not future.done():
            for peer in server.node.peers:
                echo(server, peer)
            server.step()
    assert future.result(timeout=0) == {"ok": True, "value": value}


def finish_read(server, future):
    for _ in range(4):
        server.step()
        if not future.done():
            echo(server, "b")
    return future.result(timeout=0)


def heartbeats(server, since=0):
    return [message for message in server.transport.sent[since:] if isinstance(message, AppendEntries)]


def test_a_read_on_a_node_alone_is_answered_in_the_same_step():
    server = make_leader(peers=())
    write(server, "x", "1")
    future = server.read(get_command("x"))
    assert not future.done()
    server.step()
    assert future.result(timeout=0) == {"ok": True, "value": "1"}


def test_a_read_adds_no_entry_and_saves_nothing():
    server = make_leader(peers=())
    write(server, "x", "1")
    log = server.node.log.entries_from(1)
    saves = len(server.persistence.saves)
    for _ in range(10):
        future = server.read(get_command("x"))
        server.step()
        assert future.result(timeout=0) == {"ok": True, "value": "1"}
    assert server.node.log.entries_from(1) == log
    assert len(server.persistence.saves) == saves
    assert server.store.last_applied == len(log)


def test_a_read_of_a_missing_key_answers_none():
    server = make_leader(peers=())
    future = server.read(get_command("nothing"))
    server.step()
    assert future.result(timeout=0) == {"ok": True, "value": None}


def test_a_leader_with_followers_does_not_answer_before_one_of_them_echoes():
    server = make_leader()
    write(server, "x", "1")
    future = server.read(get_command("x"))
    for _ in range(5 * HEARTBEAT):
        server.step()
    assert not future.done()


def test_a_read_causes_a_heartbeat_round_in_the_same_step():
    server = make_leader()
    for peer in ("b", "c"):
        echo(server, peer)
    server.step(time_passed=False)
    before = len(server.transport.sent)
    server.read(get_command("x"))
    server.step()
    sent = heartbeats(server, before)
    assert sorted(message.receiver for message in sent) == ["b", "c"]
    assert {message.heartbeat_round for message in sent} == {1}


def test_a_read_is_answered_once_one_follower_echoes_its_heartbeat():
    server = make_leader()
    write(server, "x", "1")
    future = server.read(get_command("x"))
    server.step()
    assert not future.done()
    echo(server, "c")
    server.step()
    assert future.result(timeout=0) == {"ok": True, "value": "1"}


def test_a_refusal_from_a_follower_is_enough_to_confirm_the_leader():
    server = make_leader()
    write(server, "x", "1")
    future = server.read(get_command("x"))
    server.step()
    echo(server, "b", success=False)
    server.step()
    assert future.result(timeout=0) == {"ok": True, "value": "1"}


def test_an_echo_of_a_heartbeat_sent_before_the_read_does_not_answer_it():
    server = make_leader()
    write(server, "x", "1")
    old = heartbeats(server)[-1]
    future = server.read(get_command("x"))
    server.step()
    for peer in ("b", "c"):
        echo(server, peer, message=AppendEntries(**{**old.__dict__, "receiver": peer}))
    server.step()
    assert not future.done()
    echo(server, "b")
    server.step()
    assert future.done()


def test_in_a_cluster_of_five_a_read_needs_two_followers():
    server = make_leader(("b", "c", "d", "e"))
    future = server.read(get_command("x"))
    server.step()
    echo(server, "b")
    server.step()
    assert not future.done()
    echo(server, "e")
    server.step()
    assert future.result(timeout=0) == {"ok": True, "value": None}


def test_reads_given_in_one_step_share_one_heartbeat_round_and_are_all_answered():
    server = make_leader()
    write(server, "x", "1")
    server.step()
    before = len(server.transport.sent)
    futures = [server.read(get_command("x")) for _ in range(50)]
    server.step()
    assert len(heartbeats(server, before)) == 2
    echo(server, "b")
    server.step()
    assert [future.result(timeout=0) for future in futures] == [{"ok": True, "value": "1"}] * 50


def test_a_read_sees_everything_committed_before_it_was_given():
    server = make_leader()
    for number in range(5):
        write(server, "x", number)
        assert finish_read(server, server.read(get_command("x"))) == {"ok": True, "value": number}


def test_a_read_on_a_follower_is_refused_and_names_the_leader():
    server = make_server()
    server.transport.arriving.append(
        AppendEntries(sender="c", receiver="a", term=1, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0)
    )
    server.step()
    future = server.read(get_command("x"))
    server.step()
    assert future.result(timeout=0) == {"ok": False, "error": "not_leader", "leader": "c"}


def test_a_read_on_a_candidate_is_refused():
    server = make_server()
    while server.node.role == Role.FOLLOWER:
        server.step()
    assert server.node.role == Role.CANDIDATE
    future = server.read(get_command("x"))
    server.step()
    assert future.result(timeout=0)["error"] == "not_leader"


def test_a_new_leader_keeps_a_read_waiting_until_its_own_entry_is_committed():
    server = make_leader(ready=False)
    assert server.node.commit_index == 0
    future = server.read(get_command("x"))
    for _ in range(2 * HEARTBEAT):
        server.step()
    assert not future.done()
    assert all(message.heartbeat_round == 0 for message in heartbeats(server))

    echo(server, "b")
    server.step()
    assert server.node.commit_index == 1
    assert not future.done()
    server.step()
    echo(server, "b")
    server.step()
    assert future.result(timeout=0) == {"ok": True, "value": None}


def test_a_waiting_read_is_refused_when_the_leader_is_replaced():
    server = make_leader()
    future = server.read(get_command("x"))
    server.step()
    server.transport.arriving.append(
        AppendEntries(
            sender="c",
            receiver="a",
            term=server.node.current_term + 1,
            prev_log_index=1,
            prev_log_term=1,
            entries=(LogEntry(server.node.current_term + 1, None),),
            leader_commit=0,
        )
    )
    server.step()
    assert future.result(timeout=0) == {"ok": False, "error": "not_leader", "leader": "c"}


def test_a_read_from_an_earlier_time_as_leader_is_refused_even_if_the_node_leads_again():
    server = make_leader()
    future = server.read(get_command("x"))
    server.step()
    node = server.node
    node.handle(RequestVote(sender="b", receiver="a", term=node.current_term + 1, last_log_index=9, last_log_term=9))
    assert node.role == Role.FOLLOWER
    while node.role == Role.FOLLOWER:
        node.tick()
    node.handle(RequestVoteResponse(sender="c", receiver="a", term=node.current_term, vote_granted=True))
    assert node.role == Role.LEADER
    server.step()
    assert future.result(timeout=0)["error"] == "not_leader"


def test_a_leader_that_hears_nothing_back_never_answers_a_read():
    server = make_leader()
    write(server, "x", "1")
    futures = []
    for _ in range(20 * HEARTBEAT):
        futures.append(server.read(get_command("x")))
        server.step()
    assert server.node.role != Role.LEADER
    assert all(future.result(timeout=0)["error"] == "not_leader" for future in futures[:-1])


def test_a_command_that_is_not_a_read_gets_the_stores_error_and_changes_nothing():
    server = make_leader(peers=())
    future = server.read(set_command("x", "sneaky"))
    server.step()
    answer = future.result(timeout=0)
    assert answer["ok"] is False and isinstance(answer["error"], str)
    assert server.store.snapshot() == {}


def test_a_read_cancelled_before_the_server_saw_it_is_dropped():
    server = make_leader(peers=())
    future = server.read(get_command("x"))
    assert future.cancel()
    server.step()
    assert future.cancelled()


def test_waiting_and_new_reads_are_refused_when_the_server_needs_repair():
    server = make_leader()
    waiting = server.read(get_command("x"))
    server.step()
    assert not waiting.done()
    server.persistence.error = OSError("disk full")
    server.submit(set_command("y", "2"))
    queued = server.read(get_command("x"))
    server.step()
    assert server.failure == "OSError: disk full"
    late = server.read(get_command("x"))
    server.step()
    for future in (waiting, queued, late):
        answer = future.result(timeout=0)
        assert answer["ok"] is False and answer["error"] == "repair_required"


def test_writes_and_reads_given_together_are_all_answered():
    server = make_leader()
    write(server, "x", "old")
    written = server.submit(set_command("x", "new"))
    read = server.read(get_command("x"))
    for _ in range(4):
        server.step()
        for peer in ("b", "c"):
            echo(server, peer)
    server.step()
    assert written.result(timeout=0) == {"ok": True, "value": "new"}
    assert read.result(timeout=0)["value"] in ("old", "new")
    assert finish_read(server, server.read(get_command("x"))) == {"ok": True, "value": "new"}


def break_the_store_after(server, good_queries):
    query = server.store.query
    calls = []

    def breaking(command):
        calls.append(command)
        if len(calls) > good_queries:
            raise OSError("disk gone")
        return query(command)

    server.store.query = breaking


def test_a_store_that_fails_between_two_reads_leaves_the_first_answer_and_refuses_the_rest():
    server = make_leader(peers=())
    write(server, "x", "1")
    futures = [server.read(get_command("x")) for _ in range(3)]
    break_the_store_after(server, 1)
    server.step()
    assert futures[0].result(timeout=0) == {"ok": True, "value": "1"}
    for future in futures[1:]:
        assert future.result(timeout=0) == {"ok": False, "error": "repair_required", "leader": None}
    assert server.failure == "OSError: disk gone"
    assert server.status["health"] == "repair_required"
    assert server.reading == []


def test_after_a_store_failed_during_reads_the_server_keeps_refusing_without_raising():
    server = make_leader(peers=())
    write(server, "x", "1")
    first = [server.read(get_command("x")) for _ in range(2)]
    break_the_store_after(server, 1)
    server.step()
    late = [server.read(get_command("x")), server.submit(set_command("x", "2"))]
    for _ in range(3):
        server.step()
    assert all(future.result(timeout=0)["error"] == "repair_required" for future in late + first[1:])
    assert first[0].result(timeout=0) == {"ok": True, "value": "1"}
