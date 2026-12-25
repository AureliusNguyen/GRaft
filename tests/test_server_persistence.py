"""A server saves its node's term, vote and log before it sends a message or applies an entry, and sends nothing once saving failed."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVote, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.persistence.base import SavedState
from graft.raft.persistence.sqlite import SQLitePersistence
from graft.raft.server import RaftServer
from graft.store.in_memory import MemoryStore
from graft.transport.base import Transport
from tests.fakes import FakePersistence

TIMEOUT = 10
HEARTBEAT = 3


class DiskFailure(Exception):
    pass


def state_of(node):
    return SavedState(node.current_term, node.voted_for, tuple(node.log.entries_from(1)))


class CheckingTransport(Transport):
    def __init__(self):
        self.server = None
        self.arriving = []
        self.sent = []

    def send_to(self, receiver, message):
        saved, held = self.server.persistence.load(), state_of(self.server.node)
        assert saved == held, f"{message} was sent while the disk held {saved} and the node held {held}"
        self.sent.append(message)

    def receive(self):
        arrived, self.arriving = self.arriving, []
        return arrived


class CheckingStore(MemoryStore):
    def __init__(self):
        super().__init__()
        self.server = None

    def apply(self, index, command):
        saved, held = self.server.persistence.load(), state_of(self.server.node)
        assert saved == held, f"index {index} was applied while the disk held {saved} and the node held {held}"
        return super().apply(index, command)


def make_node(peers=("b", "c")):
    return RaftNode(
        Settings(
            node_id="a",
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
        ),
        rng=random.Random(0),
    )


def make_server(node=None, persistence=None, peers=("b", "c")):
    node = node or make_node(peers)
    persistence = persistence or FakePersistence()
    transport, store = CheckingTransport(), CheckingStore()
    server = RaftServer(node, transport, store, persistence)
    transport.server = store.server = server
    return server


def restored_server(current_term=0, voted_for=None, entries=(), peers=("b", "c")):
    persistence = FakePersistence(current_term, voted_for, entries)
    node = make_node(peers)
    node.restore(persistence.load())
    return make_server(node, persistence)


def deliver(server, *messages):
    server.transport.arriving.extend(messages)
    server.transport.sent.clear()
    server.step()
    return list(server.transport.sent)


def vote_request(sender, term, last_log_index=0, last_log_term=0):
    return RequestVote(
        sender=sender, receiver="a", term=term, last_log_index=last_log_index, last_log_term=last_log_term
    )


def append_entries(sender, term, prev_log_index, prev_log_term, entries=(), leader_commit=0):
    return AppendEntries(
        sender=sender,
        receiver="a",
        term=term,
        prev_log_index=prev_log_index,
        prev_log_term=prev_log_term,
        entries=tuple(entries),
        leader_commit=leader_commit,
    )


def step_until_sent(server):
    for _ in range(3 * TIMEOUT):
        server.transport.sent.clear()
        server.step()
        if server.transport.sent:
            return list(server.transport.sent)
    raise AssertionError("the server never sent anything")


def lead(server):
    step_until_sent(server)
    term = server.node.current_term
    deliver(server, RequestVoteResponse(sender="b", receiver="a", term=term, vote_granted=True))
    assert server.node.role == Role.LEADER
    return term


def test_creating_a_server_saves_nothing_and_leaves_the_node_alone():
    persistence = FakePersistence(3, "b", (LogEntry(1, "x"),))
    node = make_node()
    node.restore(persistence.load())
    server = make_server(node, persistence)
    assert persistence.saves == []
    assert state_of(server.node) == SavedState(3, "b", (LogEntry(1, "x"),))
    assert server.status["term"] == 3


def test_a_node_that_does_nothing_new_is_never_saved():
    server = make_server()
    for _ in range(TIMEOUT - 1):
        server.step()
    assert server.persistence.saves == []


def test_a_restored_node_that_does_nothing_new_is_never_saved():
    server = restored_server(4, "b", (LogEntry(1, "x"), LogEntry(4, "y")))
    for _ in range(TIMEOUT - 1):
        server.step()
    assert server.persistence.saves == []


def test_a_granted_vote_is_saved_before_the_grant_is_sent():
    server = make_server()
    sent = deliver(server, vote_request("b", term=1))
    assert sent == [RequestVoteResponse(sender="a", receiver="b", term=1, vote_granted=True)]
    assert server.persistence.saves == [(1, "b", None, ())]


def test_a_newer_term_is_saved_even_when_the_vote_is_refused():
    server = restored_server(1, None, (LogEntry(1, "x"),))
    sent = deliver(server, vote_request("b", term=2))
    assert sent == [RequestVoteResponse(sender="a", receiver="b", term=2, vote_granted=False)]
    assert server.persistence.saves == [(2, None, None, ())]


def test_a_refusal_that_changes_nothing_is_not_saved():
    server = make_server()
    deliver(server, vote_request("b", term=1))
    sent = deliver(server, vote_request("c", term=1))
    assert sent == [RequestVoteResponse(sender="a", receiver="c", term=1, vote_granted=False)]
    assert server.persistence.saves == [(1, "b", None, ())]


def test_a_repeated_grant_is_not_saved_again():
    server = make_server()
    deliver(server, vote_request("b", term=1))
    assert deliver(server, vote_request("b", term=1))[0].vote_granted is True
    assert len(server.persistence.saves) == 1


def test_a_new_election_is_saved_once_before_the_vote_requests_are_sent():
    server = make_server()
    sent = step_until_sent(server)
    assert len(sent) == 2 and all(isinstance(message, RequestVote) for message in sent)
    assert server.persistence.saves == [(1, "a", None, ())]


def test_received_entries_are_saved_before_they_are_confirmed():
    server = make_server()
    new = (LogEntry(1, "x"), LogEntry(1, "y"))
    sent = deliver(server, append_entries("b", 1, 0, 0, new))
    assert sent == [AppendEntriesResponse(sender="a", receiver="b", term=1, success=True, match_index=2)]
    assert server.persistence.saves == [(1, None, 1, new)]
    assert server.persistence.load() == SavedState(1, None, new)


def test_only_the_new_entries_are_written():
    old = (LogEntry(1, "x"), LogEntry(1, "y"))
    server = restored_server(1, None, old)
    new = (LogEntry(1, "z"),)
    deliver(server, append_entries("b", 1, 2, 1, new))
    assert server.persistence.saves == [(1, None, 3, new)]
    assert server.persistence.load().entries == old + new


def test_a_replaced_tail_is_written_from_the_first_changed_entry():
    old = (LogEntry(1, "x"), LogEntry(1, "y"), LogEntry(1, "z"))
    server = restored_server(1, None, old)
    new = (LogEntry(2, "other"),)
    deliver(server, append_entries("b", 2, 1, 1, new))
    assert server.persistence.saves == [(2, None, 2, new)]
    assert server.persistence.load() == SavedState(2, None, old[:1] + new)


def test_the_log_is_marked_saved_after_a_save():
    server = make_server()
    deliver(server, append_entries("b", 1, 0, 0, (LogEntry(1, "x"),)))
    assert server.node.log.unsaved_from is None


def test_heartbeats_that_bring_nothing_new_are_not_saved():
    server = make_server()
    deliver(server, append_entries("b", 1, 0, 0, (LogEntry(1, "x"),)))
    for _ in range(5):
        sent = deliver(server, append_entries("b", 1, 1, 1, (), leader_commit=1))
        assert sent[0].success is True
    assert len(server.persistence.saves) == 1


def test_entries_resent_by_the_leader_are_not_saved_again():
    server = make_server()
    new = (LogEntry(1, "x"), LogEntry(1, "y"))
    deliver(server, append_entries("b", 1, 0, 0, new))
    deliver(server, append_entries("b", 1, 0, 0, new))
    assert len(server.persistence.saves) == 1


def test_several_messages_in_one_step_never_send_anything_unsaved():
    server = make_server()
    sent = deliver(
        server,
        vote_request("b", term=1),
        append_entries("c", 2, 0, 0, (LogEntry(2, "x"),)),
        vote_request("b", term=3, last_log_index=1, last_log_term=2),
    )
    assert [type(message) for message in sent] == [RequestVoteResponse, AppendEntriesResponse, RequestVoteResponse]
    assert server.persistence.load() == SavedState(3, "b", (LogEntry(2, "x"),))


def test_a_leader_saves_a_command_before_sending_it_to_followers():
    server = make_server()
    term = lead(server)
    saves_before = len(server.persistence.saves)
    server.submit({"op": "set", "key": "x", "value": "1"})
    sent = step_until_sent(server)
    entry = LogEntry(term, {"op": "set", "key": "x", "value": "1"})
    assert all(message.entries == (LogEntry(term, None), entry) for message in sent)
    assert server.persistence.saves[saves_before:] == [(term, "a", 2, (entry,))]


def test_several_commands_in_one_step_are_saved_together():
    server = make_server()
    term = lead(server)
    saves_before = len(server.persistence.saves)
    for number in range(3):
        server.submit(number)
    step_until_sent(server)
    assert server.persistence.saves[saves_before:] == [
        (term, "a", 2, (LogEntry(term, 0), LogEntry(term, 1), LogEntry(term, 2)))
    ]


def test_an_idle_leader_is_not_saved_again():
    server = make_server()
    lead(server)
    saves_before = len(server.persistence.saves)
    for _ in range(10 * HEARTBEAT):
        deliver(server, AppendEntriesResponse(sender="b", receiver="a", term=1, success=True, match_index=0))
    assert server.node.role == Role.LEADER
    assert len(server.persistence.saves) == saves_before


def test_a_command_is_saved_before_it_is_applied():
    server = make_server(peers=())
    for _ in range(3 * TIMEOUT):
        server.step()
    assert server.node.role == Role.LEADER
    future = server.submit({"op": "set", "key": "y", "value": "2"})
    server.step()
    assert future.result(timeout=0) == {"ok": True, "value": "2"}
    assert server.store.snapshot() == {"y": "2"}
    assert server.persistence.load().entries == (
        LogEntry(1, None),
        LogEntry(1, {"op": "set", "key": "y", "value": "2"}),
    )


def test_a_node_changed_before_the_server_existed_is_saved_before_anything_is_sent():
    node = make_node()
    node.start_election()
    server = make_server(node)
    assert server.persistence.saves == []
    server.transport.arriving.append(RequestVoteResponse(sender="b", receiver="a", term=1, vote_granted=True))
    server.step()
    assert server.node.role == Role.LEADER
    assert len(server.transport.sent) == 2
    assert server.persistence.saves == [(1, "a", 1, (LogEntry(1, None),))]


def test_a_vote_that_cannot_be_saved_is_never_sent():
    server = make_server()
    server.persistence.error = DiskFailure("disk full")
    server.transport.arriving.append(vote_request("b", term=1))
    server.step()
    assert server.failure == "DiskFailure: disk full"
    assert server.transport.sent == []
    assert server.persistence.load() == SavedState(0, None, ())


def test_entries_that_cannot_be_saved_are_never_confirmed():
    server = make_server()
    server.persistence.error = DiskFailure("disk full")
    server.transport.arriving.append(append_entries("b", 1, 0, 0, (LogEntry(1, "x"),)))
    server.step()
    assert server.failure == "DiskFailure: disk full"
    assert server.transport.sent == []


def test_an_election_that_cannot_be_saved_asks_nobody_for_votes():
    server = make_server()
    server.persistence.error = DiskFailure("disk full")
    for _ in range(3 * TIMEOUT):
        server.step()
    assert server.failure == "DiskFailure: disk full"
    assert server.transport.sent == []


def test_a_command_that_cannot_be_saved_is_not_sent_or_applied_and_is_refused():
    server = make_server(peers=())
    for _ in range(3 * TIMEOUT):
        server.step()
    assert server.node.role == Role.LEADER
    server.persistence.error = DiskFailure("disk full")
    future = server.submit({"op": "set", "key": "x", "value": "1"})
    server.step()
    assert server.failure == "DiskFailure: disk full"
    assert future.result(timeout=0)["ok"] is False
    assert future.result(timeout=0)["error"] == "repair_required"
    assert server.store.last_applied == 1
    assert server.store.snapshot() == {}


def test_entries_whose_save_failed_are_never_confirmed_even_when_the_disk_works_again():
    server = make_server()
    new = (LogEntry(1, "x"), LogEntry(1, "y"))
    server.persistence.error = DiskFailure("disk full")
    server.transport.arriving.append(append_entries("b", 1, 0, 0, new))
    server.step()
    assert server.node.log.unsaved_from == 1

    server.persistence.error = None
    sent = deliver(server, append_entries("b", 1, 2, 1, (LogEntry(1, "z"),)))
    assert sent == []
    assert server.persistence.saves == []
    assert server.persistence.load() == SavedState(0, None, ())


def test_a_vote_whose_save_failed_is_never_saved_or_sent_later():
    server = make_server()
    server.persistence.error = DiskFailure("disk full")
    server.transport.arriving.append(vote_request("b", term=1))
    server.step()

    server.persistence.error = None
    for _ in range(3 * TIMEOUT):
        server.step()
    assert server.persistence.saves == []
    assert server.transport.sent == []


def reopen(path, peers=("b", "c")):
    persistence = SQLitePersistence(path)
    node = make_node(peers)
    node.restore(persistence.load())
    return make_server(node, persistence)


def test_a_vote_saved_to_a_real_file_is_still_binding_after_a_crash(tmp_path):
    path = tmp_path / "raft.db"
    server = reopen(path)
    assert deliver(server, vote_request("b", term=1))[0].vote_granted is True
    server.persistence.close()

    restarted = reopen(path)
    assert (restarted.node.current_term, restarted.node.voted_for) == (1, "b")
    assert deliver(restarted, vote_request("c", term=1)) == [
        RequestVoteResponse(sender="a", receiver="c", term=1, vote_granted=False)
    ]
    assert deliver(restarted, vote_request("b", term=1)) == [
        RequestVoteResponse(sender="a", receiver="b", term=1, vote_granted=True)
    ]
    restarted.persistence.close()


def test_a_vote_that_a_real_file_refused_to_save_is_never_sent(tmp_path):
    path = tmp_path / "raft.db"
    server = reopen(path)
    server.persistence.close()
    server.transport.arriving.append(vote_request("b", term=1))
    server.step()
    assert server.failure is not None and "ProgrammingError" in server.failure
    assert server.transport.sent == []

    restarted = reopen(path)
    assert state_of(restarted.node) == SavedState(0, None, ())
    assert deliver(restarted, vote_request("c", term=1))[0].vote_granted is True
    restarted.persistence.close()


def test_confirmed_entries_are_in_the_real_file_after_a_crash(tmp_path):
    path = tmp_path / "raft.db"
    server = reopen(path)
    first = (LogEntry(1, {"op": "set", "key": "x", "value": 1}), LogEntry(1, None))
    assert deliver(server, append_entries("b", 1, 0, 0, first))[0].match_index == 2
    deliver(server, append_entries("b", 3, 1, 1, (LogEntry(3, "replaced"),)))
    server.persistence.close()

    restarted = reopen(path)
    assert state_of(restarted.node) == SavedState(3, None, (first[0], LogEntry(3, "replaced")))
    assert deliver(restarted, append_entries("b", 3, 2, 3, (LogEntry(3, "next"),))) == [
        AppendEntriesResponse(sender="a", receiver="b", term=3, success=True, match_index=3)
    ]
    restarted.persistence.close()


def test_a_leader_that_crashes_comes_back_as_a_follower_with_its_log(tmp_path):
    path = tmp_path / "raft.db"
    server = reopen(path)
    term = lead(server)
    server.submit("x")
    step_until_sent(server)
    server.persistence.close()

    restarted = reopen(path)
    assert restarted.node.role == Role.FOLLOWER
    assert state_of(restarted.node) == SavedState(term, "a", (LogEntry(term, None), LogEntry(term, "x")))
    assert deliver(restarted, vote_request("b", term=term))[0].vote_granted is False
    restarted.persistence.close()


def test_a_node_that_was_not_restored_cannot_overwrite_a_newer_file(tmp_path):
    path = tmp_path / "raft.db"
    first = SQLitePersistence(path)
    first.save(5, "c", 1, (LogEntry(5, "x"),))
    first.close()

    persistence = SQLitePersistence(path)
    server = make_server(make_node(), persistence)
    server.step()
    assert server.failure is not None and server.failure.startswith("ValueError")
    assert server.transport.sent == []
    assert persistence.load() == SavedState(5, "c", (LogEntry(5, "x"),))
    persistence.close()
