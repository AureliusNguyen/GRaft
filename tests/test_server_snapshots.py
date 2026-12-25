"""A server snapshots its store once enough entries are applied, saves a snapshot before it tells anyone, and rebuilds its store from one."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, InstallSnapshot, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.persistence.base import SavedState
from graft.raft.persistence.sqlite import SQLitePersistence
from graft.raft.server import RaftServer
from graft.store.in_memory import MemoryStore
from graft.transport.base import Transport
from tests.fakes import FakePersistence
from tests.snapshots import install_whole

TIMEOUT = 10
HEARTBEAT = 3
THRESHOLD = 5


class DiskFailure(Exception):
    pass


def state_of(node):
    first = node.log.snapshot_index + 1
    return SavedState(
        node.current_term,
        node.voted_for,
        tuple(node.log.entries_from(first)),
        node.log.snapshot_index,
        node.log.snapshot_term,
        node.snapshot,
    )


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
        self.installed = []

    def install_snapshot(self, snapshot):
        saved = self.server.persistence.load()
        assert saved.snapshot == snapshot, f"a snapshot was put into the store while the disk held {saved.snapshot}"
        self.installed.append(snapshot)
        return super().install_snapshot(snapshot)


def set_command(key, value, request_id=None):
    command = {"op": "set", "key": key, "value": value}
    return command if request_id is None else {**command, "request_id": request_id}


def snapshot_at(index, **data):
    return {"last_applied": index, "data": data, "requests": {}}


def make_entries(*terms, start=1):
    return tuple(LogEntry(term, set_command(f"e{position}", position)) for position, term in enumerate(terms, start=start))


def make_node(peers=()):
    return RaftNode(
        Settings(
            node_id="a",
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
        ),
        rng=random.Random(0),
    )


def make_server(peers=(), persistence=None, store=None, **options):
    persistence = FakePersistence() if persistence is None else persistence
    node = make_node(peers)
    node.restore(persistence.load())
    transport = CheckingTransport()
    store = CheckingStore() if store is None else store
    server = RaftServer(node, transport, store, persistence, **options)
    transport.server = server
    store.server = server
    return server


def lead(server):
    node = server.node
    for _ in range(3 * TIMEOUT):
        server.step()
        if node.role == Role.CANDIDATE:
            deliver(server, RequestVoteResponse(sender="b", receiver="a", term=node.current_term, vote_granted=True))
        if node.role == Role.LEADER:
            server.transport.sent.clear()
            return server
    raise AssertionError("the node did not become leader")


def write(server, *commands):
    futures = [server.submit(command) for command in commands]
    server.step()
    return [future.result(timeout=0) for future in futures]


def install(snapshot_index=5, snapshot_term=2, term=3, snapshot=None):
    return install_whole(
        sender="b",
        receiver="a",
        term=term,
        snapshot_index=snapshot_index,
        snapshot_term=snapshot_term,
        snapshot=snapshot_at(snapshot_index, x=1) if snapshot is None else snapshot,
    )


def deliver(server, *messages):
    server.transport.arriving.extend(messages)
    server.step()


def test_a_server_without_a_threshold_never_takes_a_snapshot():
    server = lead(make_server())
    write(server, *[set_command("k", value) for value in range(30)])
    assert server.failure is None
    assert server.node.log.snapshot_index == 0
    assert server.node.snapshot is None
    assert server.persistence.load().snapshot is None
    assert server.store.last_applied == 31


def test_no_snapshot_is_taken_below_the_threshold():
    server = lead(make_server(snapshot_threshold=THRESHOLD))
    write(server, *[set_command("k", value) for value in range(THRESHOLD - 2)])
    assert server.store.last_applied == THRESHOLD - 1
    assert server.node.log.snapshot_index == 0
    assert server.persistence.load().snapshot is None


def test_a_snapshot_is_taken_once_the_threshold_of_applied_entries_is_reached():
    server = lead(make_server(snapshot_threshold=THRESHOLD))
    write(server, *[set_command(f"k{value}", value) for value in range(THRESHOLD - 1)])
    assert server.failure is None
    assert server.store.last_applied == THRESHOLD
    assert (server.node.log.snapshot_index, server.node.log.snapshot_term) == (THRESHOLD, server.node.current_term)
    assert server.node.log.last_index == THRESHOLD
    assert {**server.node.snapshot, **server.store.take_snapshot()} == server.node.snapshot
    assert server.node.snapshot["last_applied"] == THRESHOLD
    assert server.node.snapshot["data"] == {f"k{value}": value for value in range(THRESHOLD - 1)}


def test_a_snapshot_is_saved_in_the_step_that_takes_it():
    server = lead(make_server(snapshot_threshold=THRESHOLD))
    write(server, *[set_command("k", value) for value in range(THRESHOLD - 1)])
    assert server.persistence.load() == state_of(server.node)
    assert server.persistence.load().snapshot_index == THRESHOLD
    assert server.persistence.load().entries == ()


def test_snapshots_keep_being_taken_so_the_log_stays_short():
    server = lead(make_server(snapshot_threshold=THRESHOLD))
    seen = set()
    for value in range(40):
        write(server, set_command("k", value))
        log = server.node.log
        assert log.last_index - log.snapshot_index < THRESHOLD
        assert server.persistence.load() == state_of(server.node)
        seen.add(log.snapshot_index)
    assert server.failure is None
    assert len(seen) >= 40 // THRESHOLD
    assert server.store.snapshot() == {"k": 39}


def test_many_entries_applied_in_one_step_are_covered_by_one_snapshot():
    server = lead(make_server(snapshot_threshold=THRESHOLD))
    write(server, *[set_command("k", value) for value in range(23)])
    assert server.node.log.snapshot_index == 24
    assert len(server.persistence.snapshots) == 1


def test_writes_and_reads_are_answered_as_before_while_snapshots_are_taken():
    server = lead(make_server(snapshot_threshold=THRESHOLD))
    for value in range(20):
        [answer] = write(server, set_command("k", value))
        assert answer["ok"] is True
    reading = server.read({"op": "get", "key": "k"})
    for _ in range(2 * HEARTBEAT):
        server.step()
    assert reading.result(timeout=0) == server.store.query({"op": "get", "key": "k"})
    assert reading.result(timeout=0)["ok"] is True


def test_a_retried_write_is_recognized_after_its_entry_was_dropped_from_the_log():
    server = lead(make_server(snapshot_threshold=THRESHOLD))
    [first] = write(server, set_command("k", "first", request_id="r1"))
    write(server, *[set_command("k", value) for value in range(10)])
    assert server.node.log.snapshot_index > 2
    [again] = write(server, set_command("k", "first", request_id="r1"))
    assert again == first
    assert server.store.snapshot() == {"k": 9}


def test_a_follower_that_gets_a_snapshot_saves_it_fills_its_store_and_confirms():
    server = make_server(peers=("b", "c"))
    deliver(server, install())
    assert server.failure is None
    assert server.transport.sent == [
        AppendEntriesResponse(sender="a", receiver="b", term=3, success=True, match_index=5)
    ]
    assert server.persistence.load() == SavedState(3, None, (), 5, 2, snapshot_at(5, x=1))
    assert server.store.last_applied == 5
    assert server.store.snapshot() == {"x": 1}
    assert server.store.installed == [snapshot_at(5, x=1)]
    assert server.status["last_applied"] == 5 and server.status["commit_index"] == 5


def test_a_snapshot_is_saved_before_anything_else_is_done_with_it():
    journal = []
    server = make_server(peers=("b", "c"), persistence=FakePersistence(journal=journal))
    deliver(server, install())
    assert journal[0] == ("save_snapshot", 5, 2)
    assert server.persistence.snapshots == [(5, 2, snapshot_at(5, x=1))]


def test_a_follower_keeps_the_saved_entries_that_follow_a_snapshot_it_agrees_with():
    held = make_entries(1, 1, 2, 2, 2, 3, 3)
    server = make_server(peers=("b", "c"), persistence=FakePersistence(3, None, held))
    deliver(server, install())
    assert server.failure is None
    assert server.persistence.load() == SavedState(3, None, held[5:], 5, 2, snapshot_at(5, x=1))
    assert server.store.last_applied == 5


def test_a_follower_drops_the_saved_entries_that_disagree_with_a_snapshot():
    held = make_entries(1, 1, 1, 1, 1, 1, 1)
    server = make_server(peers=("b", "c"), persistence=FakePersistence(1, None, held))
    deliver(server, install())
    assert server.failure is None
    assert server.persistence.load() == SavedState(3, None, (), 5, 2, snapshot_at(5, x=1))


def test_entries_that_arrive_after_a_snapshot_are_applied_on_top_of_it():
    server = make_server(peers=("b", "c"))
    deliver(server, install())
    more = (LogEntry(3, set_command("y", 2)), LogEntry(3, set_command("x", 3)))
    deliver(
        server,
        AppendEntries(sender="b", receiver="a", term=3, prev_log_index=5, prev_log_term=2, entries=more, leader_commit=7),
    )
    assert server.failure is None
    assert server.store.last_applied == 7
    assert server.store.snapshot() == {"x": 3, "y": 2}


def test_a_snapshot_the_follower_already_applied_is_confirmed_and_changes_nothing():
    server = make_server(peers=("b", "c"))
    deliver(server, install(snapshot_index=9, snapshot_term=3, snapshot=snapshot_at(9, x=9)))
    deliver(server, install())
    assert server.failure is None
    assert server.transport.sent[-1].success is True and server.transport.sent[-1].match_index == 5
    assert server.store.installed == [snapshot_at(9, x=9)]
    assert len(server.persistence.snapshots) == 1
    assert server.store.snapshot() == {"x": 9}


def test_a_restarted_server_fills_an_empty_store_from_its_saved_snapshot():
    held = make_entries(3, 3, start=6)
    persistence = FakePersistence(3, None, ())
    persistence.save_snapshot(5, 2, snapshot_at(5, x=1))
    persistence.save(3, None, 6, held)
    server = make_server(peers=("b", "c"), persistence=persistence)
    assert server.node.commit_index == 5
    server.step()
    assert server.failure is None
    assert server.store.last_applied == 5
    assert server.store.snapshot() == {"x": 1}
    assert server.transport.sent == []


def test_a_restarted_server_leaves_alone_a_store_that_is_ahead_of_its_snapshot():
    persistence = FakePersistence(3, None, ())
    persistence.save_snapshot(5, 2, snapshot_at(5, x=1))
    persistence.save(3, None, 6, make_entries(3, 3, start=6))
    store = CheckingStore()
    MemoryStore.install_snapshot(store, snapshot_at(7, x="newer"))
    server = make_server(peers=("b", "c"), persistence=persistence, store=store)
    server.step()
    assert server.failure is None
    assert store.installed == []
    assert store.last_applied == 7
    assert store.snapshot() == {"x": "newer"}


def test_a_store_that_is_at_the_snapshot_is_not_filled_again():
    persistence = FakePersistence(3, None, ())
    persistence.save_snapshot(5, 2, snapshot_at(5, x=1))
    store = CheckingStore()
    MemoryStore.install_snapshot(store, snapshot_at(5, x=1))
    server = make_server(peers=("b", "c"), persistence=persistence, store=store)
    server.step()
    assert store.installed == []


def test_a_command_waiting_at_an_index_a_snapshot_covers_is_answered_as_unknown():
    server = lead(make_server(peers=("b", "c")))
    waiting = server.submit(set_command("x", "mine"))
    server.step()
    assert not waiting.done()
    newer_term = server.node.current_term + 1
    deliver(server, install(snapshot_index=4, snapshot_term=newer_term, term=newer_term))
    assert server.failure is None
    assert waiting.result(timeout=0) == {"ok": False, "error": "unknown_outcome", "leader": "b"}
    assert server.store.last_applied == 4


def test_a_command_waiting_past_a_snapshot_that_replaced_the_log_is_answered_as_not_committed():
    server = lead(make_server(peers=("b", "c")))
    first, second, third = (server.submit(set_command("x", value)) for value in range(3))
    server.step()
    newer_term = server.node.current_term + 1
    deliver(server, install(snapshot_index=3, snapshot_term=newer_term, term=newer_term))
    assert server.failure is None
    assert first.result(timeout=0)["error"] == "unknown_outcome"
    assert second.result(timeout=0)["error"] == "unknown_outcome"
    assert third.result(timeout=0) == {"ok": False, "error": "not_committed", "leader": "b"}


def test_a_snapshot_that_cannot_be_saved_stops_the_server_before_it_answers_or_fills_the_store():
    server = make_server(peers=("b", "c"))
    server.persistence.error = DiskFailure("disk full")
    deliver(server, install())
    assert server.failure == "DiskFailure: disk full"
    assert server.status["health"] == "repair_required"
    assert server.transport.sent == []
    assert server.store.last_applied == 0
    assert server.store.installed == []


def test_a_snapshot_of_its_own_that_cannot_be_saved_stops_the_server():
    server = lead(make_server(snapshot_threshold=THRESHOLD))
    write(server, *[set_command("k", value) for value in range(THRESHOLD - 2)])
    original = server.persistence.save_snapshot

    def failing(*arguments):
        raise DiskFailure("disk full")

    server.persistence.save_snapshot = failing
    write(server, set_command("k", "last"))
    assert server.failure == "DiskFailure: disk full"
    server.persistence.save_snapshot = original
    assert server.persistence.load().snapshot is None


def test_a_server_restarted_from_a_real_file_gets_its_data_back_from_the_snapshot_and_the_entries_after_it(tmp_path):
    path = tmp_path / "raft.db"
    server = lead(make_server(persistence=SQLitePersistence(path), store=MemoryStore(), snapshot_threshold=THRESHOLD))
    write(server, set_command("a", 1, request_id="r1"))
    write(server, *[set_command(f"k{value}", value) for value in range(3)])
    write(server, *[set_command(f"later{value}", value) for value in range(3)])
    assert server.failure is None
    expected, applied = server.store.snapshot(), server.store.last_applied
    saved = server.persistence.load()
    assert (saved.snapshot_index, len(saved.entries), applied) == (THRESHOLD, 3, THRESHOLD + 3)
    server.persistence.close()

    again = lead(make_server(persistence=SQLitePersistence(path), store=MemoryStore(), snapshot_threshold=THRESHOLD))
    assert again.failure is None
    assert again.store.last_applied >= applied
    assert again.store.snapshot() == expected
    [retry] = write(again, set_command("a", "again", request_id="r1"))
    assert retry["ok"] is True
    assert again.store.snapshot() == expected
    again.persistence.close()


def test_a_follower_that_got_a_snapshot_keeps_it_across_a_restart_from_a_real_file(tmp_path):
    path = tmp_path / "raft.db"
    server = make_server(peers=("b", "c"), persistence=SQLitePersistence(path), store=MemoryStore())
    server.transport.arriving.append(install())
    server.step()
    assert server.failure is None
    server.persistence.close()

    again = make_server(peers=("b", "c"), persistence=SQLitePersistence(path), store=MemoryStore())
    assert (again.node.log.snapshot_index, again.node.log.snapshot_term, again.node.current_term) == (5, 2, 3)
    again.step()
    assert again.store.snapshot() == {"x": 1}
    again.persistence.close()
