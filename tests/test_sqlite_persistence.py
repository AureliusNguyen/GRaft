"""The SQLite persistence keeps a node's term, vote and log in a file that survives restarts, crashes and refused saves."""

import itertools
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from graft.raft.persistence.sqlite import SQLitePersistence
from tests.persistence_contract import *

REPO = Path(__file__).parent.parent

SAVE_THEN_DIE = """
import os
import sys
from graft.raft.log import LogEntry
from graft.raft.persistence.sqlite import SQLitePersistence

persistence = SQLitePersistence(sys.argv[1])
persistence.save(3, "b", 1, (LogEntry(1, {"op": "set", "key": "x", "value": 1}), LogEntry(3, None)))
persistence.save(4, "c", 2, (LogEntry(4, "replaced"),))
os._exit(1)
"""

SAVE_FOREVER = """
import sys
from graft.raft.log import LogEntry
from graft.raft.persistence.sqlite import SQLitePersistence

persistence = SQLitePersistence(sys.argv[1])
state = persistence.load()
term = state.current_term
while True:
    term += 1
    persistence.save(term, f"node{term}", 1, tuple(LogEntry(term, term) for _ in range(20)))
    print("saving", flush=True)
"""


@pytest.fixture
def new_persistence(tmp_path):
    numbers = itertools.count()
    opened = []

    def make():
        persistence = SQLitePersistence(tmp_path / f"raft{next(numbers)}.db")
        opened.append(persistence)
        return persistence

    yield make
    for persistence in opened:
        persistence.close()


@pytest.fixture
def random_runs():
    return 8


@pytest.fixture
def path(tmp_path):
    return tmp_path / "raft.db"


def reopened_state(path):
    persistence = SQLitePersistence(path)
    state = persistence.load()
    persistence.close()
    return state


def test_it_creates_a_real_sqlite_file(path):
    persistence = SQLitePersistence(path)
    persistence.save(1, "a", 1, entries(1))
    persistence.close()
    assert path.exists()
    connection = sqlite3.connect(path)
    tables = connection.execute("select count(*) from sqlite_master where type = 'table'").fetchone()[0]
    connection.close()
    assert tables >= 1


def test_the_path_can_be_given_as_text(tmp_path):
    persistence = SQLitePersistence(str(tmp_path / "text.db"))
    persistence.save(1, "a")
    persistence.close()
    assert reopened_state(tmp_path / "text.db") == SavedState(1, "a", ())


def test_a_new_file_reopened_without_saving_is_still_empty(path):
    SQLitePersistence(path).close()
    assert reopened_state(path) == SavedState(0, None, ())


def test_the_term_and_vote_survive_closing_and_reopening(path):
    persistence = SQLitePersistence(path)
    persistence.save(7, "c")
    persistence.close()
    assert reopened_state(path) == SavedState(7, "c", ())


def test_a_term_without_a_vote_survives_reopening(path):
    persistence = SQLitePersistence(path)
    persistence.save(3, "b")
    persistence.save(4, None)
    persistence.close()
    state = reopened_state(path)
    assert state == SavedState(4, None, ())
    assert state.voted_for is None


def test_the_entries_survive_closing_and_reopening(path):
    persistence = SQLitePersistence(path)
    persistence.save(2, None, 1, entries(1, 1, 2))
    persistence.close()
    assert reopened_state(path) == SavedState(2, None, entries(1, 1, 2))


def test_a_replaced_tail_survives_reopening(path):
    persistence = SQLitePersistence(path)
    persistence.save(2, None, 1, entries(1, 1, 2, 2))
    persistence.save(3, None, 2, (LogEntry(3, "new"),))
    persistence.close()
    assert reopened_state(path) == SavedState(3, None, entries(1) + (LogEntry(3, "new"),))


def test_command_types_are_kept_across_reopening(path):
    commands = [None, "text", "", 7, 0, 2.5, True, False, [1, "two"], {"a": {"b": None}}]
    saved = tuple(LogEntry(1, command) for command in commands)
    persistence = SQLitePersistence(path)
    persistence.save(1, None, 1, saved)
    persistence.close()
    loaded = reopened_state(path).entries
    assert loaded == saved
    assert [type(entry.command) for entry in loaded] == [type(command) for command in commands]
    assert all(type(entry.term) is int for entry in loaded)


def test_the_rules_still_hold_after_reopening(path):
    persistence = SQLitePersistence(path)
    persistence.save(5, "b", 1, entries(1, 5))
    persistence.close()

    reopened = SQLitePersistence(path)
    with pytest.raises(ValueError):
        reopened.save(4, None)
    with pytest.raises(ValueError):
        reopened.save(5, "c")
    with pytest.raises(ValueError):
        reopened.save(5, "b", 4, (LogEntry(5, "gap"),))
    reopened.save(5, "b", 3, (LogEntry(5, "next"),))
    assert reopened.load() == SavedState(5, "b", entries(1, 5) + (LogEntry(5, "next"),))
    reopened.close()


def test_it_can_be_reopened_many_times(path):
    for round_number in range(1, 6):
        persistence = SQLitePersistence(path)
        assert persistence.load().current_term == round_number - 1
        assert len(persistence.load().entries) == round_number - 1
        persistence.save(round_number, None, round_number, (LogEntry(round_number, round_number),))
        persistence.close()
    assert reopened_state(path).entries == tuple(LogEntry(number, number) for number in range(1, 6))


def test_a_closed_persistence_can_no_longer_be_used(path):
    persistence = SQLitePersistence(path)
    persistence.save(1, "a")
    assert persistence.close() is None
    with pytest.raises(sqlite3.ProgrammingError):
        persistence.load()
    with pytest.raises(sqlite3.ProgrammingError):
        persistence.save(2, "b")
    assert reopened_state(path) == SavedState(1, "a", ())


def test_a_save_is_visible_to_another_connection_without_closing(path):
    writer = SQLitePersistence(path)
    writer.save(2, "a", 1, entries(1, 2))
    assert reopened_state(path) == SavedState(2, "a", entries(1, 2))
    writer.save(3, None, 2, ())
    assert reopened_state(path) == SavedState(3, None, entries(1))
    writer.close()


def test_a_save_that_fails_halfway_changes_nothing(path):
    persistence = SQLitePersistence(path)
    persistence.save(2, "a", 1, entries(1, 1, 2))
    unsaveable = (LogEntry(3, "fine"), LogEntry(3, {"value": {1, 2, 3}}))
    with pytest.raises((TypeError, ValueError)):
        persistence.save(3, "b", 2, unsaveable)
    assert persistence.load() == SavedState(2, "a", entries(1, 1, 2))
    assert reopened_state(path) == SavedState(2, "a", entries(1, 1, 2))
    persistence.save(3, "b", 4, (LogEntry(3, "fine"),))
    persistence.close()
    assert reopened_state(path) == SavedState(3, "b", entries(1, 1, 2) + (LogEntry(3, "fine"),))


def test_a_refused_save_leaves_the_file_unchanged(path):
    persistence = SQLitePersistence(path)
    persistence.save(2, "a", 1, entries(1, 1))
    for refused in [(1, "a"), (2, "b"), (2, "a", 5, (LogEntry(2, "gap"),)), (3, None, None, (LogEntry(3, "x"),))]:
        with pytest.raises(ValueError):
            persistence.save(*refused)
    persistence.close()
    assert reopened_state(path) == SavedState(2, "a", entries(1, 1))


def test_files_in_different_places_are_independent(tmp_path):
    first, second = SQLitePersistence(tmp_path / "a.db"), SQLitePersistence(tmp_path / "b.db")
    first.save(4, "a", 1, entries(1, 4))
    assert second.load() == SavedState(0, None, ())
    first.close()
    second.close()
    assert reopened_state(tmp_path / "b.db") == SavedState(0, None, ())


def test_it_does_not_disturb_a_store_kept_in_the_same_folder(tmp_path):
    from graft.store.sqlite import SQLiteStore

    store = SQLiteStore(tmp_path / "store.db")
    persistence = SQLitePersistence(tmp_path / "raft.db")
    store.apply(1, {"op": "set", "key": "x", "value": "1"})
    persistence.save(1, "a", 1, entries(1))
    store.close()
    persistence.close()
    assert reopened_state(tmp_path / "raft.db") == SavedState(1, "a", entries(1))
    reopened_store = SQLiteStore(tmp_path / "store.db")
    assert reopened_store.snapshot() == {"x": "1"}
    reopened_store.close()


def test_what_was_saved_survives_a_process_that_dies_without_closing(path):
    result = subprocess.run([sys.executable, "-c", SAVE_THEN_DIE, str(path)], cwd=REPO, timeout=30)
    assert result.returncode == 1
    expected = (LogEntry(1, {"op": "set", "key": "x", "value": 1}), LogEntry(4, "replaced"))
    assert reopened_state(path) == SavedState(4, "c", expected)


def kill_while_saving(path, seconds):
    writer = subprocess.Popen(
        [sys.executable, "-c", SAVE_FOREVER, str(path)], cwd=REPO, stdout=subprocess.PIPE, text=True
    )
    assert writer.stdout.readline().strip() == "saving", "the writer did not start"
    time.sleep(seconds)
    writer.kill()
    writer.wait()


def test_a_process_killed_while_saving_never_leaves_half_a_save(tmp_path):
    for attempt in range(4):
        path = tmp_path / f"crash{attempt}.db"
        for round_number in range(4):
            kill_while_saving(path, 0.05 + 0.03 * round_number)
            state = reopened_state(path)
            term = state.current_term
            assert term > 0, "the writer saved nothing before it was killed"
            assert state.voted_for == f"node{term}", f"term {term} was saved with the vote {state.voted_for}"
            assert state.entries == tuple(LogEntry(term, term) for _ in range(20)), (
                f"term {term} was saved with entries of terms {sorted({entry.term for entry in state.entries})}"
            )


def test_create_makes_a_new_file_holding_the_empty_state(path):
    persistence = SQLitePersistence.create(path)
    assert isinstance(persistence, SQLitePersistence)
    assert path.exists()
    assert persistence.load() == SavedState(0, None, ())
    persistence.save(1, "a", 1, entries(1))
    persistence.close()
    assert reopened_state(path) == SavedState(1, "a", entries(1))


def test_create_takes_the_path_as_text(tmp_path):
    SQLitePersistence.create(str(tmp_path / "text.db")).close()
    assert (tmp_path / "text.db").exists()


def test_create_refuses_a_file_that_already_exists_and_leaves_it_alone(path):
    first = SQLitePersistence.create(path)
    first.save(4, "b", 1, entries(1, 4))
    first.close()
    with pytest.raises(FileExistsError):
        SQLitePersistence.create(path)
    assert reopened_state(path) == SavedState(4, "b", entries(1, 4))


def test_create_refuses_even_an_empty_file(path):
    path.write_bytes(b"")
    with pytest.raises(FileExistsError):
        SQLitePersistence.create(path)
    assert path.read_bytes() == b""


def test_open_gives_back_what_was_saved(path):
    first = SQLitePersistence.create(path)
    first.save(3, "c", 1, entries(1, 3))
    first.close()
    opened = SQLitePersistence.open(path)
    assert isinstance(opened, SQLitePersistence)
    assert opened.load() == SavedState(3, "c", entries(1, 3))
    opened.save(3, "c", 3, entries(3, start=3))
    opened.close()
    assert len(reopened_state(path).entries) == 3


def test_open_takes_the_path_as_text(path):
    SQLitePersistence.create(path).close()
    opened = SQLitePersistence.open(str(path))
    assert opened.load() == SavedState(0, None, ())
    opened.close()


def test_open_refuses_a_missing_file_and_does_not_create_it(path):
    with pytest.raises(FileNotFoundError):
        SQLitePersistence.open(path)
    assert not path.exists()
    assert list(path.parent.iterdir()) == []


def test_open_refuses_a_file_in_a_missing_folder_and_creates_nothing(tmp_path):
    with pytest.raises(FileNotFoundError):
        SQLitePersistence.open(tmp_path / "gone" / "raft.db")
    assert list(tmp_path.iterdir()) == []


def test_a_file_can_be_created_once_and_opened_many_times(path):
    SQLitePersistence.create(path).close()
    for round_number in range(1, 5):
        opened = SQLitePersistence.open(path)
        assert opened.load().current_term == round_number - 1
        opened.save(round_number, None)
        opened.close()
    with pytest.raises(FileExistsError):
        SQLitePersistence.create(path)


def test_a_snapshot_and_the_entries_after_it_survive_closing_and_reopening(path):
    persistence = SQLitePersistence(path)
    persistence.save(2, "b", 1, entries(1, 1, 2, 2, 2))
    persistence.save_snapshot(3, 2, SNAPSHOT)
    persistence.save(3, None, 6, entries(3, start=6))
    persistence.close()
    assert reopened_state(path) == SavedState(
        3, None, entries(1, 1, 2, 2, 2)[3:] + entries(3, start=6), 3, 2, SNAPSHOT
    )


def test_the_rules_about_snapshots_still_hold_after_reopening(path):
    persistence = SQLitePersistence(path)
    persistence.save(2, None, 1, entries(1, 1, 2, 2))
    persistence.save_snapshot(3, 2, SNAPSHOT)
    persistence.close()

    reopened = SQLitePersistence(path)
    with pytest.raises(ValueError):
        reopened.save_snapshot(2, 1, {"older": True})
    with pytest.raises(ValueError):
        reopened.save(2, None, 3, (LogEntry(2, "x"),))
    reopened.save(2, None, 5, (LogEntry(2, "next"),))
    assert reopened.load().entries == entries(1, 1, 2, 2)[3:] + (LogEntry(2, "next"),)
    reopened.close()


def test_a_snapshot_that_cannot_be_stored_changes_nothing(path):
    persistence = SQLitePersistence(path)
    persistence.save(2, "a", 1, entries(1, 1, 2))
    with pytest.raises((TypeError, ValueError)):
        persistence.save_snapshot(2, 1, {"not json": {1, 2, 3}})
    assert persistence.load() == SavedState(2, "a", entries(1, 1, 2))
    persistence.close()
    assert reopened_state(path) == SavedState(2, "a", entries(1, 1, 2))


def test_a_snapshot_saved_by_a_process_that_dies_without_closing_is_there(path):
    script = """
import os
import sys
from graft.raft.log import LogEntry
from graft.raft.persistence.sqlite import SQLitePersistence

persistence = SQLitePersistence(sys.argv[1])
persistence.save(3, "b", 1, tuple(LogEntry(1, number) for number in range(1, 6)))
persistence.save_snapshot(4, 1, {"upto": 4})
os._exit(1)
"""
    result = subprocess.run([sys.executable, "-c", script, str(path)], cwd=REPO, timeout=30)
    assert result.returncode == 1
    assert reopened_state(path) == SavedState(3, "b", (LogEntry(1, 5),), 4, 1, {"upto": 4})


def test_open_refuses_an_empty_file_and_leaves_it_empty(path):
    path.write_bytes(b"")
    with pytest.raises(ValueError):
        SQLitePersistence.open(path)
    assert path.read_bytes() == b""


def test_open_refuses_a_database_that_holds_no_saved_state_and_adds_nothing_to_it(path):
    other = sqlite3.connect(str(path))
    with other:
        other.execute("create table notes (text text)")
    other.close()
    with pytest.raises(ValueError):
        SQLitePersistence.open(path)
    check = sqlite3.connect(str(path))
    assert [name for (name,) in check.execute("select name from sqlite_master where type = 'table'")] == ["notes"]
    check.close()


@pytest.mark.parametrize("missing", ["state", "entries", "snapshot"])
def test_open_refuses_a_database_that_lost_one_of_its_tables(path, missing):
    SQLitePersistence.create(path).close()
    damaged = sqlite3.connect(str(path))
    with damaged:
        damaged.execute(f"drop table {missing}")
    damaged.close()
    with pytest.raises(ValueError):
        SQLitePersistence.open(path)
    check = sqlite3.connect(str(path))
    assert missing not in [name for (name,) in check.execute("select name from sqlite_master where type = 'table'")]
    check.close()


def test_a_transaction_reaches_the_file_only_when_it_ends(path):
    persistence = SQLitePersistence(path)
    persistence.save(1, "a", 1, entries(1))
    with persistence.transaction():
        persistence.save_snapshot(10, 5, SNAPSHOT)
        persistence.save(5, None)
        other = sqlite3.connect(str(path))
        assert other.execute("select current_term from state").fetchone() == (1,)
        assert other.execute("select snapshot_index from snapshot").fetchone() == (0,)
        other.close()
    assert reopened_state(path) == SavedState(5, None, (), 10, 5, SNAPSHOT)
    persistence.close()


def test_a_save_outside_a_transaction_reaches_the_file_at_once(path):
    persistence = SQLitePersistence(path)
    persistence.save(1, "a", 1, entries(1))
    assert reopened_state(path) == SavedState(1, "a", entries(1))
    persistence.save_snapshot(1, 1, SNAPSHOT)
    assert reopened_state(path) == SavedState(1, "a", (), 1, 1, SNAPSHOT)
    persistence.close()


def test_a_node_killed_while_it_saves_a_received_snapshot_comes_back_as_it_was_before(path):
    script = """
import json
import os
import random
import sys
from types import SimpleNamespace
from graft.raft.log import LogEntry
from graft.raft.messages import InstallSnapshot
from graft.raft.node import RaftNode, Settings
from graft.raft.persistence.sqlite import SQLitePersistence
from graft.raft.server import RaftServer
from graft.store.in_memory import MemoryStore

persistence = SQLitePersistence(sys.argv[1])
persistence.save(1, "b", 1, (LogEntry(1, None),))
node = RaftNode(Settings(node_id="a", peers=["b", "c"], election_timeout=10, heartbeat_interval=3), random.Random(1))
node.restore(persistence.load())
server = RaftServer(node, SimpleNamespace(), MemoryStore(), persistence)
state = {"last_applied": 10, "data": {"x": 1}, "requests": {}}
node.handle(InstallSnapshot(sender="b", receiver="a", term=5, snapshot_index=10, snapshot_term=5, offset=0, data=json.dumps(state), done=True))
persistence.save = lambda *arguments: os._exit(7)
server.save()
"""
    result = subprocess.run([sys.executable, "-c", script, str(path)], cwd=REPO, timeout=30)
    assert result.returncode == 7
    assert reopened_state(path) == SavedState(1, "b", (LogEntry(1, None),))


def test_every_save_is_appended_to_a_log_and_reaches_the_disk_before_it_counts(path):
    for start in (SQLitePersistence.create, SQLitePersistence.open):
        persistence = start(path)
        assert persistence.conn.execute("pragma journal_mode").fetchone() == ("wal",)
        assert persistence.conn.execute("pragma synchronous").fetchone() == (2,)
        persistence.close()
