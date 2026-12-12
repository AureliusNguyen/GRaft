"""The SQLite store does everything a store must do and keeps its data and applied index across restarts and crashes."""

import itertools
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from graft.store.sqlite import SQLiteStore
from tests.store_contract import *

REPO = Path(__file__).parent.parent

WRITE_FOREVER = """
import sys
from graft.store.sqlite import SQLiteStore

store = SQLiteStore(sys.argv[1])
index = store.last_applied
while True:
    index += 1
    store.apply(index, {"op": "set", "key": "counter", "value": index})
    store.apply(index + 1, {"op": "set", "key": "second", "value": index + 1})
    index += 1
    print("writing", flush=True)
"""


@pytest.fixture
def new_store(tmp_path):
    numbers = itertools.count()
    opened = []

    def make(**options):
        store = SQLiteStore(tmp_path / f"store{next(numbers)}.db", **options)
        opened.append(store)
        return store

    yield make
    for store in opened:
        store.close()


@pytest.fixture
def random_runs():
    return 6


@pytest.fixture
def path(tmp_path):
    return tmp_path / "node.db"


def test_the_store_creates_a_real_sqlite_file(path):
    store = SQLiteStore(path)
    store.apply(1, set_command("x", "1"))
    store.close()
    assert path.exists()
    connection = sqlite3.connect(path)
    tables = connection.execute("select count(*) from sqlite_master where type = 'table'").fetchone()[0]
    connection.close()
    assert tables >= 1


def test_the_path_can_be_given_as_text(tmp_path):
    store = SQLiteStore(str(tmp_path / "text.db"))
    store.apply(1, set_command("x", "1"))
    store.close()
    assert (tmp_path / "text.db").exists()


def test_data_survives_closing_and_reopening(path):
    store = SQLiteStore(path)
    store.apply(1, set_command("x", "1"))
    store.apply(2, set_command("y", {"nested": [1, 2]}))
    store.apply(3, delete_command("x"))
    store.close()

    reopened = SQLiteStore(path)
    assert reopened.snapshot() == {"y": {"nested": [1, 2]}}
    reopened.close()


def test_the_applied_index_survives_closing_and_reopening(path):
    store = SQLiteStore(path)
    for index in range(1, 6):
        store.apply(index, set_command("x", index))
    store.close()

    reopened = SQLiteStore(path)
    assert reopened.last_applied == 5
    reopened.close()


def test_commands_replayed_after_a_restart_are_not_applied_again(path):
    store = SQLiteStore(path)
    store.apply(1, set_command("x", "first"))
    store.apply(2, set_command("x", "second"))
    store.close()

    reopened = SQLiteStore(path)
    assert reopened.apply(1, set_command("x", "replayed")) is None
    assert reopened.apply(2, delete_command("x")) is None
    assert reopened.snapshot() == {"x": "second"}
    assert reopened.last_applied == 2
    reopened.close()


def test_applying_continues_where_it_stopped_after_a_restart(path):
    store = SQLiteStore(path)
    store.apply(1, set_command("x", "1"))
    store.close()

    reopened = SQLiteStore(path)
    assert reopened.apply(2, set_command("y", "2")) == {"ok": True, "value": "2"}
    with pytest.raises(ValueError):
        reopened.apply(4, set_command("z", "4"))
    assert reopened.snapshot() == {"x": "1", "y": "2"}
    assert reopened.last_applied == 2
    reopened.close()


def test_errors_and_empty_commands_also_survive_a_restart(path):
    store = SQLiteStore(path)
    store.apply(1, {"op": "explode"})
    store.apply(2, None)
    store.close()

    reopened = SQLiteStore(path)
    assert reopened.last_applied == 2
    assert reopened.snapshot() == {}
    reopened.close()


def test_a_store_can_be_reopened_many_times(path):
    for round_number in range(1, 6):
        store = SQLiteStore(path)
        assert store.last_applied == round_number - 1
        store.apply(round_number, set_command(f"key{round_number}", round_number))
        store.close()
    final = SQLiteStore(path)
    assert final.snapshot() == {f"key{number}": number for number in range(1, 6)}
    final.close()


def test_value_types_are_kept_across_a_restart(path):
    values = ["text", "", 7, 0, 2.5, True, False, None, [1, "two"], {"a": {"b": None}}]
    store = SQLiteStore(path)
    for index, value in enumerate(values, start=1):
        store.apply(index, set_command(f"key{index}", value))
    store.close()

    reopened = SQLiteStore(path)
    assert reopened.snapshot() == {f"key{index}": value for index, value in enumerate(values, start=1)}
    assert reopened.snapshot()["key6"] is True
    assert reopened.snapshot()["key3"] == 7 and type(reopened.snapshot()["key3"]) is int
    reopened.close()


def test_stores_on_different_files_are_independent(tmp_path):
    first, second = SQLiteStore(tmp_path / "a.db"), SQLiteStore(tmp_path / "b.db")
    first.apply(1, set_command("x", "1"))
    assert second.snapshot() == {}
    assert second.last_applied == 0
    first.close()
    second.close()


def kill_while_writing(path, seconds):
    writer = subprocess.Popen(
        [sys.executable, "-c", WRITE_FOREVER, str(path)], cwd=REPO, stdout=subprocess.PIPE, text=True
    )
    assert writer.stdout.readline().strip() == "writing", "the writer did not start"
    time.sleep(seconds)
    writer.kill()
    writer.wait()


def test_a_process_killed_while_writing_leaves_data_and_applied_index_in_step(tmp_path):
    for attempt in range(5):
        path = tmp_path / f"crash{attempt}.db"
        for round_number in range(4):
            kill_while_writing(path, 0.05 + 0.03 * round_number)
            store = SQLiteStore(path)
            applied, data = store.last_applied, store.snapshot()
            store.close()
            assert applied > 0, "the writer applied nothing before it was killed"
            newest = max(data.get("counter", 0), data.get("second", 0))
            assert newest == applied, f"data reached index {newest} but the applied index says {applied}"


def test_remembered_requests_survive_closing_and_reopening(path):
    store = SQLiteStore(path)
    store.apply(1, {"op": "set", "key": "x", "value": [1, {"a": None}], "request_id": "first"})
    store.apply(2, {"op": "delete", "key": "x", "request_id": "second"})
    store.close()

    reopened = SQLiteStore(path)
    assert reopened.apply(3, {"op": "set", "key": "x", "value": "again", "request_id": "first"}) == {
        "ok": True,
        "value": [1, {"a": None}],
    }
    assert reopened.apply(4, {"op": "delete", "key": "x", "request_id": "second"}) == {
        "ok": True,
        "value": [1, {"a": None}],
    }
    assert reopened.snapshot() == {}
    assert reopened.last_applied == 4
    reopened.close()


def test_forgetting_old_requests_continues_correctly_after_reopening(path):
    store = SQLiteStore(path, dedup_window=3)
    store.apply(1, {"op": "set", "key": "x", "value": "first", "request_id": "r"})
    store.apply(2, {"op": "set", "key": "x", "value": "other"})
    store.close()

    reopened = SQLiteStore(path, dedup_window=3)
    reopened.apply(3, None)
    assert reopened.apply(4, {"op": "set", "key": "x", "value": "first", "request_id": "r"}) == {
        "ok": True,
        "value": "first",
    }
    assert reopened.snapshot() == {"x": "other"}
    reopened.apply(5, {"op": "set", "key": "x", "value": "first", "request_id": "r"})
    assert reopened.snapshot() == {"x": "first"}
    reopened.close()


def test_the_data_and_the_memory_of_requests_stay_in_step_when_a_writer_is_killed(tmp_path):
    script = """
import sys
from graft.store.sqlite import SQLiteStore

store = SQLiteStore(sys.argv[1])
index = store.last_applied
while True:
    index += 1
    store.apply(index, {"op": "set", "key": "counter", "value": index, "request_id": f"request-{index}"})
    print("writing", flush=True)
"""
    for attempt in range(4):
        path = tmp_path / f"requests{attempt}.db"
        writer = subprocess.Popen(
            [sys.executable, "-c", script, str(path)], cwd=REPO, stdout=subprocess.PIPE, text=True
        )
        assert writer.stdout.readline().strip() == "writing", "the writer did not start"
        time.sleep(0.05 + 0.03 * attempt)
        writer.kill()
        writer.wait()

        store = SQLiteStore(path)
        applied = store.last_applied
        assert applied > 0 and store.snapshot() == {"counter": applied}
        repeat = {"op": "set", "key": "counter", "value": "repeated", "request_id": f"request-{applied}"}
        assert store.apply(applied + 1, repeat) == {"ok": True, "value": applied}
        assert store.snapshot() == {"counter": applied}
        store.close()


def test_an_installed_snapshot_survives_closing_and_reopening(tmp_path, path):
    source = SQLiteStore(tmp_path / "source.db")
    source.apply(1, with_id(set_command("x", [1, 2]), "r1"))
    source.apply(2, set_command("y", "kept"))
    snapshot = source.take_snapshot()
    source.close()

    target = SQLiteStore(path)
    target.apply(1, set_command("old", "gone"))
    target.install_snapshot(snapshot)
    target.close()

    reopened = SQLiteStore(path)
    assert reopened.snapshot() == {"x": [1, 2], "y": "kept"}
    assert reopened.last_applied == 2
    assert reopened.apply(3, with_id(set_command("x", "again"), "r1")) == {"ok": True, "value": [1, 2]}
    reopened.close()


def test_a_snapshot_that_cannot_be_installed_leaves_the_store_as_it_was(path):
    store = SQLiteStore(path)
    store.apply(1, with_id(set_command("x", "kept"), "r1"))
    good = store.take_snapshot()
    for broken in ({}, {"nonsense": True}, None, "text", []):
        with pytest.raises(Exception):
            store.install_snapshot(broken)
        assert store.snapshot() == {"x": "kept"}
        assert store.last_applied == 1
    store.install_snapshot(good)
    assert store.apply(2, with_id(set_command("x", "again"), "r1")) == {"ok": True, "value": "kept"}
    store.close()
