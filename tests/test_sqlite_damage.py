"""Opening a saved Raft state refuses a file that lost its term, its snapshot record or part of its log, and changes nothing in it."""

import sqlite3

import pytest

from graft.raft.log import LogEntry
from graft.raft.persistence.base import SavedState
from graft.raft.persistence.sqlite import SQLitePersistence


@pytest.fixture
def path(tmp_path):
    return tmp_path / "raft.db"


def entries(*terms):
    return tuple(LogEntry(term, f"command{number}") for number, term in enumerate(terms, start=1))


def saved(path, terms=(1, 1, 2, 2, 3), snapshot_index=0):
    persistence = SQLitePersistence.create(path)
    persistence.save(3, "b", 1, entries(*terms))
    if snapshot_index:
        persistence.save_snapshot(snapshot_index, terms[snapshot_index - 1], {"data": {}})
    persistence.close()
    return path


def damage(path, statement):
    conn = sqlite3.connect(str(path))
    with conn:
        conn.execute(statement)
    conn.close()


def rows(path):
    conn = sqlite3.connect(str(path))
    found = {table: conn.execute(f"select * from {table} order by 1").fetchall() for table in ("state", "snapshot", "entries")}
    conn.close()
    return found


def assert_refused_and_untouched(path):
    before = rows(path)
    with pytest.raises(ValueError):
        SQLitePersistence.open(path)
    assert rows(path) == before


def test_a_saved_state_opens_with_everything_it_held(path):
    opened = SQLitePersistence.open(saved(path))
    assert opened.load() == SavedState(3, "b", entries(1, 1, 2, 2, 3))
    opened.close()


def test_a_state_that_never_saved_an_entry_opens(path):
    SQLitePersistence.create(path).close()
    opened = SQLitePersistence.open(path)
    assert opened.load() == SavedState(0, None, ())
    opened.close()


@pytest.mark.parametrize("snapshot_index", [1, 3, 5])
def test_a_state_with_a_snapshot_opens_with_the_entries_after_it(path, snapshot_index):
    opened = SQLitePersistence.open(saved(path, snapshot_index=snapshot_index))
    state = opened.load()
    assert state.snapshot_index == snapshot_index
    assert state.entries == entries(1, 1, 2, 2, 3)[snapshot_index:]
    opened.close()


def test_a_file_that_lost_its_term_and_vote_is_refused(path):
    damage(saved(path), "delete from state")
    assert_refused_and_untouched(path)
    assert rows(path)["state"] == []


def test_a_file_that_lost_its_snapshot_record_is_refused(path):
    damage(saved(path), "delete from snapshot")
    assert_refused_and_untouched(path)
    assert rows(path)["snapshot"] == []


def test_a_file_that_lost_both_records_and_all_entries_is_refused(path):
    saved(path)
    for table in ("state", "snapshot", "entries"):
        damage(path, f"delete from {table}")
    assert_refused_and_untouched(path)


@pytest.mark.parametrize("lost", [2, 3, 4])
def test_a_file_that_lost_an_entry_in_the_middle_of_its_log_is_refused(path, lost):
    damage(saved(path), f"delete from entries where idx = {lost}")
    assert_refused_and_untouched(path)


def test_a_file_that_lost_the_first_entry_of_its_log_is_refused(path):
    damage(saved(path), "delete from entries where idx = 1")
    assert_refused_and_untouched(path)


def test_a_file_that_lost_the_first_entry_after_its_snapshot_is_refused(path):
    damage(saved(path, snapshot_index=2), "delete from entries where idx = 3")
    assert_refused_and_untouched(path)


def test_a_file_that_lost_several_entries_is_refused(path):
    damage(saved(path), "delete from entries where idx in (2, 4)")
    assert_refused_and_untouched(path)


def test_a_file_whose_snapshot_record_points_before_its_log_is_refused(path):
    damage(saved(path, snapshot_index=3), "update snapshot set snapshot_index = 1")
    assert_refused_and_untouched(path)


def test_a_file_that_still_holds_entries_its_snapshot_covers_is_refused(path):
    damage(saved(path), "update snapshot set snapshot_index = 2, snapshot_term = 1")
    assert_refused_and_untouched(path)


def test_losing_the_last_entries_cannot_be_seen_and_the_file_opens(path):
    damage(saved(path), "delete from entries where idx >= 4")
    opened = SQLitePersistence.open(path)
    assert opened.load().entries == entries(1, 1, 2)
    opened.close()


def test_a_refused_file_is_not_locked_afterwards(path):
    damage(saved(path), "delete from state")
    with pytest.raises(ValueError):
        SQLitePersistence.open(path)
    damage(path, "insert into state values (1, 3, 'b')")
    opened = SQLitePersistence.open(path)
    assert opened.load().current_term == 3
    opened.close()
