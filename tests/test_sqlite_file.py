"""Creating, opening, refusing and closing a saved state works the same for Raft and PBFT and is written once."""

import sqlite3

import pytest

from graft.pbft.persistence.sqlite import SQLitePbftPersistence
from graft.raft.log import LogEntry
from graft.raft.persistence.sqlite import SQLitePersistence
from graft.sqlite_file import SQLiteFile

both = pytest.mark.parametrize("persistence_class", [SQLitePersistence, SQLitePbftPersistence])


@pytest.fixture
def path(tmp_path):
    return tmp_path / "saved.db"


@both
def test_the_shared_steps_are_written_once(persistence_class):
    assert issubclass(persistence_class, SQLiteFile)
    assert {"create", "open", "close"} & set(vars(persistence_class)) == set()


@both
def test_a_created_file_can_be_opened_again(path, persistence_class):
    created = persistence_class.create(path)
    assert isinstance(created, persistence_class)
    before = created.load()
    created.close()
    opened = persistence_class.open(str(path))
    assert isinstance(opened, persistence_class)
    assert opened.load() == before
    opened.close()


@both
def test_a_closed_file_can_no_longer_be_used(path, persistence_class):
    persistence = persistence_class.create(path)
    persistence.close()
    with pytest.raises(sqlite3.ProgrammingError):
        persistence.load()


@both
def test_create_refuses_a_file_that_exists_and_leaves_it_alone(path, persistence_class):
    path.write_bytes(b"something else")
    with pytest.raises(FileExistsError):
        persistence_class.create(path)
    assert path.read_bytes() == b"something else"


@both
def test_open_refuses_a_missing_file_and_creates_nothing(path, persistence_class):
    with pytest.raises(FileNotFoundError):
        persistence_class.open(path)
    assert not path.exists()


@both
@pytest.mark.parametrize("content", [b"", b"not a database" * 100])
def test_open_says_which_file_is_damaged_and_leaves_it_alone(path, persistence_class, content):
    path.write_bytes(content)
    with pytest.raises(ValueError, match="damaged") as refusal:
        persistence_class.open(path)
    assert str(path) in str(refusal.value)
    assert path.read_bytes() == content


@pytest.mark.parametrize("persistence_class, other_class", [(SQLitePersistence, SQLitePbftPersistence), (SQLitePbftPersistence, SQLitePersistence)])
def test_the_saved_state_of_the_other_protocol_is_refused(path, persistence_class, other_class):
    other_class.create(path).close()
    before = path.read_bytes()
    with pytest.raises(ValueError):
        persistence_class.open(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("damage", [
    "delete from state",
    "delete from snapshot",
    "delete from entries where idx = 6",
    "delete from entries where idx = 5",
    "update snapshot set snapshot_index = 3",
])
def test_a_raft_state_that_lost_a_part_is_refused_and_not_repaired(path, damage):
    persistence = SQLitePersistence.create(path)
    persistence.save(2, "b", 1, tuple(LogEntry(1, None) for _ in range(7)))
    persistence.save_snapshot(4, 1, {"last_applied": 4, "data": {}, "requests": {}})
    persistence.close()
    SQLitePersistence.open(path).close()
    with sqlite3.connect(path) as conn:
        conn.execute(damage)
    conn.close()
    before = path.read_bytes()
    with pytest.raises(ValueError, match="damaged"):
        SQLitePersistence.open(path)
    assert path.read_bytes() == before
