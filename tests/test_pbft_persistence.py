"""What a PBFT replica saved comes back unchanged, all of one save or nothing, and a file that lost something is refused."""

import dataclasses
import sqlite3

import pytest

from graft.pbft.persistence.base import PbftPersistence, SavedReplica
from graft.pbft.persistence.sqlite import SQLitePbftPersistence
from tests.pbft_samples import NEW_VIEW, NOTHING, OTHER, PROOF, REQUEST, STATE, certificate, commit, pre_prepare, prepare

FULL = SavedReplica(
    view=3,
    in_view_change=True,
    stable_checkpoint=PROOF,
    sent_new_view=NEW_VIEW,
    pre_prepares={5: pre_prepare(REQUEST, 5), 6: pre_prepare(NOTHING, 6)},
    prepares={5: prepare("b", REQUEST, 5)},
    commits={5: commit("b", REQUEST, 5)},
    prepared_certificates={5: certificate(REQUEST, 5)},
    committed={5: (REQUEST,), 6: NOTHING, 7: (OTHER, REQUEST)},
    checkpoint_state=STATE,
)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "pbft.db"


def reopened(path):
    persistence = SQLitePbftPersistence.open(path)
    try:
        return persistence.load()
    finally:
        persistence.close()


def test_a_new_file_holds_a_replica_that_did_nothing_yet(path):
    persistence = SQLitePbftPersistence.create(path)
    assert isinstance(persistence, PbftPersistence)
    assert persistence.load() == SavedReplica()


def test_everything_saved_comes_back_after_reopening(path):
    SQLitePbftPersistence.create(path).save(FULL)
    assert reopened(path) == FULL


def test_a_later_save_replaces_the_earlier_one(path):
    persistence = SQLitePbftPersistence.create(path)
    persistence.save(FULL)
    later = SavedReplica(view=4, pre_prepares={6: pre_prepare(REQUEST, 6, view=4)}, committed={7: (OTHER,)})
    persistence.save(later)
    assert persistence.load() == reopened(path) == later


@pytest.mark.parametrize("name", [field.name for field in dataclasses.fields(SavedReplica) if field.name != "view"])
def test_a_change_of_one_part_is_saved(path, name):
    persistence = SQLitePbftPersistence.create(path)
    empty = dataclasses.replace(FULL, **{name: getattr(SavedReplica(), name)})
    for saved in (empty, FULL, empty):
        persistence.save(saved)
        assert persistence.load() == saved


def test_another_message_at_the_same_number_replaces_the_first(path):
    persistence = SQLitePbftPersistence.create(path)
    persistence.save(SavedReplica(pre_prepares={5: pre_prepare(REQUEST, 5)}))
    replaced = SavedReplica(view=1, pre_prepares={5: pre_prepare(OTHER, 5, view=1)})
    persistence.save(replaced)
    assert reopened(path) == replaced


def test_a_reopened_file_goes_on_from_what_it_holds(path):
    first = SQLitePbftPersistence.create(path)
    first.save(FULL)
    first.close()
    second = SQLitePbftPersistence.open(path)
    later = SavedReplica(view=3, committed={8: (REQUEST,)})
    second.save(later)
    second.close()
    assert reopened(path) == later


def test_a_save_that_changes_nothing_writes_nothing(path):
    persistence = SQLitePbftPersistence.create(path)
    persistence.save(FULL)
    before = persistence.conn.total_changes
    persistence.save(dataclasses.replace(FULL, committed=dict(FULL.committed)))
    assert persistence.conn.total_changes == before


def test_a_save_writes_only_the_messages_that_are_new(path):
    persistence = SQLitePbftPersistence.create(path)
    persistence.save(FULL)
    before = persistence.conn.total_changes
    persistence.save(dataclasses.replace(FULL, committed={**FULL.committed, 8: (REQUEST,)}))
    assert persistence.conn.total_changes == before + 1


def test_a_save_that_fails_in_the_middle_leaves_the_earlier_one_and_can_be_repeated(path):
    persistence = SQLitePbftPersistence.create(path)
    persistence.save(FULL)
    unsaveable = SavedReplica(view=5, pre_prepares={9: pre_prepare(REQUEST, 9)}, committed={9: object()})
    with pytest.raises(TypeError):
        persistence.save(unsaveable)
    assert reopened(path) == FULL
    good = dataclasses.replace(unsaveable, committed={9: (REQUEST,)})
    persistence.save(good)
    assert reopened(path) == good


def test_the_view_never_goes_back(path):
    persistence = SQLitePbftPersistence.create(path)
    persistence.save(FULL)
    with pytest.raises(ValueError):
        persistence.save(dataclasses.replace(FULL, view=2))
    assert reopened(path) == FULL


def test_create_refuses_a_file_that_exists_and_open_one_that_does_not(path):
    with pytest.raises(FileNotFoundError):
        SQLitePbftPersistence.open(path)
    assert not path.exists()
    SQLitePbftPersistence.create(path).save(FULL)
    with pytest.raises(FileExistsError):
        SQLitePbftPersistence.create(path)
    assert reopened(path) == FULL


@pytest.mark.parametrize("damage", [
    "delete from replica",
    "delete from checkpoint_state",
    "drop table replica",
    "drop table messages",
    "drop table checkpoint_state",
    "update messages set message = '{'",
    "update messages set message = '{}'",
    "update messages set kind = 'gossip' where kind = 'commits'",
    "update replica set stable_checkpoint = '[{}]'",
    "update replica set sent_new_view = 'null'",
])
def test_a_damaged_file_is_refused_and_not_repaired(path, damage):
    SQLitePbftPersistence.create(path).save(FULL)
    with sqlite3.connect(path) as conn:
        conn.execute(damage)
    conn.close()
    before = path.read_bytes()
    for _ in range(2):
        with pytest.raises(ValueError):
            SQLitePbftPersistence.open(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("content", [b"", b"not a database" * 100])
def test_a_file_that_is_not_a_saved_state_is_refused(path, content):
    path.write_bytes(content)
    with pytest.raises(ValueError):
        SQLitePbftPersistence.open(path)
    assert path.read_bytes() == content


def test_a_persistence_missing_a_required_part_cannot_be_created():
    class NoSave(PbftPersistence):
        def load(self):
            return SavedReplica()

    class NoLoad(PbftPersistence):
        def save(self, saved):
            pass

    for incomplete in (PbftPersistence, NoSave, NoLoad):
        with pytest.raises(TypeError):
            incomplete()


def test_every_save_is_appended_and_reaches_the_disk(tmp_path):
    persistence = SQLitePbftPersistence.create(tmp_path / "pbft.db")
    assert persistence.conn.execute("pragma journal_mode").fetchone() == ("wal",)
    assert persistence.conn.execute("pragma synchronous").fetchone() == (2,)
    persistence.close()
