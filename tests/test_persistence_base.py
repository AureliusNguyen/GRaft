"""Persistence is the interface that everything keeping a node's term, vote and log must implement."""

from contextlib import nullcontext

import pytest

from graft.raft.persistence.base import Persistence, SavedState


class OnlyLoads(Persistence):
    def load(self):
        return SavedState(0, None, ())


class OnlySaves(Persistence):
    def save(self, current_term, voted_for, unsaved_from=None, entries=()):
        return None


class NoSnapshots(Persistence):
    def transaction(self):
        return nullcontext()

    def load(self):
        return SavedState(0, None, ())

    def save(self, current_term, voted_for, unsaved_from=None, entries=()):
        return None


class NoTransactions(Persistence):
    def load(self):
        return SavedState(0, None, ())

    def save(self, current_term, voted_for, unsaved_from=None, entries=()):
        return None

    def save_snapshot(self, snapshot_index, snapshot_term, snapshot):
        return None


class Complete(Persistence):
    def __init__(self):
        self.state = SavedState(0, None, ())

    def transaction(self):
        return nullcontext()

    def load(self):
        return self.state

    def save(self, current_term, voted_for, unsaved_from=None, entries=()):
        self.state = SavedState(current_term, voted_for, tuple(entries))

    def save_snapshot(self, snapshot_index, snapshot_term, snapshot):
        self.state = SavedState(self.state.current_term, self.state.voted_for, (), snapshot_index, snapshot_term, snapshot)


def test_the_interface_itself_cannot_be_created():
    with pytest.raises(TypeError):
        Persistence()


@pytest.mark.parametrize("incomplete", [OnlyLoads, OnlySaves, NoSnapshots, NoTransactions])
def test_a_persistence_missing_a_required_part_cannot_be_created(incomplete):
    with pytest.raises(TypeError):
        incomplete()


def test_a_complete_persistence_can_be_created_and_used():
    persistence = Complete()
    assert isinstance(persistence, Persistence)
    assert persistence.load() == SavedState(0, None, ())
    persistence.save(2, "b")
    assert persistence.load() == SavedState(2, "b", ())


def test_a_saved_state_names_its_parts():
    state = SavedState(current_term=4, voted_for="c", entries=("x",))
    assert (state.current_term, state.voted_for, state.entries) == (4, "c", ("x",))
