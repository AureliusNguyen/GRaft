"""A stand-in persistence for server tests that records every save and can be told to fail."""

from contextlib import contextmanager

from graft.raft.persistence.base import Persistence, SavedState


class FakePersistence(Persistence):
    def __init__(self, current_term=0, voted_for=None, entries=(), journal=None):
        self.state = SavedState(current_term, voted_for, tuple(entries))
        self.journal = journal
        self.saves = []
        self.error = None

    @contextmanager
    def transaction(self):
        before = self.state
        try:
            yield
        except BaseException:
            self.state = before
            raise

    def load(self):
        return self.state

    def save(self, current_term, voted_for, unsaved_from=None, entries=()):
        if self.error is not None:
            raise self.error
        entries = tuple(entries)
        kept = self.state.entries
        if unsaved_from is None and entries:
            raise ValueError("entries without an index")
        if unsaved_from is not None:
            first = self.state.snapshot_index + 1
            if not first <= unsaved_from <= first + len(kept):
                raise ValueError("entries would leave a gap")
            kept = kept[: unsaved_from - first] + entries
        self.state = SavedState(
            current_term,
            voted_for,
            kept,
            self.state.snapshot_index,
            self.state.snapshot_term,
            self.state.snapshot,
        )
        self.saves.append((current_term, voted_for, unsaved_from, entries))
        if self.journal is not None:
            self.journal.append(("save", current_term, voted_for))

    def save_snapshot(self, snapshot_index, snapshot_term, snapshot):
        if self.error is not None:
            raise self.error
        if snapshot_index < self.state.snapshot_index:
            raise ValueError("an older snapshot")
        covered = snapshot_index - self.state.snapshot_index
        held = self.state.entries
        agrees = 0 < covered <= len(held) and held[covered - 1].term == snapshot_term
        self.state = SavedState(
            self.state.current_term,
            self.state.voted_for,
            held[covered:] if agrees or covered == 0 else (),
            snapshot_index,
            snapshot_term,
            snapshot,
        )
        self.snapshots = getattr(self, "snapshots", []) + [(snapshot_index, snapshot_term, snapshot)]
        if self.journal is not None:
            self.journal.append(("save_snapshot", snapshot_index, snapshot_term))
