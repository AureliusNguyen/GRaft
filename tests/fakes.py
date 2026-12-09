"""A stand-in persistence for server tests that records every save and can be told to fail."""

from graft.persistence.base import Persistence, SavedState


class FakePersistence(Persistence):
    def __init__(self, current_term=0, voted_for=None, entries=(), journal=None):
        self.state = SavedState(current_term, voted_for, tuple(entries))
        self.journal = journal
        self.saves = []
        self.error = None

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
            if not 1 <= unsaved_from <= len(kept) + 1:
                raise ValueError("entries would leave a gap")
            kept = kept[: unsaved_from - 1] + entries
        self.state = SavedState(current_term, voted_for, kept)
        self.saves.append((current_term, voted_for, unsaved_from, entries))
        if self.journal is not None:
            self.journal.append(("save", current_term, voted_for))
