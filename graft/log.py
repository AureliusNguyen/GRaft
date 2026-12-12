from dataclasses import dataclass
from typing import Any


class Log:
    def __init__(self):
        self.entries = []
        self.unsaved_from = None
        self.snapshot_index = 0
        self.snapshot_term = 0
    
    @property
    def last_index(self):
        return self.snapshot_index + len(self.entries)
    
    @property
    def last_term(self):
        if not self.entries:
            return self.snapshot_term
        else:
            return self.entries[-1].term
        
    def position(self, index):
        return index - self.snapshot_index - 1
        
    def append(self, entry) -> int:
        if entry.term < self.last_term:
            raise ValueError("Term is invalid.")
        
        self.entries.append(entry)
        self.mark_unsaved(self.last_index)
        
        return self.last_index
    
    def term_at(self, index) -> int:
        if index < self.snapshot_index or index > self.last_index:
            raise IndexError("Index is invalid.")

        if index == self.snapshot_index:
            return self.snapshot_term

        return self.entries[self.position(index)].term
    
    def entry_at(self, index):
        if index <= self.snapshot_index or index > self.last_index:
            raise IndexError("Entry index is invalid")

        return self.entries[self.position(index)]
        
    def entries_from(self, index) -> list:
        if index <= self.snapshot_index or index > self.last_index + 1:
            raise IndexError("Entries from index is invalid")

        return self.entries[self.position(index):]
            
    def truncate_from(self, index):
        if index <= self.snapshot_index:
            raise ValueError("Truncate index is invalid")

        if index <= self.last_index:
            self.mark_unsaved(index)

        del self.entries[self.position(index):]

    def mark_unsaved(self, index):
        if self.unsaved_from is None or index < self.unsaved_from:
            self.unsaved_from = index
    
    def mark_saved(self):
        self.unsaved_from = None
    
    def matches(self, index, term) -> bool:
        if 0 <= index < self.snapshot_index:
            return True
        
        return self.snapshot_index <= index <= self.last_index and term == self.term_at(index)
    
    def compact(self, index):
        if index < self.snapshot_index or index > self.last_index:
            raise ValueError("Only entries the log holds can be compacted")

        if self.unsaved_from is not None and index >= self.unsaved_from:
            raise ValueError("Entries that are not saved cannot be compacted")

        term = self.term_at(index)
        del self.entries[: self.position(index) + 1]
        self.snapshot_index = index
        self.snapshot_term = term
        
    def install_snapshot(self, index, term):
        if index < self.snapshot_index:
            raise ValueError("The snapshot is older than the one the log starts from")
        
        agrees = self.matches(index, term) and (self.unsaved_from is None or index < self.unsaved_from)
        
        if agrees:
            self.compact(index)
            return
        
        self.entries = []
        self.snapshot_index = index
        self.snapshot_term = term
        self.unsaved_from = index + 1
        
@dataclass(frozen=True)
class LogEntry:
    term: int
    command: Any
    