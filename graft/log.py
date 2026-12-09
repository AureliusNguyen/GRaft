from dataclasses import dataclass
from typing import Any


class Log:
    def __init__(self):
        self.entries = []
        self.unsaved_from = None
    
    @property
    def last_index(self):
        return len(self.entries)
    
    @property
    def last_term(self):
        if not self.entries:
            return 0
        else:
            return self.entries[-1].term
        
    def append(self, entry) -> int:
        if entry.term < self.last_term:
            raise ValueError("Term is invalid.")
        
        self.entries.append(entry)
        self.mark_unsaved(self.last_index)
        
        return self.last_index
    
    def term_at(self, index) -> int:
        if index < 0 or index > self.last_index:
            raise IndexError("Index is invalid.")
        elif index == 0:
            return 0
        else:
            return self.entries[index - 1].term
    
    def entry_at(self, index):
        if index < 1 or index > self.last_index:
            raise IndexError("Entry index is invalid")
        
        return self.entries[index - 1]
        
    def entries_from(self, index) -> list:
        if index < 1 or index > self.last_index + 1:
            raise IndexError("Entries from index is invalid")
        else:
            return self.entries[index - 1:]
            
    def truncate_from(self, index):
        if index < 1:
            raise ValueError("Truncate index is invalid")
        
        if index <= self.last_index:
            self.mark_unsaved(index)
        
        del self.entries[index - 1:]

    def mark_unsaved(self, index):
        if self.unsaved_from is None or index < self.unsaved_from:
            self.unsaved_from = index
    
    def mark_saved(self):
        self.unsaved_from = None
    
    def matches(self, index, term) -> bool:
        if  0 <= index <= self.last_index and term == self.term_at(index):
            return True
        else:
            return False
        
@dataclass(frozen=True)
class LogEntry:
    term: int
    command: Any
    