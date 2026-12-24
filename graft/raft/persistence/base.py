from abc import ABC, abstractmethod
from dataclasses import dataclass

@dataclass(frozen=True)
class SavedState:
    current_term: int
    voted_for: str | None
    entries: tuple
    snapshot_index: int = 0
    snapshot_term: int = 0
    snapshot: dict | None = None
    
class Persistence(ABC):
    @abstractmethod
    def transaction(self):
        ...
        
    @abstractmethod
    def load(self) -> SavedState:
        ...
        
    @abstractmethod
    def save(self, current_term, voted_for, unsaved_from=None, entries=()):
        ...
        
    @abstractmethod
    def save_snapshot(self, snapshot_index, snapshot_term, snapshot):
        ...