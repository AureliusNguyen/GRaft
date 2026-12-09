from abc import ABC, abstractmethod
from dataclasses import dataclass

@dataclass(frozen=True)
class SavedState:
    current_term: int
    voted_for: str | None
    entries: tuple
    
class Persistence(ABC):
    @abstractmethod
    def load(self) -> SavedState:
        ...
        
    @abstractmethod
    def save(self, current_term, voted_for, unsaved_from=None, entries=()):
        ...
        
    