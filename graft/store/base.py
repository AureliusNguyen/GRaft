from abc import ABC, abstractmethod

DEDUP_WINDOW = 10_000

class Store(ABC):
    @abstractmethod
    def apply(self, index, command):
        ...
        
    @property
    @abstractmethod
    def last_applied(self) -> int:
        ...
        
    @abstractmethod
    def snapshot(self) -> dict:
        ...
    
    @abstractmethod
    def query(self, command):
        ...