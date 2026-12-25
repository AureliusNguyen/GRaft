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
    def take_snapshot(self) -> dict:
        ...
    
    @abstractmethod
    def install_snapshot(self, snapshot):
        ...
        
    @abstractmethod
    def result_of(self, request_id):
        ...
        
    @abstractmethod
    def query(self, command):
        ...