from abc import ABC, abstractmethod

DEDUP_WINDOW = 10_000

class Store(ABC):
    def apply(self, index, command):
        results = self.apply_all(index, [command])

        return None if results is None else results[0]

    @abstractmethod
    def apply_all(self, index, commands) -> list | None:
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