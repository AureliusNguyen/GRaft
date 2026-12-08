from abc import ABC, abstractmethod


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
        