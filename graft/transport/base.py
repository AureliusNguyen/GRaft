from abc import ABC, abstractmethod

class Transport(ABC):
    def start(self):
        pass
    
    def stop(self):
        pass
    
    @abstractmethod
    def send(self, message):
        ...
        
    @abstractmethod
    def receive(self) -> list:
        ...