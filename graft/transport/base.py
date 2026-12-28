from abc import ABC, abstractmethod

class Transport(ABC):
    on_arrival = staticmethod(lambda: None)

    def start(self):
        pass
    
    def stop(self):
        pass
    
    def send(self, message):
        self.send_to(message.receiver, message)
        
    @abstractmethod
    def send_to(self, receiver: str, message):
        ...
        
    @abstractmethod
    def receive(self) -> list:
        ...