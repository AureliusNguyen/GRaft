from dataclasses import dataclass

@dataclass(frozen=True)
class Request:
    operation: dict
    timestamp: int
    client: str
    
@dataclass(frozen=True)
class PrePrepare:
    sender: str
    view: int
    sequence_number: int
    digest: str
    request: Request
    
@dataclass(frozen=True)
class Prepare:
    sender: str
    view: int
    sequence_number: int
    digest: str
    
@dataclass(frozen=True)
class Commit:
    sender: str
    view: int
    sequence_number: int
    digest: str
    
