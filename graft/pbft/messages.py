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


@dataclass(frozen=True)
class PreparedCertificate:
    pre_prepare: object
    prepares: tuple


@dataclass(frozen=True)
class ViewChange:
    sender: str
    view: int
    prepared: tuple
    checkpoint: tuple = ()

@dataclass(frozen=True)
class Checkpoint:
    sender: str
    sequence_number: int
    digest: str

@dataclass(frozen=True)
class NewView:
    sender: str
    view: int
    view_changes: tuple
    pre_prepares: tuple


NULL_REQUEST = Request(operation=None, timestamp=0, client="")
