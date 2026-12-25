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
    request: object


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

@dataclass(frozen=True)
class Reply:
    sender: str
    view: int
    timestamp: int
    client: str
    result: object
    
@dataclass(frozen=True)
class Fetch:
    sender: str
    sequence_number: int


@dataclass(frozen=True)
class Data:
    sender: str
    sequence_number: int
    state: dict


@dataclass(frozen=True)
class Status:
    sender: str
    view: int
    in_view_change: bool
    low_watermark: int
    commit_index: int
    prepared: tuple = ()
    committed: tuple = ()
    view_changes: tuple = ()
