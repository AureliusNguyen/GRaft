from dataclasses import dataclass


@dataclass(frozen=True)
class RequestVote:
    sender: str
    receiver: str
    term: int
    last_log_index: int
    last_log_term: int
    
@dataclass(frozen=True)
class RequestVoteResponse:
    sender: str
    receiver: str
    term: int
    vote_granted: bool
    
@dataclass(frozen=True)
class AppendEntries:
    sender: str
    receiver: str
    term: int
    prev_log_index: int
    prev_log_term: int
    entries: tuple
    leader_commit: int
    heartbeat_round: int = 0
    
@dataclass(frozen=True)
class AppendEntriesResponse:
    sender: str
    receiver: str
    term: int
    success: bool
    match_index: int
    heartbeat_round: int = 0
    
@dataclass(frozen=True)
class InstallSnapshot:
    sender: str
    receiver: str
    term: int
    snapshot_index: int
    snapshot_term: int
    offset: int
    data: str
    done: bool
    heartbeat_round: int = 0

@dataclass(frozen=True)
class InstallSnapshotResponse:
    sender: str
    receiver: str
    term: int
    snapshot_index: int
    offset: int
    heartbeat_round: int = 0

@dataclass(frozen=True)
class PreVote:
    sender: str
    receiver: str
    term: int
    last_log_index: int
    last_log_term: int

@dataclass(frozen=True)
class PreVoteResponse:
    sender: str
    receiver: str
    term: int
    vote_granted: bool