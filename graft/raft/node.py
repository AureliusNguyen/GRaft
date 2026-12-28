from dataclasses import dataclass
from enum import Enum
import random

from graft.raft.log import Log, LogEntry
from graft.raft.messages import RequestVote, RequestVoteResponse, AppendEntries, AppendEntriesResponse, InstallSnapshot, InstallSnapshotResponse, PreVote, PreVoteResponse
from graft.raft.snapshot import PartialSnapshot
from graft.serialization import json_bytes, parse_json

MAX_ENTRIES_BYTES = 10**6
SNAPSHOT_CHUNK_BYTES = 10**6

class Role(Enum):
    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"
    PRE_CANDIDATE = "pre_candidate"
    
def is_configuration(command):
    if not isinstance(command, dict) or command.get("op") != "configuration":
        return False
    
    members = command.get("members")
    
    if not isinstance(members, list) or not members or len(set(map(str, members))) != len(members):
        return False
    
    return all(isinstance(member, str) and member != "" for member in members)

@dataclass(frozen=True)
class Settings:
    node_id: str
    peers: list
    election_timeout: int
    heartbeat_interval: int
    pre_vote: bool = False
    joining: bool = False
    non_voters: tuple = ()
    max_entries_bytes: int = MAX_ENTRIES_BYTES
    snapshot_chunk_bytes: int = SNAPSHOT_CHUNK_BYTES

class RaftNode:
    def __init__(self, settings: Settings, rng: random.Random):
        self.node_id = settings.node_id
        self.initial_members = list(settings.peers) if settings.joining else [settings.node_id, *settings.peers]
        self.members = list(self.initial_members)
        self.peers = settings.peers
        self.known_nodes = (set(settings.peers) | set(settings.non_voters)) - {settings.node_id}
        self.configuration_index = 0
        self.election_timeout = settings.election_timeout
        self.max_entries_bytes = settings.max_entries_bytes
        self.snapshot_chunk_bytes = settings.snapshot_chunk_bytes
        self.rng = rng
        self.role = Role.FOLLOWER
        self.current_term = 0
        self.voted_for = None
        self.heartbeat_interval = settings.heartbeat_interval
        self.heartbeat_ticks_remaining = settings.heartbeat_interval
        self.log = Log()
        self.votes_received = set()
        self.next_index = {}
        self.match_index = {}
        self.commit_index = 0
        self.leader_id = None
        self.heartbeat_round = 0
        self.acked_round = {peer: 0 for peer in self.peers}
        self.responded = set()
        self.unanswered = set()
        self.quorum_ticks_remaining = settings.election_timeout
        self.snapshot = None
        self.snapshot_text = None
        self.snapshot_offsets = {}
        self.partial_snapshot = None
        self.pre_vote = settings.pre_vote
        self.pre_votes_received = set()
        self.reset_election_timer()

    def reset_election_timer(self):
        self.ticks_remaining = self.rng.randint(self.election_timeout, self.election_timeout * 2)

    def tick(self) -> list:
        if self.role == Role.LEADER:
            return self.tick_as_leader()

        if self.node_id not in self.members:
            return []

        self.ticks_remaining -= 1

        if self.ticks_remaining > 0:
            return []

        if self.pre_vote:
            return self.start_pre_vote()

        return self.start_election()

    def tick_as_leader(self):
        self.check_quorum()
        self.heartbeat_ticks_remaining -= 1

        if self.role != Role.LEADER or self.heartbeat_ticks_remaining > 0:
            return []

        return self.send_heartbeat()

    def start_quorum_check(self):
        self.responded = {self.node_id}
        self.quorum_ticks_remaining = self.election_timeout

    def check_quorum(self):
        self.quorum_ticks_remaining -= 1

        if self.quorum_ticks_remaining > 0:
            return

        for peer in set(self.snapshot_offsets) - self.responded:
            del self.snapshot_offsets[peer]

        if not self.has_majority(self.responded):
            self.role = Role.FOLLOWER
            self.leader_id = None

        self.start_quorum_check()
    
    def has_majority(self, voters):
        return len(set(voters) & set(self.members)) * 2 > len(self.members)
    
    def start_pre_vote(self):
        self.role = Role.PRE_CANDIDATE
        self.pre_votes_received = {self.node_id}
        self.leader_id = None
        self.reset_election_timer()
                
        if self.has_majority(self.pre_votes_received):
            return self.start_election()
        
        return [PreVote(self.node_id, peer, self.current_term + 1, self.log.last_index, self.log.last_term) for peer in self.peers]
    
    def handle_pre_vote(self, message):
        log_is_ok = message.last_log_term > self.log.last_term or (message.last_log_term == self.log.last_term and message.last_log_index >= self.log.last_index)
        granted = message.term > self.current_term and self.leader_id is None and log_is_ok
        term = message.term if granted else self.current_term 
        
        return [PreVoteResponse(self.node_id, message.sender, term, granted)]
    
    def handle_pre_vote_response(self, message):
        if not message.vote_granted:
            self.catch_up(message.term)
            return []
        
        if self.role != Role.PRE_CANDIDATE or message.term != self.current_term + 1:
            return []
        
        self.pre_votes_received.add(message.sender)
        
        if self.has_majority(self.pre_votes_received):
            return self.start_election()
        
        return []
    
            
    def start_election(self) -> list:
        self.role = Role.CANDIDATE
        self.current_term += 1
        self.voted_for = self.node_id
        self.votes_received = {self.node_id}
        self.leader_id = None
        self.try_to_become_leader()
        self.reset_election_timer()
        
        votes = []
        
        for peer in self.peers:
            votes.append(RequestVote(self.node_id, peer, self.current_term, self.log.last_index, self.log.last_term))
            
        return votes

    def catch_up(self, term: int):
        if term > self.current_term:
            self.current_term = term
            self.role = Role.FOLLOWER
            self.voted_for = None
            self.leader_id = None

    def handle_request_vote(self, message: RequestVote) -> list[RequestVoteResponse]:
        # Phase 1: catch up if the message is from a newer term
        self.catch_up(message.term)
            
        # Phase 2: decide if we should grant the vote to the sender
        same_term = message.term == self.current_term
        vote_is_free = not self.voted_for or self.voted_for == message.sender
        # Log is ok if sender's last log of the term is > ours. Tie breaker by index if in the same term.
        log_is_ok = message.last_log_term > self.log.last_term or (message.last_log_term == self.log.last_term and message.last_log_index >= self.log.last_index)
        granted = same_term and vote_is_free and log_is_ok
        
        # Phase 3: act on the decision, then reply once
        if granted:
            self.voted_for = message.sender
            self.reset_election_timer()
        
        return [RequestVoteResponse(self.node_id, message.sender, self.current_term, granted)]
            
    def handle_request_vote_response(self, message: RequestVoteResponse) -> list:
        # Phase 1: seeing a higher term means we are behind, so we need to update our term and become a follower
        self.catch_up(message.term)
        
        # Phase 2: decide if this response is a vote from another node for us
        still_candidate = self.role == Role.CANDIDATE
        same_election = message.term == self.current_term
        our_vote_is_granted = still_candidate and same_election and message.vote_granted
        
        # Phase 3: act on the decision, then reply once
        if our_vote_is_granted:
            self.votes_received.add(message.sender)
            return self.try_to_become_leader()
            
        return []
            
    def try_to_become_leader(self):
        if self.has_majority(self.votes_received):
            self.role = Role.LEADER
            self.reset_election_timer()
            self.leader_id = self.node_id
            
            self.start_quorum_check()
            self.snapshot_offsets = {}
            
            for peer in self.peers:
                self.next_index[peer] = self.log.last_index + 1
                self.match_index[peer] = 0
                self.acked_round[peer] = 0
            
            self.log.append(LogEntry(term=self.current_term, command=None))
            self.advance_commit_index()
            
            return self.send_heartbeat()
            
        return []

    def send_heartbeat(self) -> list:
        self.heartbeat_ticks_remaining = self.heartbeat_interval
        heartbeats = []
        
        for peer in self.peers:
            heartbeats.append(self.append_entries_for(peer))
            
        return heartbeats
    
    def is_behind(self, peer) -> bool:
        return self.next_index[peer] <= self.log.last_index or self.acked_round[peer] < self.heartbeat_round

    def replicate(self) -> list:
        if self.role != Role.LEADER:
            return []

        return [self.append_entries_for(peer) for peer in self.peers if self.is_behind(peer) and peer not in self.unanswered]

    def append_entries_for(self, peer) -> AppendEntries:
        self.unanswered.add(peer)

        if self.next_index[peer] <= self.log.snapshot_index:
            return self.snapshot_chunk_for(peer)    
            
        prev_log_index = self.next_index[peer] - 1
        prev_log_term = self.log.term_at(prev_log_index)
        entries = self.entries_to_send(peer)
        
        return AppendEntries(sender=self.node_id, receiver=peer, term=self.current_term, prev_log_index=prev_log_index, prev_log_term=prev_log_term, entries=entries, leader_commit=self.commit_index, heartbeat_round=self.heartbeat_round)
    
    def snapshot_chunk_for(self, peer) -> InstallSnapshot:
        if self.snapshot_text is None:
            self.snapshot_text = json_bytes(self.snapshot).decode()

        offset = self.snapshot_offsets.get(peer, 0)
        end = offset + self.snapshot_chunk_bytes

        return InstallSnapshot(
            sender=self.node_id,
            receiver=peer,
            term=self.current_term,
            snapshot_index=self.log.snapshot_index,
            snapshot_term=self.log.snapshot_term,
            offset=offset,
            data=self.snapshot_text[offset:end],
            done=end >= len(self.snapshot_text),
            heartbeat_round=self.heartbeat_round,
        )

    def is_sending_snapshot(self) -> bool:
        return self.role == Role.LEADER and bool(self.snapshot_offsets)
    
    def entries_to_send(self, peer) -> tuple:
        entries = []
        size = 0

        for entry in self.log.entries_from(self.next_index[peer]):
            size += len(json_bytes(vars(entry)))

            if entries and size > self.max_entries_bytes:
                break

            entries.append(entry)

        return tuple(entries)
    
    def propose(self, command):
        if self.role != Role.LEADER:
            return None
        
        proposed_index = self.log.append(LogEntry(term=self.current_term, command=command))
        self.advance_commit_index()
        
        return proposed_index
        
        
    def handle_append_entries(self, message: AppendEntries) -> list[AppendEntriesResponse]:
        # Phase 1: seeing a higher term means we are behind, so we need to update our term and become a follower
        self.catch_up(message.term)
        
        # Phase 2: check if this is from the leader of my current term and if I am up to date
        from_current_leader = message.term == self.current_term 
        
        if from_current_leader:
            self.role = Role.FOLLOWER
            self.reset_election_timer()
            self.leader_id = message.sender
            
        success = from_current_leader and self.log.matches(message.prev_log_index, message.prev_log_term)
        
        # Phase 3: act on the decision, then reply once
        if success:
            self.store_entries(message.prev_log_index, message.entries)
            match_index = message.prev_log_index + len(message.entries)
            self.commit_index = max(self.commit_index, min(message.leader_commit, match_index))
        else:
            match_index = 0
            
        return [AppendEntriesResponse(self.node_id, message.sender, self.current_term, success, match_index, message.heartbeat_round)]
    
    def advance_commit_index(self):
        for index in range(self.log.last_index, self.commit_index, -1):
            if self.log.term_at(index) != self.current_term:
                break
            
            holders = [self.node_id] + [peer for peer in self.peers if self.match_index[peer] >= index]
                    
            if self.has_majority(holders):
                self.commit_index = index
                break
            

        if self.node_id not in self.members and self.commit_index >= self.configuration_index:
            self.role = Role.FOLLOWER
            self.leader_id = None
    
    def handle_append_entries_response(self, message: AppendEntriesResponse) -> list:
        self.catch_up(message.term)
        
        if self.role != Role.LEADER or message.term != self.current_term:
            return []
        
        if message.success and message.match_index > self.log.last_index:
            return []
        
        if message.heartbeat_round > self.heartbeat_round:
            return []
        
        self.note_response(message)
        peer = message.sender
        
        if message.success:
            self.match_index[peer] = max(self.match_index[peer], message.match_index)
            self.next_index[peer] = self.match_index[peer] + 1
            self.snapshot_offsets.pop(peer, None)
            self.advance_commit_index()
            
            return []
        
        self.next_index[peer] = max(self.next_index[peer] - 1, self.match_index[peer] + 1)
        return [self.append_entries_for(peer)]
    
    def note_response(self, message):
        self.responded.add(message.sender)
        self.unanswered.discard(message.sender)
        self.acked_round[message.sender] = max(self.acked_round[message.sender], message.heartbeat_round)

    def handle_install_snapshot_response(self, message: InstallSnapshotResponse) -> list:
        self.catch_up(message.term)

        if self.role != Role.LEADER or message.term != self.current_term:
            return []

        if message.heartbeat_round > self.heartbeat_round:
            return []

        self.note_response(message)
        peer = message.sender

        if message.snapshot_index != self.log.snapshot_index or self.next_index[peer] > self.log.snapshot_index:
            return []

        if message.offset == self.snapshot_offsets.get(peer, 0):
            return []

        self.snapshot_offsets[peer] = message.offset

        return [self.snapshot_chunk_for(peer)]
    
    def store_entries(self, prev_log_index, entries):
        for offset, entry in enumerate(entries, start=1):
            index = prev_log_index + offset
            
            # conflict: we have an entry at index, and its term differs from entry.term
            if index <= self.log.last_index and not self.log.matches(index, entry.term):
                self.log.truncate_from(index)
                self.refresh_members()
                
            # missing: we don't have an entry at index, meaning the index is past the end of our log
            if index > self.log.last_index:
                self.log.append(entry)
                
                if is_configuration(entry.command):
                    self.set_members(entry.command["members"], index)
                        
    def restore(self, state):
        self.current_term = state.current_term
        self.voted_for = state.voted_for
        self.log = Log()
        self.log.install_snapshot(state.snapshot_index, state.snapshot_term)

        for entry in state.entries:
            self.log.append(entry)

        self.log.mark_saved()
        self.set_snapshot(state.snapshot)
        self.commit_index = state.snapshot_index
        self.refresh_members()
    
    def compact(self, index, snapshot):
        members = self.members_at(index)
        self.log.compact(index)
        self.set_snapshot({**snapshot, "members": members})

    def set_snapshot(self, snapshot):
        self.snapshot = snapshot
        self.snapshot_text = None
        self.snapshot_offsets = {}

    def is_believable(self, snapshot, snapshot_index):
        if not isinstance(snapshot, dict) or type(snapshot.get("last_applied")) is not int:
            return False

        data, requests = snapshot.get("data"), snapshot.get("requests")

        if "members" in snapshot and not is_configuration({"op": "configuration", "members": snapshot["members"]}):
            return False

        if snapshot["last_applied"] != snapshot_index or not isinstance(data, dict) or not isinstance(requests, dict):
            return False

        for remembered in requests.values():
            if not isinstance(remembered, list) or len(remembered) != 2:
                return False

            if type(remembered[0]) is not int or remembered[0] > snapshot_index:
                return False

        return True

    def handle_install_snapshot(self, message):
        if message.snapshot_index < 1 or not 1 <= message.snapshot_term <= message.term:
            return []

        self.catch_up(message.term)

        if message.term != self.current_term:
            return [AppendEntriesResponse(self.node_id, message.sender, self.current_term, False, 0, message.heartbeat_round)]

        self.role = Role.FOLLOWER
        self.reset_election_timer()
        self.leader_id = message.sender

        if message.snapshot_index > self.commit_index:
            if not self.receive_chunk(message):
                return [InstallSnapshotResponse(self.node_id, message.sender, self.current_term, message.snapshot_index, self.partial_snapshot.size, message.heartbeat_round)]

            snapshot = self.take_received_snapshot()

            if not self.is_believable(snapshot, message.snapshot_index):
                return []

            self.log.install_snapshot(message.snapshot_index, message.snapshot_term)
            self.set_snapshot(snapshot)
            self.commit_index = message.snapshot_index
            self.refresh_members()

        self.partial_snapshot = None

        return [AppendEntriesResponse(self.node_id, message.sender, self.current_term, True, message.snapshot_index, message.heartbeat_round)]

    def receive_chunk(self, message) -> bool:
        source = (message.term, message.snapshot_index)

        if self.partial_snapshot is None or self.partial_snapshot.source != source:
            self.partial_snapshot = PartialSnapshot(source)

        self.partial_snapshot.add(message.offset, message.data)

        return message.done and self.partial_snapshot.size == message.offset + len(message.data)

    def take_received_snapshot(self):
        text = self.partial_snapshot.text()
        self.partial_snapshot = None

        try:
            return parse_json(text)
        except (ValueError, RecursionError):
            return None    
        
    def start_read(self):
        if self.role != Role.LEADER:
            return None

        if self.log.term_at(self.commit_index) != self.current_term:
            return None

        self.heartbeat_round += 1

        return self.heartbeat_round

    def confirmed_round(self):
        rounds = [self.heartbeat_round if member == self.node_id else self.acked_round[member] for member in self.members]

        return sorted(rounds, reverse=True)[len(self.members) // 2]

    HANDLERS = {
        RequestVote: handle_request_vote,
        RequestVoteResponse: handle_request_vote_response,
        AppendEntries: handle_append_entries,
        AppendEntriesResponse: handle_append_entries_response,
        InstallSnapshot: handle_install_snapshot,
        InstallSnapshotResponse: handle_install_snapshot_response,
        PreVote: handle_pre_vote,
        PreVoteResponse: handle_pre_vote_response,
    }
    
    REPLIES = (RequestVoteResponse, PreVoteResponse, AppendEntriesResponse, InstallSnapshotResponse)

    def handle(self, message) -> list:
        handler = self.HANDLERS.get(type(message))

        if handler is None:
            raise TypeError(f"Not a Raft message: {message!r}")

        if message.receiver != self.node_id or message.sender not in self.known_nodes:
            return []
        
        if isinstance(message, self.REPLIES) and message.sender not in self.peers:
            return []

        return handler(self, message)

    def set_members(self, members, index):
        self.members = list(members)
        self.peers = [member for member in self.members if member != self.node_id]
        self.configuration_index = index

        for progress in (self.acked_round, self.next_index, self.match_index, self.snapshot_offsets):
            for node_id in [node_id for node_id in progress if node_id not in self.peers]:
                del progress[node_id]

        for peer in self.peers:
            self.acked_round.setdefault(peer, 0)
            self.next_index.setdefault(peer, self.log.snapshot_index + 1)
            self.match_index.setdefault(peer, 0)

    def refresh_members(self):
        for index in range(self.log.last_index, self.log.snapshot_index, -1):
            command = self.log.entry_at(index).command

            if is_configuration(command):
                return self.set_members(command["members"], index)

        if self.snapshot is not None and "members" in self.snapshot:
            return self.set_members(self.snapshot["members"], self.log.snapshot_index)

        self.set_members(self.initial_members, 0)

    def members_at(self, index):
        for earlier in range(min(index, self.log.last_index), self.log.snapshot_index, -1):
            command = self.log.entry_at(earlier).command

            if is_configuration(command):
                return list(command["members"])

        if self.snapshot is not None and "members" in self.snapshot:
            return list(self.snapshot["members"])

        return list(self.initial_members)

    def propose_configuration(self, members):
        if self.role != Role.LEADER:
            return None

        if not is_configuration({"op": "configuration", "members": members}) or len(set(members) ^ set(self.members)) != 1 or not set(members) <= self.known_nodes | {self.node_id}:
            raise ValueError("A configuration change adds or removes exactly one known node")

        if self.configuration_index > self.commit_index or self.log.term_at(self.commit_index) != self.current_term:
            raise ValueError("Another configuration change is not committed yet")

        index = self.log.append(LogEntry(term=self.current_term, command={"op": "configuration", "members": list(members)}))
        self.set_members(members, index)
        self.advance_commit_index()

        return index