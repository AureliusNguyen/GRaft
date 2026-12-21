"""Runs several Raft nodes in one process on a fake clock and network, with crashes and restarts, checking safety rules after every step."""

import random
from pathlib import Path

from graft.raft.node import RaftNode, Role, Settings
from graft.raft.persistence.base import SavedState
from graft.raft.persistence.sqlite import SQLitePersistence
from graft.raft.server import RaftServer
from graft.store.in_memory import MemoryStore
from graft.transport.base import Transport
from graft.transport.memory import MemoryNetwork

ELECTION_TIMEOUT = 10
HEARTBEAT_INTERVAL = 3
FULL_COMMIT_CHECK_EVERY = 20


class NodeCrashed(BaseException):
    pass


class WatchedTransport(Transport):
    def __init__(self, inner, after_send):
        self.inner = inner
        self.after_send = after_send

    def send_to(self, receiver, message):
        self.inner.send_to(receiver, message)
        self.after_send(message)

    def receive(self):
        return self.inner.receive()


class WatchedStore(MemoryStore):
    def __init__(self, applied):
        super().__init__()
        self.applied = applied

    def apply(self, index, command):
        agreed = self.applied.setdefault(index, command)
        assert agreed == command, f"index {index} was applied as {agreed} on one node and as {command} on another"
        return super().apply(index, command)


def entries_of(node):
    return node.log.entries_from(node.log.snapshot_index + 1)


def entries_by_index(node):
    return dict(enumerate(entries_of(node), start=node.log.snapshot_index + 1))


def state_of(node):
    return SavedState(
        node.current_term,
        node.voted_for,
        tuple(entries_of(node)),
        node.log.snapshot_index,
        node.log.snapshot_term,
        getattr(node, "snapshot", None),
    )


class Cluster:
    def __init__(self, node_ids, seed, drop_rate=0.0, max_delay=1, folder=None, snapshot_threshold=None, pre_vote=False, joining=()):
        self.joining = tuple(joining)
        self.snapshot_threshold = snapshot_threshold
        self.pre_vote = pre_vote
        self.network = MemoryNetwork(random.Random(f"{seed}/network"), drop_rate, max_delay)
        self.node_ids = tuple(node_ids)
        self.seed = seed
        self.folder = folder
        self.restarts = {node_id: 0 for node_id in node_ids}
        self.sends_until_crash = {}
        self.crashed = set()
        self.failed = set()
        self.sent_log = []
        self.nodes, self.persistences, self.servers = {}, {}, {}
        self.applied = {}
        self.stores = {node_id: WatchedStore(self.applied) for node_id in node_ids}
        for node_id in node_ids:
            self.build(node_id)
        self.stopped = set(self.joining)
        self.leader_of_term = {}
        self.highest_term_seen = {node_id: 0 for node_id in node_ids}
        self.vote_in_term = {}
        self.log_of_leader = {}
        self.committed = {}
        self.commit_seen = {node_id: 0 for node_id in node_ids}
        self.highest_commit = {node_id: 0 for node_id in node_ids}
        self.steps = 0
        self.data_after = {}
        self.applied_seen = {node_id: 0 for node_id in node_ids}

    def raft_file(self, node_id):
        return ":memory:" if self.folder is None else Path(self.folder) / f"{node_id}.db"

    def build(self, node_id):
        restarts = self.restarts[node_id]
        rng_name = f"{self.seed}/{node_id}" if restarts == 0 else f"{self.seed}/{node_id}/{restarts}"
        node = RaftNode(
            Settings(
                node_id=node_id,
                peers=[other for other in self.node_ids if other != node_id and other not in self.joining],
                election_timeout=ELECTION_TIMEOUT,
                heartbeat_interval=HEARTBEAT_INTERVAL,
                pre_vote=self.pre_vote,
                joining=node_id in self.joining,
                non_voters=[other for other in self.joining if other != node_id],
            ),
            rng=random.Random(rng_name),
        )
        persistence = SQLitePersistence(self.raft_file(node_id))
        saved = persistence.load()
        node.restore(saved)
        assert state_of(node) == saved, f"{node_id} was restored as {state_of(node)} from a file holding {saved}"
        transport = WatchedTransport(self.network.transport_for(node_id), lambda message: self.after_send(node_id, message))
        self.nodes[node_id] = node
        self.persistences[node_id] = persistence
        options = {} if self.snapshot_threshold is None else {"snapshot_threshold": self.snapshot_threshold}
        self.servers[node_id] = RaftServer(node, transport, self.stores[node_id], persistence, **options)

    def after_send(self, node_id, message):
        if self.folder is not None:
            self.sent_log.append((self.steps, message))
        if node_id not in self.sends_until_crash:
            return
        self.sends_until_crash[node_id] -= 1
        if self.sends_until_crash[node_id] <= 0:
            del self.sends_until_crash[node_id]
            raise NodeCrashed(node_id)

    def step(self):
        self.steps += 1
        self.network.advance()
        for node_id in self.node_ids:
            server = self.servers[node_id]
            if node_id in self.stopped:
                server.transport.receive()
                continue
            try:
                server.step()
            except NodeCrashed:
                self.crash(node_id, during_a_send=True)
            if server.failure is not None and node_id not in self.failed:
                self.failed.add(node_id)
                self.stopped.add(node_id)
        self.check_safety()

    def crash_after_sends(self, node_id, count):
        assert self.folder is not None, "a cluster without a folder cannot crash nodes"
        self.sends_until_crash[node_id] = count

    def break_disk(self, node_id):
        assert self.folder is not None, "a cluster without a folder cannot break disks"
        self.persistences[node_id].close()

    def crash(self, node_id, during_a_send=False):
        assert self.folder is not None, "a cluster without a folder cannot crash nodes"
        assert node_id not in self.crashed, f"{node_id} is already crashed"
        self.sends_until_crash.pop(node_id, None)
        self.persistences[node_id].close()
        self.stopped.add(node_id)
        self.crashed.add(node_id)
        if node_id not in self.failed:
            self.check_the_file_holds_what_the_node_promised(node_id, during_a_send)

    def restart(self, node_id, keep_store=False):
        assert node_id in self.crashed, f"{node_id} is not crashed"
        self.restarts[node_id] += 1
        if not keep_store:
            self.stores[node_id] = WatchedStore(self.applied)
            self.applied_seen[node_id] = 0
        self.commit_seen[node_id] = 0
        self.build(node_id)
        self.crashed.discard(node_id)
        self.failed.discard(node_id)
        self.stopped.discard(node_id)

    def saved_state(self, node_id):
        if node_id not in self.crashed:
            return self.persistences[node_id].load()
        reader = SQLitePersistence(self.raft_file(node_id))
        saved = reader.load()
        reader.close()
        return saved

    def check_the_file_holds_what_the_node_promised(self, node_id, during_a_send):
        node, saved = self.nodes[node_id], self.saved_state(node_id)
        held = state_of(node)
        assert (saved.current_term, saved.voted_for) == (held.current_term, held.voted_for), (
            f"{node_id} crashed in term {held.current_term} with vote {held.voted_for}, "
            f"but its file holds term {saved.current_term} with vote {saved.voted_for}"
        )
        assert (saved.snapshot_index, saved.snapshot_term, saved.snapshot) == (
            held.snapshot_index,
            held.snapshot_term,
            held.snapshot,
        ), f"{node_id} crashed with its log starting after index {held.snapshot_index}, but its file holds the snapshot of index {saved.snapshot_index}"
        first = held.snapshot_index + 1
        unsaved_from = node.log.unsaved_from
        must_hold = held.entries if during_a_send or unsaved_from is None else held.entries[: unsaved_from - first]
        assert saved.entries[: len(must_hold)] == must_hold and len(saved.entries) <= len(held.entries), (
            f"{node_id} crashed holding {held.entries} but its file holds {saved.entries}"
        )
        for index in range(first, self.highest_commit[node_id] + 1):
            position = index - first
            assert position < len(saved.entries) and saved.entries[position] == self.committed[index], (
                f"{node_id} had committed index {index} as {self.committed[index]}, but its file does not hold it"
            )

    def run(self, steps):
        for _ in range(steps):
            self.step()

    def run_until(self, condition, max_steps):
        for steps in range(1, max_steps + 1):
            self.step()
            if condition():
                return steps
        return None

    def stop(self, node_id):
        self.stopped.add(node_id)

    def start(self, node_id):
        assert node_id not in self.crashed, f"{node_id} is crashed, restart it instead"
        assert node_id not in self.failed, f"{node_id} has failed, crash and restart it instead"
        self.stopped.discard(node_id)

    def partition(self, *groups):
        self.network.partition(*groups)

    def heal(self):
        self.network.heal()

    def running_nodes(self):
        return [node for node_id, node in self.nodes.items() if node_id not in self.stopped]

    def leaders(self):
        return [node.node_id for node in self.running_nodes() if node.role == Role.LEADER]

    def propose(self, command):
        leaders = [node for node in self.running_nodes() if node.role == Role.LEADER]
        if not leaders:
            return None
        return max(leaders, key=lambda node: node.current_term).propose(command)

    def logs(self):
        return {node.node_id: entries_of(node) for node in self.running_nodes()}

    def logs_agree(self):
        nodes = self.running_nodes()
        if len({node.log.last_index for node in nodes}) > 1:
            return False
        agreed = {}
        for node in nodes:
            for index, entry in entries_by_index(node).items():
                if agreed.setdefault(index, entry) != entry:
                    return False
        return True

    def followers_hold_the_leaders_log(self):
        if not self.is_stable():
            return False
        [leader] = self.leaders()
        leader_node = self.nodes[leader]
        leader_log = entries_by_index(leader_node)
        for node in self.running_nodes():
            if node.log.last_index < leader_node.log.last_index:
                return False
            held = entries_by_index(node)
            if any(held[index] != entry for index, entry in leader_log.items() if index in held):
                return False
        return True

    def has_converged(self):
        return self.is_stable() and self.logs_agree()

    def commit_indexes(self):
        return {node.node_id: node.commit_index for node in self.running_nodes()}

    def everyone_committed(self, index):
        return all(commit >= index for commit in self.commit_indexes().values())

    def everyone_applied(self, index):
        return all(self.stores[node.node_id].last_applied >= index for node in self.running_nodes())

    def data(self):
        return {node.node_id: self.stores[node.node_id].snapshot() for node in self.running_nodes()}

    def members(self):
        leaders = [node for node in self.running_nodes() if node.role == Role.LEADER]
        if not leaders:
            return None
        return list(max(leaders, key=lambda node: node.current_term).members)

    def member_nodes(self):
        members = self.members()
        return [node for node in self.running_nodes() if members is not None and node.node_id in members]

    def members_applied(self, index):
        nodes = self.member_nodes()
        return bool(nodes) and all(self.stores[node.node_id].last_applied >= index for node in nodes)

    def propose_configuration(self, members):
        leaders = [node for node in self.running_nodes() if node.role == Role.LEADER]
        if not leaders:
            return None
        return max(leaders, key=lambda node: node.current_term).propose_configuration(list(members))

    def is_stable(self):
        running = self.running_nodes()
        if self.joining:
            members = self.members()
            running = [node for node in running if members is not None and node.node_id in members]
            if not running:
                return False
        followers = [node for node in running if node.role == Role.FOLLOWER]
        same_term = len({node.current_term for node in running}) == 1

        return (
            len(self.leaders()) == 1
            and len(followers) == len(running) - 1
            and same_term
        )

    def check_safety(self):
        for node_id, node in self.nodes.items():
            if node_id in self.failed:
                continue
            self.check_one_leader_per_term(node_id, node)
            self.check_known_leader(node_id, node)
            self.check_term_never_decreases(node_id, node)
            self.check_one_vote_per_term(node_id, node)
            self.check_log_terms(node_id, node)
            self.check_leader_only_appends(node_id, node)
            self.check_committed_entries_never_change(node_id, node)
            self.check_stores_agree(node_id, node)
        self.check_logs_match()

    def check_one_leader_per_term(self, node_id, node):
        if node.role != Role.LEADER:
            return
        first_leader = self.leader_of_term.setdefault(node.current_term, node_id)
        assert first_leader == node_id, (
            f"two leaders in term {node.current_term}: {first_leader} and {node_id}"
        )

    def check_term_never_decreases(self, node_id, node):
        assert node.current_term >= self.highest_term_seen[node_id], (
            f"{node_id} went back from term {self.highest_term_seen[node_id]} to {node.current_term}"
        )
        self.highest_term_seen[node_id] = node.current_term

    def check_one_vote_per_term(self, node_id, node):
        if node.voted_for is None:
            return
        first_vote = self.vote_in_term.setdefault((node_id, node.current_term), node.voted_for)
        assert first_vote == node.voted_for, (
            f"{node_id} voted for both {first_vote} and {node.voted_for} in term {node.current_term}"
        )

    def check_log_terms(self, node_id, node):
        terms = [node.log.snapshot_term] + [entry.term for entry in entries_of(node)]
        assert terms == sorted(terms), f"{node_id} has log terms out of order: {terms}"
        assert (
            node.log.last_term <= node.current_term
        ), f"{node_id} is in term {node.current_term} but holds an entry of term {node.log.last_term}"

    def check_leader_only_appends(self, node_id, node):
        if node.role != Role.LEADER:
            return
        first, now = node.log.snapshot_index + 1, entries_of(node)
        before_first, before = self.log_of_leader.get((node_id, node.current_term), (first, []))
        kept = before[first - before_first :]
        assert now[: len(kept)] == kept, (
            f"leader {node_id} changed its own log in term {node.current_term}: from index {first}, {kept} became {now}"
        )
        self.log_of_leader[(node_id, node.current_term)] = (first, now)

    def check_logs_match(self):
        logs = {
            node_id: (node.log.snapshot_index + 1, entries_of(node))
            for node_id, node in self.nodes.items()
            if node_id not in self.failed
        }
        node_ids = list(logs)
        for position, first in enumerate(node_ids):
            for second in node_ids[position + 1 :]:
                self.check_two_logs_match(first, logs[first], second, logs[second])

    def check_two_logs_match(self, first, first_log, second, second_log):
        (first_start, first_entries), (second_start, second_entries) = first_log, second_log
        lowest = max(first_start, second_start)
        highest = min(first_start + len(first_entries), second_start + len(second_entries)) - 1
        for index in range(highest, lowest - 1, -1):
            if first_entries[index - first_start].term == second_entries[index - second_start].term:
                first_part = first_entries[lowest - first_start : index - first_start + 1]
                second_part = second_entries[lowest - second_start : index - second_start + 1]
                assert first_part == second_part, (
                    f"{first} and {second} agree on the term at index {index} "
                    f"but differ before it: {first_part} and {second_part}"
                )
                return

    def check_committed_entries_never_change(self, node_id, node):
        commit = node.commit_index
        assert commit >= self.commit_seen[node_id], (
            f"{node_id} moved its commit point back from {self.commit_seen[node_id]} to {commit}"
        )
        assert commit <= node.log.last_index, (
            f"{node_id} committed index {commit} but its log ends at {node.log.last_index}"
        )
        full_check = self.steps % FULL_COMMIT_CHECK_EVERY == 0
        first = 1 if full_check else max(self.commit_seen[node_id], 1)
        first = max(first, node.log.snapshot_index + 1)
        for index in range(first, commit + 1):
            entry = node.log.entry_at(index)
            agreed = self.committed.setdefault(index, entry)
            assert agreed == entry, (
                f"index {index} was committed as {agreed} but {node_id} holds {entry} there"
            )
        self.commit_seen[node_id] = commit
        self.highest_commit[node_id] = max(self.highest_commit[node_id], commit)

    def check_stores_agree(self, node_id, node):
        store = self.stores[node_id]
        applied = store.last_applied
        assert applied <= self.highest_commit[node_id], (
            f"{node_id} applied index {applied} but has only committed {self.highest_commit[node_id]}"
        )
        assert applied >= self.applied_seen[node_id], (
            f"{node_id} went back from applied index {self.applied_seen[node_id]} to {applied}"
        )
        if applied == self.applied_seen[node_id]:
            return
        self.applied_seen[node_id] = applied
        data = store.snapshot()
        agreed = self.data_after.setdefault(applied, data)
        assert agreed == data, (
            f"after applying index {applied}, {node_id} holds {data} but another node held {agreed}"
        )

    def check_known_leader(self, node_id, node):
        if node.leader_id is None:
            return
        first_leader = self.leader_of_term.setdefault(node.current_term, node.leader_id)
        assert first_leader == node.leader_id, (
            f"{node_id} names {node.leader_id} as leader of term {node.current_term}, "
            f"but that term's leader is {first_leader}"
        )
