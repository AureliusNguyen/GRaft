"""Runs several Raft nodes in one process on a fake clock and network, checking safety rules after every step."""

import random
from pathlib import Path

from graft.node import RaftNode, Role
from graft.persistence.sqlite import SQLitePersistence
from graft.server import Server
from graft.store.in_memory import MemoryStore
from graft.transport.memory import MemoryNetwork

ELECTION_TIMEOUT = 10
HEARTBEAT_INTERVAL = 3
FULL_COMMIT_CHECK_EVERY = 20


class Cluster:
    def __init__(self, node_ids, seed, drop_rate=0.0, max_delay=1, folder=None):
        self.network = MemoryNetwork(random.Random(f"{seed}/network"), drop_rate, max_delay)
        self.nodes = {
            node_id: RaftNode(
                node_id=node_id,
                peers=[other for other in node_ids if other != node_id],
                election_timeout=ELECTION_TIMEOUT,
                heartbeat_interval=HEARTBEAT_INTERVAL,
                rng=random.Random(f"{seed}/{node_id}"),
            )
            for node_id in node_ids
        }
        self.stores = {node_id: MemoryStore() for node_id in node_ids}
        self.folder = folder
        self.persistences = {node_id: SQLitePersistence(self.raft_file(node_id)) for node_id in node_ids}
        self.servers = {
            node_id: Server(
                node, self.network.transport_for(node_id), self.stores[node_id], self.persistences[node_id]
            )
            for node_id, node in self.nodes.items()
        }
        self.stopped = set()
        self.leader_of_term = {}
        self.highest_term_seen = {node_id: 0 for node_id in node_ids}
        self.vote_in_term = {}
        self.log_of_leader = {}
        self.committed = {}
        self.commit_seen = {node_id: 0 for node_id in node_ids}
        self.steps = 0
        self.data_after = {}
        self.applied_seen = {node_id: 0 for node_id in node_ids}

    def raft_file(self, node_id):
        return ":memory:" if self.folder is None else Path(self.folder) / f"{node_id}.db"

    def step(self):
        self.steps += 1
        self.network.advance()
        for node_id, server in self.servers.items():
            if node_id in self.stopped:
                server.transport.receive()
            else:
                server.step()
        self.check_safety()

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
        return {node.node_id: node.log.entries_from(1) for node in self.running_nodes()}

    def logs_agree(self):
        logs = list(self.logs().values())
        return all(log == logs[0] for log in logs)

    def followers_hold_the_leaders_log(self):
        if not self.is_stable():
            return False
        [leader] = self.leaders()
        leader_log = self.nodes[leader].log.entries_from(1)
        return all(log[: len(leader_log)] == leader_log for log in self.logs().values())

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

    def is_stable(self):
        running = self.running_nodes()
        followers = [node for node in running if node.role == Role.FOLLOWER]
        same_term = len({node.current_term for node in running}) == 1

        return (
            len(self.leaders()) == 1
            and len(followers) == len(running) - 1
            and same_term
        )

    def check_safety(self):
        for node_id, node in self.nodes.items():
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
        terms = [entry.term for entry in node.log.entries_from(1)]
        assert terms == sorted(terms), f"{node_id} has log terms out of order: {terms}"
        assert (
            node.log.last_term <= node.current_term
        ), f"{node_id} is in term {node.current_term} but holds an entry of term {node.log.last_term}"

    def check_leader_only_appends(self, node_id, node):
        if node.role != Role.LEADER:
            return
        now = node.log.entries_from(1)
        before = self.log_of_leader.get((node_id, node.current_term), [])
        assert (
            now[: len(before)] == before
        ), f"leader {node_id} changed its own log in term {node.current_term}: {before} became {now}"
        self.log_of_leader[(node_id, node.current_term)] = now

    def check_logs_match(self):
        logs = {node_id: node.log.entries_from(1) for node_id, node in self.nodes.items()}
        node_ids = list(logs)
        for position, first in enumerate(node_ids):
            for second in node_ids[position + 1 :]:
                self.check_two_logs_match(first, logs[first], second, logs[second])

    def check_two_logs_match(self, first, first_log, second, second_log):
        for length in range(min(len(first_log), len(second_log)), 0, -1):
            if first_log[length - 1].term == second_log[length - 1].term:
                assert first_log[:length] == second_log[:length], (
                    f"{first} and {second} agree on the term at index {length} "
                    f"but differ before it: {first_log[:length]} and {second_log[:length]}"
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
        for index in range(first, commit + 1):
            entry = node.log.entry_at(index)
            agreed = self.committed.setdefault(index, entry)
            assert agreed == entry, (
                f"index {index} was committed as {agreed} but {node_id} holds {entry} there"
            )
        self.commit_seen[node_id] = commit

    def check_stores_agree(self, node_id, node):
        store = self.stores[node_id]
        applied = store.last_applied
        assert applied <= node.commit_index, (
            f"{node_id} applied index {applied} but has only committed {node.commit_index}"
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
