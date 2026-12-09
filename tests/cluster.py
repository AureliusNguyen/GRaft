"""Runs several Raft nodes in one process on a fake clock and network, with crashes and restarts, checking safety rules after every step."""

import random
from pathlib import Path

from graft.node import RaftNode, Role
from graft.persistence.base import SavedState
from graft.persistence.sqlite import SQLitePersistence
from graft.server import Server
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

    def send(self, message):
        self.inner.send(message)
        self.after_send(message)

    def receive(self):
        return self.inner.receive()


def state_of(node):
    return SavedState(node.current_term, node.voted_for, tuple(node.log.entries_from(1)))


class Cluster:
    def __init__(self, node_ids, seed, drop_rate=0.0, max_delay=1, folder=None):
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
        self.stores = {node_id: MemoryStore() for node_id in node_ids}
        for node_id in node_ids:
            self.build(node_id)
        self.stopped = set()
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
            node_id=node_id,
            peers=[other for other in self.node_ids if other != node_id],
            election_timeout=ELECTION_TIMEOUT,
            heartbeat_interval=HEARTBEAT_INTERVAL,
            rng=random.Random(rng_name),
        )
        persistence = SQLitePersistence(self.raft_file(node_id))
        saved = persistence.load()
        node.restore(saved)
        assert state_of(node) == saved, f"{node_id} was restored as {state_of(node)} from a file holding {saved}"
        transport = WatchedTransport(self.network.transport_for(node_id), lambda message: self.after_send(node_id, message))
        self.nodes[node_id] = node
        self.persistences[node_id] = persistence
        self.servers[node_id] = Server(node, transport, self.stores[node_id], persistence)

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
            self.stores[node_id] = MemoryStore()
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
        unsaved_from = node.log.unsaved_from
        must_hold = held.entries if during_a_send or unsaved_from is None else held.entries[: unsaved_from - 1]
        assert saved.entries[: len(must_hold)] == must_hold and len(saved.entries) <= len(held.entries), (
            f"{node_id} crashed holding {held.entries} but its file holds {saved.entries}"
        )
        for index in range(1, self.highest_commit[node_id] + 1):
            assert index <= len(saved.entries) and saved.entries[index - 1] == self.committed[index], (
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
        logs = {
            node_id: node.log.entries_from(1) for node_id, node in self.nodes.items() if node_id not in self.failed
        }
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
