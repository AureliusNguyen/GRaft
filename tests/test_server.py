"""A server passes messages between its node and transport each step, then applies committed entries to its store."""

import random

from graft.raft.log import Log, LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVote, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.server import RaftServer
from graft.store.base import Store
from graft.transport.base import Transport
from tests.fakes import FakePersistence


class FakeTransport(Transport):
    def __init__(self, journal, arriving=()):
        self.journal = journal
        self.arriving = list(arriving)
        self.receive_calls = 0

    def send(self, message):
        self.journal.append(("send", message))

    def send_to(self, receiver, message):
        self.send(message)

    def receive(self):
        self.receive_calls += 1
        arrived, self.arriving = self.arriving, []
        return arrived

    def sent(self):
        return [entry[1] for entry in self.journal if entry[0] == "send"]


class FakeNode:
    def __init__(self, journal, commands=(), commit_index=0, commit_on_handle=None):
        self.journal = journal
        self.node_id = "a"
        self.members = ["a", "b", "c"]
        self.role = Role.FOLLOWER
        self.current_term = 0
        self.voted_for = None
        self.leader_id = None
        self.log = Log()
        for command in commands:
            self.log.append(LogEntry(1, command))
        self.log.mark_saved()
        self.commit_index = commit_index
        self.commit_on_handle = commit_on_handle

    def handle(self, message):
        self.journal.append(("handle", message))
        if self.commit_on_handle is not None:
            self.commit_index = self.commit_on_handle
        return [f"reply to {message} #1", f"reply to {message} #2"]

    def tick(self):
        self.journal.append(("tick", None))
        return ["from tick #1", "from tick #2"]

    def replicate(self):
        return []


class FakeStore(Store):
    def __init__(self, journal, already_applied=0):
        self.journal = journal
        self.applied = already_applied

    def apply_all(self, index, commands):
        self.journal += [("apply", index, command) for command in commands]
        self.applied = index
        return [{"ok": True, "value": None} for command in commands]

    @property
    def last_applied(self):
        return self.applied

    def snapshot(self):
        return {}

    def query(self, command):
        return {"ok": True, "value": None}

    def take_snapshot(self):
        return {"applied": self.applied}

    def install_snapshot(self, snapshot):
        self.applied = snapshot["applied"]

    def result_of(self, request_id):
        return None


def make_server(arriving=(), already_applied=0, **node_options):
    journal = []
    transport = FakeTransport(journal, arriving)
    node = FakeNode(journal, **node_options)
    store = FakeStore(journal, already_applied)
    return RaftServer(node, transport, store, FakePersistence()), transport, journal


def applied(journal):
    return [entry[1:] for entry in journal if entry[0] == "apply"]


def test_server_exposes_its_node_transport_store_and_persistence():
    journal = []
    node, transport, store = FakeNode(journal), FakeTransport(journal), FakeStore(journal)
    persistence = FakePersistence()
    server = RaftServer(node, transport, store, persistence)
    assert server.node is node
    assert server.transport is transport
    assert server.store is store
    assert server.persistence is persistence


def test_creating_a_server_does_nothing_yet():
    _, transport, journal = make_server(arriving=["m1"], commands=("a",), commit_index=1)
    assert journal == []
    assert transport.receive_calls == 0


def test_a_step_with_no_arrivals_ticks_once_and_sends_the_result():
    server, _, journal = make_server()
    server.step()
    assert journal == [
        ("tick", None),
        ("send", "from tick #1"),
        ("send", "from tick #2"),
    ]


def test_a_step_handles_each_arrival_and_sends_its_replies_then_ticks():
    server, _, journal = make_server(arriving=["m1", "m2"])
    server.step()
    assert journal == [
        ("handle", "m1"),
        ("send", "reply to m1 #1"),
        ("send", "reply to m1 #2"),
        ("handle", "m2"),
        ("send", "reply to m2 #1"),
        ("send", "reply to m2 #2"),
        ("tick", None),
        ("send", "from tick #1"),
        ("send", "from tick #2"),
    ]


def test_a_step_asks_the_transport_for_arrivals_exactly_once():
    server, transport, _ = make_server(arriving=["m1", "m2", "m3"])
    server.step()
    assert transport.receive_calls == 1


def test_every_step_ticks_exactly_once():
    server, _, journal = make_server(arriving=["m1"])
    for _ in range(5):
        server.step()
    assert [entry[0] for entry in journal].count("tick") == 5
    assert [entry[0] for entry in journal].count("handle") == 1


def test_arrivals_are_handled_in_the_step_they_arrive():
    server, transport, journal = make_server()
    server.step()
    transport.arriving = ["late"]
    server.step()
    assert journal[3:] == [
        ("handle", "late"),
        ("send", "reply to late #1"),
        ("send", "reply to late #2"),
        ("tick", None),
        ("send", "from tick #1"),
        ("send", "from tick #2"),
    ]


def test_nothing_is_applied_while_nothing_is_committed():
    server, _, journal = make_server(commands=("a", "b"), commit_index=0)
    server.step()
    assert applied(journal) == []


def test_committed_entries_are_applied_in_log_order():
    server, _, journal = make_server(commands=("a", "b", "c", "d"), commit_index=3)
    server.step()
    assert applied(journal) == [(1, "a"), (2, "b"), (3, "c")]


def test_entries_past_the_commit_point_are_not_applied():
    server, _, journal = make_server(commands=("a", "b", "c"), commit_index=1)
    server.step()
    assert applied(journal) == [(1, "a")]


def test_entries_already_applied_are_not_applied_again():
    server, _, journal = make_server(commands=("a", "b", "c"), commit_index=3, already_applied=2)
    server.step()
    assert applied(journal) == [(3, "c")]


def test_nothing_is_applied_twice_across_steps():
    server, _, journal = make_server(commands=("a", "b"), commit_index=2)
    for _ in range(4):
        server.step()
    assert applied(journal) == [(1, "a"), (2, "b")]


def test_newly_committed_entries_are_applied_in_later_steps():
    server, _, journal = make_server(commands=("a", "b", "c"), commit_index=1)
    server.step()
    server.node.commit_index = 3
    server.step()
    assert applied(journal) == [(1, "a"), (2, "b"), (3, "c")]


def test_a_store_that_is_ahead_of_the_commit_point_is_left_alone():
    server, _, journal = make_server(commands=("a", "b", "c"), commit_index=1, already_applied=3)
    server.step()
    assert applied(journal) == []


def test_applying_happens_after_handling_and_ticking_in_the_same_step():
    server, _, journal = make_server(arriving=["m1"], commands=("a", "b"), commit_on_handle=2)
    server.step()
    assert [entry[0] for entry in journal] == [
        "handle", "send", "send", "tick", "send", "send", "apply", "apply",
    ]
    assert applied(journal) == [(1, "a"), (2, "b")]


def make_real_server(journal, arriving=()):
    transport = FakeTransport(journal, arriving)
    node = RaftNode(
        Settings(
            node_id="a",
            peers=["b", "c"],
            election_timeout=10,
            heartbeat_interval=3,
        ),
        rng=random.Random(0),
    )
    return RaftServer(node, transport, FakeStore(journal), FakePersistence()), transport


def test_a_real_node_answers_a_vote_request_through_the_server():
    journal = []
    request = RequestVote(sender="b", receiver="a", term=1, last_log_index=0, last_log_term=0)
    server, transport = make_real_server(journal, arriving=[request])
    server.step()
    assert transport.sent() == [
        RequestVoteResponse(sender="a", receiver="b", term=1, vote_granted=True)
    ]


def test_a_real_node_runs_for_election_and_leads_through_the_server():
    journal = []
    server, transport = make_real_server(journal)
    for _ in range(20):
        if not transport.sent():
            server.step()
    assert sorted(message.receiver for message in transport.sent()) == ["b", "c"]
    assert all(isinstance(message, RequestVote) for message in transport.sent())

    journal.clear()
    transport.arriving = [RequestVoteResponse(sender="b", receiver="a", term=1, vote_granted=True)]
    server.step()
    assert sorted(message.receiver for message in transport.sent()) == ["b", "c"]
    assert all(isinstance(message, AppendEntries) for message in transport.sent())

    journal.clear()
    transport.arriving = [
        AppendEntriesResponse(sender="b", receiver="a", term=1, success=True, match_index=1)
    ]
    server.step()
    assert transport.sent() == []


def test_a_real_leader_applies_a_command_once_a_follower_confirms_it():
    journal = []
    server, transport = make_real_server(journal)
    for _ in range(20):
        if not transport.sent():
            server.step()
    transport.arriving = [RequestVoteResponse(sender="b", receiver="a", term=1, vote_granted=True)]
    server.step()
    command = {"op": "set", "key": "x", "value": "1"}
    assert server.node.propose(command) == 2
    server.step()
    assert applied(journal) == []

    transport.arriving = [
        AppendEntriesResponse(sender="b", receiver="a", term=1, success=True, match_index=2)
    ]
    server.step()
    assert applied(journal) == [(1, None), (2, command)]
