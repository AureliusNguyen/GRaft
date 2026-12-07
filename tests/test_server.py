"""A server handles arriving messages, ticks its node once per step, and sends whatever the node returns."""

import random

from graft.messages import AppendEntries, AppendEntriesResponse, RequestVote, RequestVoteResponse
from graft.node import RaftNode
from graft.server import Server
from graft.transport.base import Transport


class FakeTransport(Transport):
    def __init__(self, journal, arriving=()):
        self.journal = journal
        self.arriving = list(arriving)
        self.receive_calls = 0

    def send(self, message):
        self.journal.append(("send", message))

    def receive(self):
        self.receive_calls += 1
        arrived, self.arriving = self.arriving, []
        return arrived

    def sent(self):
        return [message for action, message in self.journal if action == "send"]


class FakeNode:
    def __init__(self, journal):
        self.journal = journal

    def handle(self, message):
        self.journal.append(("handle", message))
        return [f"reply to {message} #1", f"reply to {message} #2"]

    def tick(self):
        self.journal.append(("tick", None))
        return ["from tick #1", "from tick #2"]


def make_server(arriving=()):
    journal = []
    transport = FakeTransport(journal, arriving)
    return Server(FakeNode(journal), transport), transport, journal


def test_server_exposes_its_node_and_transport():
    journal = []
    node, transport = FakeNode(journal), FakeTransport(journal)
    server = Server(node, transport)
    assert server.node is node
    assert server.transport is transport


def test_creating_a_server_does_nothing_yet():
    _, transport, journal = make_server(arriving=["m1"])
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
    assert [action for action, _ in journal].count("tick") == 5
    assert [action for action, _ in journal].count("handle") == 1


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


def test_a_real_node_answers_a_vote_request_through_the_server():
    journal = []
    request = RequestVote(sender="b", receiver="a", term=1, last_log_index=0, last_log_term=0)
    transport = FakeTransport(journal, arriving=[request])
    node = RaftNode(
        node_id="a", peers=["b", "c"], election_timeout=10, heartbeat_interval=3, rng=random.Random(0)
    )
    Server(node, transport).step()
    assert transport.sent() == [
        RequestVoteResponse(sender="a", receiver="b", term=1, vote_granted=True)
    ]


def test_a_real_node_runs_for_election_and_leads_through_the_server():
    journal = []
    transport = FakeTransport(journal)
    node = RaftNode(
        node_id="a", peers=["b", "c"], election_timeout=10, heartbeat_interval=3, rng=random.Random(0)
    )
    server = Server(node, transport)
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
    transport.arriving = [AppendEntriesResponse(sender="b", receiver="a", term=1, success=True, match_index=0)]
    server.step()
    assert transport.sent() == []
