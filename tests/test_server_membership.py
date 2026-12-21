"""A server adds or removes one member when asked, answers once the change is committed, and never hands a configuration entry to its store."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.server import RaftServer
from graft.store.in_memory import MemoryStore
from graft.transport.base import Transport
from tests.fakes import FakePersistence

TIMEOUT = 10
HEARTBEAT = 3


class DiskFailure(Exception):
    pass


class RecordingTransport(Transport):
    def __init__(self):
        self.arriving = []
        self.sent = []

    def send_to(self, receiver, message):
        self.sent.append(message)

    def receive(self):
        arrived, self.arriving = self.arriving, []
        return arrived


class RecordingStore(MemoryStore):
    def __init__(self):
        super().__init__()
        self.seen = []

    def apply(self, index, command):
        self.seen.append((index, command))
        return super().apply(index, command)


def configuration(*members):
    return {"op": "configuration", "members": list(members)}


def set_command(key, value):
    return {"op": "set", "key": key, "value": value}


def make_server(peers=("b", "c"), non_voters=("d", "e"), persistence=None, **options):
    node = RaftNode(
        Settings(
            node_id="a",
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
            non_voters=list(non_voters),
        ),
        rng=random.Random(0),
    )
    persistence = FakePersistence() if persistence is None else persistence
    node.restore(persistence.load())
    return RaftServer(node, RecordingTransport(), RecordingStore(), persistence, **options)


def deliver(server, *messages):
    server.transport.arriving.extend(messages)
    server.step()


def confirm(server, *peers):
    node = server.node
    deliver(
        server,
        *[
            AppendEntriesResponse(sender=peer, receiver="a", term=node.current_term, success=True, match_index=node.log.last_index)
            for peer in peers
        ],
    )


def lead(server):
    node = server.node
    for _ in range(3 * TIMEOUT):
        server.step()
        if node.role == Role.CANDIDATE and node.peers:
            deliver(server, RequestVoteResponse(sender=node.peers[0], receiver="a", term=node.current_term, vote_granted=True))
        if node.role == Role.LEADER:
            confirm(server, *node.peers)
            assert node.commit_index == node.log.last_index
            return server
    raise AssertionError("the node did not become leader")


def test_the_status_names_the_members():
    server = make_server()
    assert server.status["members"] == ["a", "b", "c"]


def test_a_follower_refuses_to_change_the_members_and_names_the_leader():
    server = make_server()
    deliver(server, AppendEntries(sender="b", receiver="a", term=1, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0))
    adding, removing = server.add_member("d"), server.remove_member("c")
    server.step()
    assert adding.result(timeout=0) == {"ok": False, "error": "not_leader", "leader": "b"}
    assert removing.result(timeout=0) == {"ok": False, "error": "not_leader", "leader": "b"}
    assert server.node.log.last_index == 0


def test_asking_is_safe_from_any_thread_and_changes_nothing_until_the_next_step():
    server = lead(make_server())
    future = server.add_member("d")
    assert not future.done()
    assert server.node.members == ["a", "b", "c"]
    server.step()
    assert server.node.members == ["a", "b", "c", "d"]
    assert not future.done()


def test_adding_a_member_is_answered_once_the_change_is_committed():
    server = lead(make_server())
    future = server.add_member("d")
    server.step()
    assert server.node.log.entry_at(2).command == configuration("a", "b", "c", "d")
    assert server.status["members"] == ["a", "b", "c", "d"]
    confirm(server, "b")
    assert not future.done()
    confirm(server, "c")
    assert future.result(timeout=0) == {"ok": True, "members": ["a", "b", "c", "d"]}
    assert server.failure is None


def test_removing_a_member_is_answered_once_the_change_is_committed():
    server = lead(make_server())
    future = server.remove_member("c")
    server.step()
    assert server.status["members"] == ["a", "b"]
    assert not future.done()
    confirm(server, "b")
    assert future.result(timeout=0) == {"ok": True, "members": ["a", "b"]}


def test_a_configuration_entry_is_saved_before_it_is_sent():
    journal = []
    server = lead(make_server(persistence=FakePersistence(journal=journal)))
    server.transport.sent.clear()
    server.add_member("d")
    server.step()
    assert server.persistence.load().entries[-1] == LogEntry(server.node.current_term, configuration("a", "b", "c", "d"))
    assert any(isinstance(message, AppendEntries) and message.receiver == "d" for message in server.transport.sent)


def test_the_store_never_sees_a_configuration_entry_but_still_moves_past_it():
    server = lead(make_server(peers=("b",)))
    server.submit(set_command("x", 1))
    server.add_member("d")
    after = server.submit(set_command("y", 2))
    server.step()
    confirm(server, "b", "d")
    assert server.failure is None
    assert after.result(timeout=0)["ok"] is True
    assert server.store.seen == [(1, None), (2, set_command("x", 1)), (3, set_command("y", 2)), (4, None)]
    assert server.store.snapshot() == {"x": 1, "y": 2}
    assert server.store.last_applied == 4


def test_adding_a_node_that_is_already_a_member_is_answered_at_once():
    server = lead(make_server())
    future = server.add_member("b")
    server.step()
    assert future.result(timeout=0) == {"ok": True, "members": ["a", "b", "c"]}
    assert server.node.log.last_index == 1


def test_removing_a_node_that_is_not_a_member_is_answered_at_once():
    server = lead(make_server())
    future = server.remove_member("d")
    server.step()
    assert future.result(timeout=0) == {"ok": True, "members": ["a", "b", "c"]}
    assert server.node.log.last_index == 1


def test_a_second_change_is_refused_while_the_first_is_not_committed():
    server = lead(make_server())
    first = server.add_member("d")
    server.step()
    second, same = server.add_member("e"), server.add_member("d")
    server.step()
    for refused in (second, same):
        answer = refused.result(timeout=0)
        assert (answer["ok"], answer["error"], answer["leader"]) == (False, "configuration_refused", "a")
        assert isinstance(answer["reason"], str) and answer["reason"]
    assert server.node.log.last_index == 2
    confirm(server, "b", "c")
    assert first.result(timeout=0)["ok"] is True
    third = server.add_member("e")
    server.step()
    confirm(server, "b", "c")
    assert third.result(timeout=0) == {"ok": True, "members": ["a", "b", "c", "d", "e"]}


def test_two_changes_asked_in_the_same_step_are_taken_one_at_a_time():
    server = lead(make_server())
    first, second = server.add_member("d"), server.add_member("e")
    server.step()
    assert second.result(timeout=0)["error"] == "configuration_refused"
    assert not first.done()
    assert server.node.members == ["a", "b", "c", "d"]


def test_a_node_without_an_address_cannot_be_added():
    server = lead(make_server())
    future = server.add_member("z")
    server.step()
    answer = future.result(timeout=0)
    assert (answer["ok"], answer["error"]) == (False, "configuration_refused")
    assert server.node.log.last_index == 1
    assert server.failure is None


@pytest.mark.parametrize("node_id", ["", None, 5, ["d"]])
def test_a_node_id_that_is_not_filled_text_is_refused_and_harms_nothing(node_id):
    server = lead(make_server())
    future = server.add_member(node_id)
    server.step()
    assert future.result(timeout=0)["ok"] is False
    assert server.failure is None
    assert server.node.members == ["a", "b", "c"]


def test_the_last_member_cannot_be_removed():
    server = lead(make_server(peers=()))
    future = server.remove_member("a")
    server.step()
    assert future.result(timeout=0)["error"] == "configuration_refused"
    assert server.node.members == ["a"]


def test_a_leader_that_removes_itself_answers_and_then_follows():
    server = lead(make_server())
    future = server.remove_member("a")
    server.step()
    assert server.node.role == Role.LEADER
    confirm(server, "b", "c")
    assert future.result(timeout=0) == {"ok": True, "members": ["b", "c"]}
    assert server.status["role"] == "follower"
    assert server.status["members"] == ["b", "c"]
    late = server.add_member("a")
    server.step()
    assert late.result(timeout=0)["error"] == "not_leader"


def test_a_change_that_a_new_leader_replaced_is_answered_as_not_committed():
    server = lead(make_server())
    future = server.add_member("d")
    server.step()
    term = server.node.current_term + 1
    deliver(
        server,
        AppendEntries(sender="b", receiver="a", term=term, prev_log_index=1, prev_log_term=1, entries=(LogEntry(term, None),), leader_commit=1),
    )
    assert future.result(timeout=0) == {"ok": False, "error": "not_committed", "leader": "b"}
    assert server.status["members"] == ["a", "b", "c"]


def test_a_server_in_repair_refuses_to_change_the_members():
    server = lead(make_server())
    waiting = server.add_member("d")
    server.persistence.error = DiskFailure("disk full")
    server.step()
    assert server.failure is not None
    assert waiting.result(timeout=0) == {"ok": False, "error": "repair_required", "leader": None}
    later = server.remove_member("c")
    server.step()
    assert later.result(timeout=0) == {"ok": False, "error": "repair_required", "leader": None}


def test_a_restarted_server_knows_the_members_again():
    server = lead(make_server())
    server.add_member("d")
    server.step()
    confirm(server, "b", "c")
    again = make_server(persistence=server.persistence)
    assert again.status["members"] == ["a", "b", "c", "d"]
    assert again.node.members == ["a", "b", "c", "d"]


def test_a_snapshot_taken_by_the_server_carries_the_members():
    server = lead(make_server(peers=("b",), snapshot_threshold=3))
    server.add_member("d")
    server.step()
    confirm(server, "b", "d")
    server.submit(set_command("x", 1))
    server.step()
    confirm(server, "b", "d")
    assert server.failure is None
    assert server.node.log.snapshot_index == 3
    assert server.persistence.load().snapshot["members"] == ["a", "b", "d"]
    again = make_server(peers=("b",), persistence=server.persistence)
    assert again.status["members"] == ["a", "b", "d"]
    again.step()
    assert again.store.snapshot() == {"x": 1}
