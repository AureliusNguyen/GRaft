"""A server whose step fails stays up, reports that it needs repair, and never takes part in Raft again until it is restarted."""

import random

import pytest

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntriesResponse, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.persistence.base import SavedState
from graft.raft.persistence.sqlite import SQLitePersistence
from graft.raft.server import RaftServer
from graft.store.in_memory import MemoryStore
from graft.transport.base import Transport
from tests.fakes import FakePersistence

TIMEOUT = 10
HEARTBEAT = 3


class DiskFailure(Exception):
    pass


class CountingTransport(Transport):
    def __init__(self):
        self.arriving = []
        self.sent = []
        self.receive_calls = 0
        self.error = None

    def send_to(self, receiver, message):
        if self.error is not None:
            raise self.error
        self.sent.append(message)

    def receive(self):
        self.receive_calls += 1
        arrived, self.arriving = self.arriving, []
        return arrived


class BreakableStore(MemoryStore):
    def __init__(self):
        super().__init__()
        self.error = None

    def apply(self, index, command):
        if self.error is not None:
            raise self.error
        return super().apply(index, command)

    @property
    def last_applied(self):
        if self.error is not None:
            raise self.error
        return self.applied_count

    @property
    def applied_count(self):
        return MemoryStore.last_applied.fget(self)


def make_server(peers=("b", "c"), persistence=None):
    node = RaftNode(
        Settings(
            node_id="a",
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
        ),
        rng=random.Random(0),
    )
    return RaftServer(node, CountingTransport(), BreakableStore(), persistence or FakePersistence())


def step_until_sent(server):
    for _ in range(3 * TIMEOUT):
        server.transport.sent.clear()
        server.step()
        if server.transport.sent:
            return list(server.transport.sent)
    raise AssertionError("the server never sent anything")


def make_leader(peers=("b", "c")):
    server = make_server(peers)
    if peers:
        step_until_sent(server)
        server.transport.arriving.append(
            RequestVoteResponse(sender=peers[0], receiver="a", term=server.node.current_term, vote_granted=True)
        )
        server.step()
    else:
        for _ in range(3 * TIMEOUT):
            server.step()
    assert server.node.role == Role.LEADER
    server.transport.sent.clear()
    return server


def break_disk(server, message="disk full"):
    server.persistence.error = DiskFailure(message)


def fail_by_election(server):
    break_disk(server)
    for _ in range(3 * TIMEOUT):
        server.step()
    assert server.failure is not None
    return server


def vote_request(sender, term):
    from graft.raft.messages import RequestVote

    return RequestVote(sender=sender, receiver="a", term=term, last_log_index=0, last_log_term=0)


def test_a_new_server_is_healthy():
    server = make_server()
    assert server.failure is None
    assert server.status["health"] == "ok"
    assert server.status["failure"] is None


def test_a_server_stays_healthy_while_its_steps_succeed():
    server = make_leader()
    for _ in range(5 * TIMEOUT):
        server.step()
    assert server.failure is None
    assert (server.status["health"], server.status["failure"]) == ("ok", None)


def test_a_step_that_fails_does_not_raise():
    server = make_server()
    break_disk(server)
    for _ in range(3 * TIMEOUT):
        server.step()


def test_the_failure_names_the_kind_of_error_and_its_message():
    server = make_server()
    break_disk(server, "no space left on device")
    for _ in range(3 * TIMEOUT):
        server.step()
    assert server.failure == "DiskFailure: no space left on device"


def test_the_status_reports_that_repair_is_required_and_why():
    server = fail_by_election(make_server())
    assert server.status["health"] == "repair_required"
    assert server.status["failure"] == server.failure == "DiskFailure: disk full"


def test_the_status_keeps_what_was_known_at_the_last_good_step():
    server = make_server()
    server.transport.arriving.append(vote_request("b", term=3))
    server.step()
    good = dict(server.status)
    assert good["term"] == 3 and good["health"] == "ok"
    fail_by_election(server)
    assert server.status == {**good, "health": "repair_required", "failure": "DiskFailure: disk full"}


def test_a_status_someone_holds_is_not_changed_by_the_failure():
    server = make_server()
    server.step()
    held = server.status
    before = dict(held)
    break_disk(server)
    server.transport.arriving.append(vote_request("b", term=1))
    server.step()
    assert server.failure is not None
    assert held == before
    assert server.status is not held


def test_the_first_failure_is_the_one_that_is_kept():
    server = fail_by_election(make_server())
    server.persistence.error = DiskFailure("something else")
    server.transport.error = KeyError("another problem")
    for _ in range(3 * TIMEOUT):
        server.step()
    assert server.failure == "DiskFailure: disk full"
    assert server.status["failure"] == "DiskFailure: disk full"


def test_a_failed_server_sends_nothing_ever_again():
    server = fail_by_election(make_server())
    server.persistence.error = None
    for _ in range(10 * TIMEOUT):
        server.transport.arriving.append(vote_request("b", term=9))
        server.step()
    assert server.transport.sent == []


def test_a_failed_server_leaves_its_node_alone():
    server = fail_by_election(make_server())
    server.persistence.error = None
    node = server.node
    before = (node.role, node.current_term, node.voted_for, node.log.last_index, node.commit_index)
    for _ in range(10 * TIMEOUT):
        server.transport.arriving.append(vote_request("b", term=9))
        server.step()
    assert (node.role, node.current_term, node.voted_for, node.log.last_index, node.commit_index) == before


def test_a_failed_server_saves_nothing_even_when_the_disk_works_again():
    server = fail_by_election(make_server())
    server.persistence.error = None
    for _ in range(10 * TIMEOUT):
        server.step()
    assert server.persistence.saves == []
    assert server.persistence.load() == SavedState(0, None, ())


def test_a_failed_server_still_empties_its_inbox():
    server = fail_by_election(make_server())
    calls = server.transport.receive_calls
    for _ in range(5):
        server.transport.arriving.append(vote_request("b", term=9))
        server.step()
        assert server.transport.arriving == []
    assert server.transport.receive_calls == calls + 5


def test_a_failed_leader_stops_sending_heartbeats():
    server = make_leader()
    break_disk(server)
    server.submit("x")
    for _ in range(10 * HEARTBEAT):
        server.step()
    assert server.failure == "DiskFailure: disk full"
    assert server.transport.sent == []


def test_commands_waiting_for_an_answer_are_refused_when_the_server_fails():
    server = make_leader()
    waiting = [server.submit(f"cmd{number}") for number in range(3)]
    server.step()
    assert not any(future.done() for future in waiting)
    assert len(server.pending) == 3

    break_disk(server)
    late = server.submit("late")
    server.step()
    for future in waiting + [late]:
        answer = future.result(timeout=0)
        assert answer["ok"] is False and answer["error"] == "repair_required"
    assert server.pending == {}


def test_commands_given_to_a_failed_server_are_refused_and_never_proposed():
    server = fail_by_election(make_server())
    last_index = server.node.log.last_index
    futures = [server.submit(f"cmd{number}") for number in range(250)]
    server.step()
    for future in futures:
        answer = future.result(timeout=0)
        assert answer["ok"] is False and answer["error"] == "repair_required"
    assert server.node.log.last_index == last_index
    assert server.pending == {}


def test_a_command_cancelled_before_a_failed_server_saw_it_stays_cancelled():
    server = fail_by_election(make_server())
    future = server.submit("x")
    assert future.cancel()
    server.step()
    assert future.cancelled()


def test_a_store_that_fails_also_stops_the_server():
    server = make_leader(peers=())
    server.store.error = DiskFailure("store is gone")
    future = server.submit({"op": "set", "key": "x", "value": "1"})
    server.step()
    assert server.failure == "DiskFailure: store is gone"
    assert future.result(timeout=0)["error"] == "repair_required"
    assert server.status["health"] == "repair_required"


def test_the_status_can_be_read_although_the_store_cannot():
    server = make_leader(peers=())
    good = dict(server.status)
    server.store.error = DiskFailure("store is gone")
    for _ in range(5):
        server.step()
    assert server.status == {**good, "health": "repair_required", "failure": "DiskFailure: store is gone"}


def test_a_transport_that_fails_to_send_also_stops_the_server():
    server = make_server()
    server.transport.error = OSError("network is down")
    for _ in range(3 * TIMEOUT):
        server.step()
    assert server.failure == "OSError: network is down"


def test_a_message_the_node_cannot_understand_stops_the_server():
    server = make_server()
    server.transport.arriving.append("not a raft message")
    server.step()
    assert server.failure is not None and server.failure.startswith("TypeError")
    assert server.transport.sent == []


def test_a_request_to_stop_the_program_is_not_swallowed():
    server = make_server()
    server.transport.error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        for _ in range(3 * TIMEOUT):
            server.step()
    assert server.failure is None


def test_a_server_built_on_the_same_file_after_a_failure_is_healthy_again(tmp_path):
    path = tmp_path / "raft.db"
    persistence = SQLitePersistence(path)
    server = make_server(persistence=persistence)
    server.transport.arriving.append(vote_request("b", term=1))
    server.step()
    assert server.persistence.load() == SavedState(1, "b", ())
    persistence.close()
    server.transport.arriving.append(vote_request("c", term=2))
    server.step()
    assert server.failure is not None and "ProgrammingError" in server.failure
    assert len(server.transport.sent) == 1

    reopened = SQLitePersistence(path)
    restarted = make_server(persistence=reopened)
    restarted.node.restore(reopened.load())
    assert restarted.failure is None and restarted.status["health"] == "ok"
    assert (restarted.node.current_term, restarted.node.voted_for) == (1, "b")
    restarted.transport.arriving.append(vote_request("c", term=2))
    restarted.step()
    assert restarted.transport.sent == [RequestVoteResponse(sender="a", receiver="c", term=2, vote_granted=True)]
    reopened.close()
