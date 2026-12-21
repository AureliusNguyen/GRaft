"""A server takes commands from client threads and hands back each result once the command is committed and applied."""

import random
import sys
import threading
from concurrent.futures import Future

from graft.raft.log import LogEntry
from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from graft.raft.server import MAX_PROPOSALS_PER_STEP, RaftServer
from graft.store.in_memory import MemoryStore
from graft.transport.base import Transport
from tests.fakes import FakePersistence

TIMEOUT = 10
HEARTBEAT = 3


class FakeTransport(Transport):
    def __init__(self):
        self.arriving = []
        self.sent = []

    def send_to(self, receiver, message):
        self.sent.append(message)

    def receive(self):
        arrived, self.arriving = self.arriving, []
        return arrived


def set_command(key, value):
    return {"op": "set", "key": key, "value": value}


def get_command(key):
    return {"op": "get", "key": key}


def make_server(peers=("b", "c")):
    node = RaftNode(
        Settings(
            node_id="a",
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
        ),
        rng=random.Random(0),
    )
    return RaftServer(node, FakeTransport(), MemoryStore(), FakePersistence())


def make_leader_server(peers=("b", "c")):
    server = make_server(peers)
    node = server.node
    for _ in range(3 * TIMEOUT):
        if node.role == Role.FOLLOWER:
            node.tick()
    for peer in peers:
        node.handle_request_vote_response(
            RequestVoteResponse(sender=peer, receiver="a", term=node.current_term, vote_granted=True)
        )
    assert node.role == Role.LEADER
    return server


def confirm(server, sender, match_index):
    server.transport.arriving.append(
        AppendEntriesResponse(
            sender=sender,
            receiver="a",
            term=server.node.current_term,
            success=True,
            match_index=match_index,
        )
    )


def from_new_leader(server, term, prev_log_index, prev_log_term, entries=(), leader_commit=0):
    server.transport.arriving.append(
        AppendEntries(
            sender="c",
            receiver="a",
            term=term,
            prev_log_index=prev_log_index,
            prev_log_term=prev_log_term,
            entries=tuple(entries),
            leader_commit=leader_commit,
        )
    )


def test_submit_returns_a_future_that_is_not_done_yet():
    server = make_leader_server()
    future = server.submit(set_command("x", "1"))
    assert isinstance(future, Future)
    assert not future.done()


def test_submit_does_not_touch_the_node_until_the_next_step():
    server = make_leader_server()
    server.submit(set_command("x", "1"))
    assert server.node.log.entries_from(1) == [LogEntry(1, None)]
    server.step()
    assert server.node.log.entries_from(1) == [LogEntry(1, None), LogEntry(1, set_command("x", "1"))]


def test_a_command_is_not_answered_before_it_is_committed():
    server = make_leader_server()
    future = server.submit(set_command("x", "1"))
    for _ in range(3 * HEARTBEAT):
        server.step()
    assert not future.done()
    assert server.store.snapshot() == {}


def test_a_command_is_answered_with_the_store_result_once_committed():
    server = make_leader_server()
    future = server.submit(set_command("x", "1"))
    server.step()
    confirm(server, "b", 2)
    server.step()
    assert future.done()
    assert future.result(timeout=0) == {"ok": True, "value": "1"}
    assert server.store.snapshot() == {"x": "1"}


def test_a_read_goes_through_the_log_and_returns_the_value():
    server = make_leader_server()
    server.submit(set_command("x", "1"))
    read = server.submit(get_command("x"))
    missing = server.submit(get_command("nope"))
    server.step()
    confirm(server, "b", 4)
    server.step()
    assert read.result(timeout=0) == {"ok": True, "value": "1"}
    assert missing.result(timeout=0) == {"ok": True, "value": None}
    assert server.node.log.last_index == 4


def test_a_malformed_command_is_answered_with_the_store_error():
    server = make_leader_server()
    future = server.submit({"op": "explode"})
    server.step()
    confirm(server, "b", 2)
    server.step()
    result = future.result(timeout=0)
    assert result["ok"] is False


def test_commands_are_proposed_in_the_order_they_were_submitted():
    server = make_leader_server()
    futures = [server.submit(set_command("x", number)) for number in range(5)]
    server.step()
    assert server.node.log.entry_at(1) == LogEntry(1, None)
    assert [entry.command["value"] for entry in server.node.log.entries_from(2)] == [0, 1, 2, 3, 4]
    confirm(server, "b", 6)
    server.step()
    assert [future.result(timeout=0)["value"] for future in futures] == [0, 1, 2, 3, 4]
    assert server.store.snapshot() == {"x": 4}


def test_each_command_gets_its_own_result():
    server = make_leader_server()
    first = server.submit(set_command("x", "1"))
    second = server.submit(set_command("y", "2"))
    server.step()
    confirm(server, "b", 2)
    server.step()
    assert first.result(timeout=0) == {"ok": True, "value": "1"}
    assert not second.done()
    confirm(server, "b", 3)
    server.step()
    assert second.result(timeout=0) == {"ok": True, "value": "2"}


def test_a_leader_with_no_peers_answers_in_the_same_step():
    server = make_leader_server(peers=())
    future = server.submit(set_command("x", "1"))
    server.step()
    assert future.result(timeout=0) == {"ok": True, "value": "1"}


def test_a_follower_refuses_and_names_the_leader():
    server = make_server()
    from_new_leader(server, term=1, prev_log_index=0, prev_log_term=0)
    server.step()
    future = server.submit(set_command("x", "1"))
    server.step()
    assert future.result(timeout=0) == {"ok": False, "error": "not_leader", "leader": "c"}
    assert server.node.log.last_index == 0


def test_a_node_that_knows_no_leader_refuses_with_no_name():
    server = make_server()
    future = server.submit(set_command("x", "1"))
    server.step()
    assert future.result(timeout=0) == {"ok": False, "error": "not_leader", "leader": None}


def test_a_command_replaced_by_a_new_leader_is_answered_as_not_committed():
    server = make_leader_server()
    future = server.submit(set_command("x", "mine"))
    server.step()
    from_new_leader(server, term=2, prev_log_index=0, prev_log_term=0,
                    entries=[LogEntry(2, None), LogEntry(2, set_command("y", "theirs"))], leader_commit=2)
    server.step()
    assert future.result(timeout=0) == {"ok": False, "error": "not_committed", "leader": "c"}
    assert server.store.snapshot() == {"y": "theirs"}


def test_a_command_cut_from_the_log_is_answered_as_not_committed():
    server = make_leader_server()
    first = server.submit(set_command("x", "1"))
    second = server.submit(set_command("y", "2"))
    server.step()
    from_new_leader(server, term=2, prev_log_index=0, prev_log_term=0,
                    entries=[LogEntry(2, None), LogEntry(2, set_command("z", "3"))])
    server.step()
    assert first.result(timeout=0)["error"] == "not_committed"
    assert second.result(timeout=0)["error"] == "not_committed"
    assert server.node.log.last_index == 2


def test_a_command_that_survives_a_leader_change_is_still_answered():
    server = make_leader_server()
    future = server.submit(set_command("x", "mine"))
    server.step()
    from_new_leader(server, term=2, prev_log_index=2, prev_log_term=1)
    server.step()
    assert not future.done()
    from_new_leader(server, term=2, prev_log_index=2, prev_log_term=1, leader_commit=2)
    server.step()
    assert future.result(timeout=0) == {"ok": True, "value": "mine"}


def test_stepping_down_alone_does_not_answer_a_pending_command():
    server = make_leader_server()
    future = server.submit(set_command("x", "1"))
    server.step()
    server.transport.arriving.append(
        AppendEntriesResponse(sender="b", receiver="a", term=5, success=False, match_index=0)
    )
    server.step()
    assert server.node.role == Role.FOLLOWER
    assert not future.done()


def test_a_command_submitted_after_stepping_down_is_refused():
    server = make_leader_server()
    server.transport.arriving.append(
        AppendEntriesResponse(sender="b", receiver="a", term=5, success=False, match_index=0)
    )
    server.step()
    future = server.submit(set_command("x", "1"))
    server.step()
    assert future.result(timeout=0) == {"ok": False, "error": "not_leader", "leader": None}


def test_every_future_is_answered_exactly_once():
    server = make_leader_server(peers=())
    futures = [server.submit(set_command(f"key{number}", number)) for number in range(20)]
    for _ in range(5):
        server.step()
    assert all(future.done() for future in futures)
    assert server.store.snapshot() == {f"key{number}": number for number in range(20)}


def test_commands_can_be_submitted_from_many_threads_at_once():
    server = make_leader_server(peers=())
    futures, lock = [], threading.Lock()

    def client(thread_number):
        for number in range(250):
            value = f"value-{thread_number}-{number}"
            future = server.submit(set_command(f"{thread_number}-{number}", value))
            with lock:
                futures.append((future, value))

    threads = [threading.Thread(target=client, args=(number,)) for number in range(8)]
    usual_switch_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for thread in threads:
            thread.start()
        while any(thread.is_alive() for thread in threads):
            server.step()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(usual_switch_interval)
    for _ in range(2000 // MAX_PROPOSALS_PER_STEP + 5):
        server.step()

    assert len(futures) == 2000
    assert all(future.done() for future, _ in futures), "some submitted commands were lost"
    for future, value in futures:
        assert future.result(timeout=0) == {"ok": True, "value": value}
    assert len(server.store.snapshot()) == 2000
    assert server.node.log.last_index == 2001


def test_the_budget_allows_a_reasonable_batch_per_step():
    assert MAX_PROPOSALS_PER_STEP >= 10


def test_a_step_proposes_no_more_commands_than_its_budget():
    server = make_leader_server()
    for number in range(MAX_PROPOSALS_PER_STEP + 3):
        server.submit(set_command("x", number))
    server.step()
    assert server.node.log.last_index == MAX_PROPOSALS_PER_STEP + 1
    server.step()
    assert server.node.log.last_index == MAX_PROPOSALS_PER_STEP + 4
    assert server.node.log.entry_at(1) == LogEntry(1, None)
    values = [entry.command["value"] for entry in server.node.log.entries_from(2)]
    assert values == list(range(MAX_PROPOSALS_PER_STEP + 3))


def test_a_flood_of_commands_does_not_keep_raft_messages_waiting():
    server = make_leader_server()
    for number in range(3 * MAX_PROPOSALS_PER_STEP):
        server.submit(set_command("x", number))
    server.transport.arriving.append(
        AppendEntriesResponse(sender="b", receiver="a", term=5, success=False, match_index=0)
    )
    server.step()
    assert server.node.role == Role.FOLLOWER
    assert server.node.current_term == 5


def test_a_command_cancelled_before_it_was_proposed_is_dropped():
    server = make_leader_server()
    future = server.submit(set_command("x", "1"))
    assert future.cancel() is True
    server.step()
    assert server.node.log.entries_from(1) == [LogEntry(1, None)]
    assert future.cancelled()


def test_cancelling_one_command_leaves_the_others_alone():
    server = make_leader_server(peers=())
    first = server.submit(set_command("x", "1"))
    dropped = server.submit(set_command("y", "2"))
    last = server.submit(set_command("z", "3"))
    dropped.cancel()
    server.step()
    assert first.result(timeout=0) == {"ok": True, "value": "1"}
    assert last.result(timeout=0) == {"ok": True, "value": "3"}
    assert server.store.snapshot() == {"x": "1", "z": "3"}


def test_a_command_cannot_be_cancelled_once_it_was_proposed():
    server = make_leader_server()
    future = server.submit(set_command("x", "1"))
    server.step()
    assert future.cancel() is False
    confirm(server, "b", 2)
    server.step()
    assert future.result(timeout=0) == {"ok": True, "value": "1"}


def test_a_cancelled_command_on_a_follower_causes_no_error():
    server = make_server()
    future = server.submit(set_command("x", "1"))
    future.cancel()
    server.step()
    assert future.cancelled()


def test_a_new_server_already_describes_its_node():
    server = make_server()
    assert server.status == {
        "node_id": "a",
        "role": "follower",
        "term": 0,
        "leader": None,
        "last_index": 0,
        "commit_index": 0,
        "members": ["a", "b", "c"],
        "last_applied": 0,
        "health": "ok",
        "failure": None,
    }


def test_the_status_is_refreshed_by_every_step():
    server = make_leader_server(peers=())
    assert server.status["role"] == "follower"
    server.step()
    assert server.status["role"] == "leader"
    server.submit(set_command("x", "1"))
    server.submit(set_command("y", "2"))
    server.step()
    assert server.status == {
        "node_id": "a",
        "role": "leader",
        "term": 1,
        "leader": "a",
        "last_index": 3,
        "commit_index": 3,
        "members": ["a"],
        "last_applied": 3,
        "health": "ok",
        "failure": None,
    }


def test_the_status_shows_entries_that_are_not_committed_yet():
    server = make_leader_server()
    server.submit(set_command("x", "1"))
    server.step()
    assert (server.status["last_index"], server.status["commit_index"], server.status["last_applied"]) == (2, 0, 0)


def test_a_status_someone_is_reading_is_not_changed_by_later_steps():
    server = make_leader_server(peers=())
    server.step()
    earlier = server.status
    server.submit(set_command("x", "1"))
    server.step()
    assert earlier["last_index"] == 1
    assert server.status["last_index"] == 2
