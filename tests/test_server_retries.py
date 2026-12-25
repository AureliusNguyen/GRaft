"""A retry of a request joins the first try: it adds nothing to the log and gets the same answer."""

import pytest

from graft.raft.log import LogEntry
from graft.raft.node import Role
from tests.test_server_requests import confirm, from_new_leader, make_leader_server, make_server

DONE = {"ok": True, "value": 1}


def write(request_id="r1", value=1, key="x"):
    return {"op": "set", "key": key, "value": value, "request_id": request_id}


def commit_everything(server):
    for peer in ("b", "c"):
        confirm(server, peer, server.node.log.last_index)
    server.step()


@pytest.fixture
def server():
    return make_leader_server()


def test_a_retry_adds_nothing_to_the_log_and_both_tries_get_the_answer(server):
    first = server.submit(write())
    server.step()
    index = server.node.log.last_index
    retries = [server.submit(write()) for _ in range(3)]
    server.step()
    assert server.node.log.last_index == index
    assert not any(retry.done() for retry in retries)
    commit_everything(server)
    assert [future.result(timeout=0) for future in [first, *retries]] == [DONE] * 4


def test_two_tries_that_arrive_in_the_same_step_are_one_entry(server):
    before = server.node.log.last_index
    tries = [server.submit(write()), server.submit(write())]
    server.step()
    assert server.node.log.last_index == before + 1
    commit_everything(server)
    assert [future.result(timeout=0) for future in tries] == [DONE] * 2


def test_a_retry_after_the_answer_is_answered_at_once_from_what_was_applied(server):
    server.submit(write())
    server.step()
    commit_everything(server)
    server.submit(write("r2", 2))
    server.step()
    commit_everything(server)
    index = server.node.log.last_index
    retry = server.submit(write())
    server.step()
    assert retry.result(timeout=0) == DONE
    assert server.node.log.last_index == index
    assert server.store.snapshot() == {"x": 2}


def test_different_requests_are_different_entries_even_with_the_same_command(server):
    before = server.node.log.last_index
    server.submit(write("r1"))
    server.submit(write("r2"))
    server.step()
    assert server.node.log.last_index == before + 2


@pytest.mark.parametrize("command", [
    {"op": "set", "key": "x", "value": 1},
    {"op": "set", "key": "x", "value": 1, "request_id": None},
    {"op": "set", "key": "x", "value": 1, "request_id": ["r1"]},
    "not a dictionary",
])
def test_commands_without_a_usable_request_id_are_never_joined(server, command):
    before = server.node.log.last_index
    tries = [server.submit(command), server.submit(command)]
    server.step()
    assert server.node.log.last_index == before + 2
    commit_everything(server)
    assert all(future.done() for future in tries)
    assert server.failure is None


def test_a_retry_joins_a_first_try_whose_client_stopped_waiting(server):
    first = server.submit(write())
    server.step()
    first.cancel()
    retry = server.submit(write())
    server.step()
    commit_everything(server)
    assert retry.result(timeout=0) == DONE


def test_a_try_cancelled_before_it_was_proposed_is_not_joined(server):
    first = server.submit(write())
    first.cancel()
    before = server.node.log.last_index
    retry = server.submit(write())
    server.step()
    assert server.node.log.last_index == before + 1
    commit_everything(server)
    assert retry.result(timeout=0) == DONE


def test_a_retry_cancelled_before_it_is_read_changes_nothing(server):
    first = server.submit(write())
    server.step()
    server.submit(write()).cancel()
    commit_everything(server)
    assert first.result(timeout=0) == DONE
    assert server.failure is None


def test_a_follower_sends_a_retry_to_the_leader_although_it_knows_the_result(server):
    server.submit(write())
    server.step()
    commit_everything(server)
    server.node.role = Role.FOLLOWER
    retry = server.submit(write())
    server.step()
    assert retry.result(timeout=0)["error"] == "not_leader"


def test_when_the_entry_is_lost_every_try_hears_it_and_the_next_retry_starts_again(server):
    first = server.submit(write())
    server.step()
    retry = server.submit(write())
    server.step()
    index = server.node.log.last_index
    term = server.node.current_term
    from_new_leader(server, term + 1, index - 1, server.node.log.term_at(index - 1), (LogEntry(term + 1, None),))
    server.step()
    assert [future.result(timeout=0)["error"] for future in (first, retry)] == ["not_committed"] * 2
    assert server.in_progress == {}


def test_when_the_server_fails_every_try_hears_it(server):
    tries = [server.submit(write()), server.submit(write())]
    server.step()
    server.fail(RuntimeError("the disk is gone"))
    assert [future.result(timeout=0)["error"] for future in tries] == ["repair_required"] * 2


def test_finished_requests_are_not_remembered_as_in_progress(server):
    for number in range(5):
        server.submit(write(f"r{number}"))
    server.step()
    assert len(server.in_progress) == 5
    commit_everything(server)
    assert server.in_progress == {}


def test_a_node_alone_answers_a_request_and_its_retry():
    server = make_server(peers=())
    while server.node.role != Role.LEADER:
        server.step()
    tries = [server.submit(write()), server.submit(write())]
    server.step()
    server.step()
    assert [future.result(timeout=0) for future in tries] == [DONE] * 2
