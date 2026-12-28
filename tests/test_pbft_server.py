"""A PBFT server passes messages between its replica and transport, executes committed requests in order and once, answers clients with signed replies, and takes checkpoints of its state."""

from concurrent.futures import Future

import pytest

from graft.raft.messages import RequestVote
from graft.pbft.messages import Checkpoint, PrePrepare, Prepare, Reply, Request, ViewChange
from graft.pbft.replica import LOG_SIZE, Replica
from graft.pbft.server import CHECKPOINT_INTERVAL, MAX_REQUESTS_PER_STEP, PbftServer
from graft.signing import SignedMessage, Signer, Verifier, generate_private_key, public_key_of
from graft.store.in_memory import MemoryStore
from graft.transport.base import Transport
from tests.pbft_fakes import FakePbftPersistence
from tests.pbft_samples import CLIENT_KEYS, CLIENT_PUBLIC_KEYS, IDS, KEYS, NOTHING, PUBLIC_KEYS, checkpoint, commit, pre_prepare, prepare, signed_request

NEVER = 10_000
FIRST = signed_request({"op": "set", "key": "x", "value": 1}, 5, "c1")
SECOND = signed_request({"op": "set", "key": "x", "value": 2}, 6, "c1")
EARLIER = signed_request({"op": "set", "key": "x", "value": 0}, 4, "c1")
SAME_TIME = signed_request({"op": "delete", "key": "x"}, 5, "c1")
ELSEWHERE = signed_request({"op": "set", "key": "y", "value": 7}, 1, "c2")
READ = signed_request({"op": "get", "key": "x"}, 7, "c1")
BY_ANOTHER = signed_request({"op": "set", "key": "x", "value": 9}, 1, "c2")
NONSENSE = signed_request({"op": "nonsense", "key": "x"}, 2, "c3")


class FakeTransport(Transport):
    def __init__(self):
        self.sent = []
        self.arriving = []

    def send_to(self, receiver, message):
        self.sent.append((receiver, message))

    def receive(self):
        arrived, self.arriving = self.arriving, []
        return arrived

    def take_sent(self):
        sent, self.sent = self.sent, []
        return sent


def make_server(replica_id="b", timeout=NEVER, resend_interval=NEVER, log_size=LOG_SIZE, **options):
    replica = Replica(
        replica_id, KEYS[replica_id], PUBLIC_KEYS, CLIENT_PUBLIC_KEYS, log_size=log_size, view_change_timeout=timeout, resend_interval=resend_interval
    )
    return PbftServer(replica, FakeTransport(), MemoryStore(), FakePbftPersistence(), **options)


def committing(request, sequence_number):
    return [pre_prepare(request, sequence_number)] + [
        kind(sender, request, sequence_number) for kind in (prepare, commit) for sender in IDS if not (kind is prepare and sender == "a")
    ]


def deliver(server, messages):
    server.transport.arriving += list(messages)
    server.step()


def commit_all(server, requests):
    for sequence_number, request in enumerate(requests, start=server.replica.commit_index + 1):
        deliver(server, committing(request, sequence_number))


def value_of(server, key="x"):
    return server.store.query({"op": "get", "key": key})["value"]


def kinds_sent(server):
    return [(receiver, type(signed.message)) for receiver, signed in server.transport.sent]


def test_the_default_checkpoint_interval_is_the_one_of_the_paper_and_fits_twice_in_the_log():
    assert CHECKPOINT_INTERVAL == 100
    assert LOG_SIZE == 2 * CHECKPOINT_INTERVAL


@pytest.mark.parametrize("interval", [0, -1, 5, 100])
def test_a_checkpoint_interval_that_does_not_fit_in_the_log_is_refused(interval):
    with pytest.raises(ValueError):
        make_server(log_size=4, checkpoint_interval=interval)


@pytest.mark.parametrize("interval", [1, 2, 4])
def test_a_checkpoint_interval_up_to_the_size_of_the_log_is_fine(interval):
    assert make_server(log_size=4, checkpoint_interval=interval).checkpoint_interval == interval


def test_a_new_server_has_executed_nothing():
    server = make_server()
    server.step()
    assert server.store.last_applied == 0
    assert server.transport.sent == []


def test_a_committed_request_is_executed_on_the_store():
    server = make_server()
    commit_all(server, [FIRST])
    assert server.store.last_applied == 1
    assert value_of(server) == 1


def test_a_request_that_is_only_prepared_is_not_executed():
    server = make_server()
    deliver(server, [pre_prepare(FIRST), prepare("c", FIRST), prepare("d", FIRST), commit("a", FIRST)])
    assert server.replica.prepared(1)
    assert server.store.last_applied == 0
    assert value_of(server) is None


def test_requests_are_executed_in_the_order_of_their_sequence_numbers():
    server = make_server()
    deliver(server, committing(BY_ANOTHER, 2))
    assert server.store.last_applied == 0
    deliver(server, committing(FIRST, 1))
    assert server.store.last_applied == 2
    assert value_of(server) == 9


def test_many_requests_that_commit_in_one_step_are_all_executed_in_that_step():
    server = make_server()
    deliver(server, committing(ELSEWHERE, 3) + committing(SECOND, 2) + committing(FIRST, 1))
    assert server.store.last_applied == 3
    assert (value_of(server, "x"), value_of(server, "y")) == (2, 7)


def test_the_null_request_takes_its_place_in_the_store_and_changes_nothing():
    server = make_server()
    commit_all(server, [FIRST, NOTHING, ELSEWHERE])
    assert server.store.last_applied == 3
    assert server.store.snapshot() == {"x": 1, "y": 7}
    assert set(server.latest_replies) == {"c1", "c2"}


def test_a_request_committed_twice_is_executed_once():
    server = make_server()
    commit_all(server, [FIRST, SECOND, FIRST])
    assert server.store.last_applied == 3
    assert value_of(server) == 2


def test_a_request_older_than_one_already_executed_for_its_client_is_skipped():
    server = make_server()
    commit_all(server, [SECOND, EARLIER, FIRST])
    assert server.store.last_applied == 3
    assert value_of(server) == 2


def test_another_request_with_the_timestamp_of_an_executed_one_is_skipped():
    server = make_server()
    commit_all(server, [FIRST, SAME_TIME])
    assert server.store.last_applied == 2
    assert value_of(server) == 1


def test_the_timestamps_of_one_client_do_not_hide_the_requests_of_another():
    server = make_server()
    commit_all(server, [SECOND, ELSEWHERE])
    assert value_of(server, "y") == 7


def test_a_newer_request_is_executed_after_a_skipped_one():
    server = make_server()
    commit_all(server, [FIRST, FIRST, SECOND])
    assert value_of(server) == 2


def test_the_server_multicasts_what_its_replica_answers_to_every_other_replica():
    server = make_server()
    deliver(server, [pre_prepare(FIRST)])
    assert sorted(kinds_sent(server)) == [("a", Prepare), ("c", Prepare), ("d", Prepare)]
    assert len({signed for _, signed in server.transport.sent}) == 1


def test_the_server_ticks_its_replica_once_every_step():
    server = make_server(timeout=5)
    server.submit(FIRST)
    server.step()
    server.transport.take_sent()
    for _ in range(3):
        server.step()
    assert server.transport.sent == []
    server.step()
    assert sorted(kinds_sent(server)) == [("a", ViewChange), ("c", ViewChange), ("d", ViewChange)]


@pytest.mark.parametrize(
    "junk",
    [
        None,
        "text",
        5,
        FIRST.message,
        RequestVote(sender="a", receiver="b", term=1, last_log_index=0, last_log_term=0),
        SignedMessage(None, b""),
        SignedMessage(FIRST.message, b""),
        SignedMessage(pre_prepare(FIRST).message, b"\x00" * 64),
    ],
)
def test_junk_from_the_transport_is_ignored_without_an_error(junk):
    server = make_server()
    deliver(server, [junk] + committing(FIRST, 1))
    assert server.replica.waiting_for == {}
    assert server.store.last_applied == 1


def test_submit_returns_a_future_that_is_not_done_before_the_server_steps():
    server = make_server()
    future = server.submit(FIRST)
    assert isinstance(future, Future)
    assert not future.done()
    assert server.transport.sent == []


def test_the_primary_proposes_a_submitted_request():
    server = make_server("a")
    future = server.submit(FIRST)
    server.step()
    assert sorted(kinds_sent(server)) == [("b", PrePrepare), ("c", PrePrepare), ("d", PrePrepare)]
    assert server.transport.sent[0][1].message.requests == (FIRST,)
    assert not future.done()


def test_a_backup_waits_for_a_request_and_relays_it_to_the_primary_only_when_the_client_asks_again():
    server = make_server("c")
    server.submit(FIRST)
    server.step()
    assert server.transport.sent == []
    assert server.replica.waiting_for == {"c1": FIRST}
    future = server.submit(FIRST)
    server.step()
    assert server.transport.sent == [("a", FIRST)]
    assert server.replica.waiting_for == {"c1": FIRST}
    assert not future.done()


def test_a_backup_relays_to_the_primary_of_the_view_it_is_in():
    server = make_server("c")
    server.replica.start_view_change()
    server.submit(FIRST)
    server.submit(FIRST)
    server.step()
    assert ("b", FIRST) in server.transport.sent
    assert ("a", FIRST) not in server.transport.sent


def test_the_primary_proposes_a_request_that_a_backup_relayed():
    server = make_server("a")
    deliver(server, [FIRST])
    assert sorted(kinds_sent(server)) == [("b", PrePrepare), ("c", PrePrepare), ("d", PrePrepare)]


def test_a_backup_waits_for_a_request_that_another_replica_passed_on_and_does_not_pass_it_on_again():
    server = make_server("c")
    deliver(server, [FIRST])
    assert server.replica.waiting_for == {"c1": FIRST}
    assert server.transport.sent == []
    assert server.pending == []


def forged():
    return SignedMessage(FIRST.message, SECOND.signature)


def from_a_stranger():
    return Signer("c9", generate_private_key()).sign(Request(operation={"op": "get", "key": "x"}, timestamp=1, client="c9"))


@pytest.mark.parametrize("make", [forged, from_a_stranger, lambda: None, lambda: "text", lambda: FIRST.message, lambda: pre_prepare(FIRST), lambda: SignedMessage(None, b"")])
def test_a_submitted_thing_that_no_known_client_signed_gets_no_reply_and_goes_nowhere(make):
    for replica_id in ("a", "c"):
        server = make_server(replica_id)
        future = server.submit(make())
        server.step()
        assert future.done() and future.result() is None
        assert server.transport.sent == []
        assert server.pending == []
        assert server.replica.waiting_for == {}


def test_a_forged_request_from_the_transport_goes_nowhere():
    server = make_server("a")
    deliver(server, [forged(), from_a_stranger()])
    assert server.transport.sent == []


def test_the_client_gets_a_signed_reply_once_its_request_was_executed():
    server = make_server()
    future = server.submit(FIRST)
    server.step()
    assert not future.done()
    deliver(server, committing(FIRST, 1))
    signed = future.result(timeout=0)
    assert signed.message == Reply(sender="b", view=0, timestamp=5, client="c1", result={"ok": True, "value": 1})
    assert Verifier(PUBLIC_KEYS).verify(signed)
    assert server.pending == []


def test_the_reply_waits_for_the_execution_and_not_only_for_the_commit():
    server = make_server()
    future = server.submit(SECOND)
    server.step()
    deliver(server, committing(SECOND, 2))
    assert not future.done()
    deliver(server, committing(ELSEWHERE, 1))
    assert future.result(timeout=0).message.result == {"ok": True, "value": 2}


def test_the_request_of_another_client_does_not_answer_this_one():
    server = make_server()
    future = server.submit(FIRST)
    commit_all(server, [ELSEWHERE])
    assert not future.done()
    assert len(server.pending) == 1


def test_a_read_goes_through_the_log_and_its_reply_carries_the_value():
    server = make_server()
    future = server.submit(READ)
    commit_all(server, [FIRST, READ])
    assert future.result(timeout=0).message.result == {"ok": True, "value": 1}


def test_an_operation_the_store_refuses_is_still_answered_and_counted_as_executed():
    server = make_server()
    future = server.submit(NONSENSE)
    commit_all(server, [NONSENSE, NONSENSE])
    reply = future.result(timeout=0).message
    assert reply.result["ok"] is False
    assert server.store.last_applied == 2
    assert server.latest_replies["c3"][0] == 2


def test_a_request_asked_again_after_it_was_executed_gets_the_same_reply_without_any_new_work():
    server = make_server("c")
    commit_all(server, [FIRST])
    server.transport.take_sent()
    future = server.submit(FIRST)
    server.step()
    assert future.result(timeout=0).message == Reply(sender="c", view=0, timestamp=5, client="c1", result={"ok": True, "value": 1})
    assert server.transport.sent == []
    assert server.replica.waiting_for == {}
    assert server.store.last_applied == 1


def test_the_reply_carries_the_view_the_replica_is_in_when_it_signs():
    server = make_server()
    commit_all(server, [FIRST])
    server.replica.start_view_change()
    future = server.submit(FIRST)
    server.step()
    assert future.result(timeout=0).message.view == 1
    assert Verifier(PUBLIC_KEYS).verify(future.result())


def test_the_reply_to_the_latest_request_holds_its_own_result_after_other_clients_were_served():
    server = make_server()
    commit_all(server, [FIRST, ELSEWHERE])
    first, elsewhere = server.submit(FIRST), server.submit(ELSEWHERE)
    server.step()
    assert first.result(timeout=0).message.result == {"ok": True, "value": 1}
    assert elsewhere.result(timeout=0).message == Reply(sender="b", view=0, timestamp=1, client="c2", result={"ok": True, "value": 7})


def test_a_request_older_than_the_last_executed_one_of_its_client_gets_no_reply():
    server = make_server("c")
    commit_all(server, [SECOND])
    server.transport.take_sent()
    future = server.submit(FIRST)
    server.step()
    assert future.done() and future.result() is None
    assert server.transport.sent == []


def test_a_waiting_request_gets_no_reply_once_a_newer_one_of_its_client_was_executed():
    server = make_server()
    older, newer = server.submit(FIRST), server.submit(SECOND)
    commit_all(server, [SECOND])
    assert older.done() and older.result() is None
    assert newer.result(timeout=0).message.result == {"ok": True, "value": 2}
    assert server.pending == []


def test_everyone_who_submitted_the_same_request_gets_the_reply():
    server = make_server()
    futures = [server.submit(FIRST) for _ in range(3)]
    commit_all(server, [FIRST])
    assert [future.result(timeout=0).message.result for future in futures] == [{"ok": True, "value": 1}] * 3


def test_a_request_whose_asker_gave_up_is_forgotten():
    server = make_server()
    gone, staying = server.submit(FIRST), server.submit(ELSEWHERE)
    server.step()
    assert len(server.pending) == 2
    assert gone.cancel()
    server.step()
    assert len(server.pending) == 1
    commit_all(server, [FIRST, ELSEWHERE])
    assert gone.cancelled()
    assert staying.result(timeout=0).message.client == "c2"


def test_an_asker_that_gave_up_before_the_server_looked_does_not_break_it():
    server = make_server()
    for request in (FIRST, forged()):
        assert server.submit(request).cancel()
    commit_all(server, [FIRST])
    assert server.pending == []
    assert server.store.last_applied == 1


def test_a_server_takes_a_bounded_number_of_submitted_requests_each_step():
    server = make_server("c")
    futures = [server.submit(signed_request({"op": "get", "key": "x"}, timestamp, "c1")) for timestamp in range(1, MAX_REQUESTS_PER_STEP + 51)]
    server.step()
    assert len(server.pending) == MAX_REQUESTS_PER_STEP
    server.step()
    assert len(server.pending) == len(futures)


def test_a_server_alone_in_its_cluster_executes_and_answers_in_the_step_that_took_the_request():
    key = generate_private_key()
    replica = Replica("a", key, {"a": public_key_of(key)}, CLIENT_PUBLIC_KEYS, view_change_timeout=NEVER, resend_interval=NEVER)
    server = PbftServer(replica, FakeTransport(), MemoryStore(), FakePbftPersistence())
    future = server.submit(FIRST)
    server.step()
    assert future.result(timeout=0).message.result == {"ok": True, "value": 1}
    assert server.transport.sent == []


def checkpoints_sent(server):
    return [signed.message for receiver, signed in server.transport.sent if receiver == "a" and isinstance(signed.message, Checkpoint)]


def test_a_checkpoint_is_multicast_each_time_a_whole_interval_was_executed():
    server = make_server(checkpoint_interval=2)
    commit_all(server, [FIRST])
    assert checkpoints_sent(server) == []
    commit_all(server, [ELSEWHERE, SECOND])
    assert [(each.sender, each.sequence_number) for each in checkpoints_sent(server)] == [("b", 2)]
    commit_all(server, [READ])
    assert [each.sequence_number for each in checkpoints_sent(server)] == [2, 4]
    assert sorted(receiver for receiver, signed in server.transport.sent if isinstance(signed.message, Checkpoint)) == ["a", "a", "c", "c", "d", "d"]


def digest_after(requests, replica_id="b", interval=None):
    server = make_server(replica_id, checkpoint_interval=interval or len(requests))
    commit_all(server, requests)
    return checkpoints_sent(server)[-1].digest


def test_two_replicas_with_the_same_history_take_the_same_checkpoint():
    history = [FIRST, ELSEWHERE, NOTHING, SECOND, FIRST, NONSENSE]
    assert digest_after(history, "b") == digest_after(history, "c") == digest_after(history, "d")
    assert len(digest_after(history)) == 64


@pytest.mark.parametrize(
    "other",
    [
        [SECOND, ELSEWHERE],
        [FIRST, NONSENSE],
        [FIRST, BY_ANOTHER],
        [FIRST, NOTHING],
        [FIRST, ELSEWHERE, NOTHING],
    ],
)
def test_replicas_with_different_histories_take_different_checkpoints(other):
    assert digest_after([FIRST, ELSEWHERE]) != digest_after(other)


def test_the_checkpoint_covers_what_was_answered_to_each_client_and_not_only_the_data():
    by_one = signed_request({"op": "set", "key": "x", "value": 1}, 1, "c1")
    by_another = signed_request({"op": "set", "key": "x", "value": 1}, 1, "c2")
    later = signed_request({"op": "set", "key": "x", "value": 1}, 2, "c1")
    assert len({digest_after([by_one]), digest_after([by_another]), digest_after([later])}) == 3


def test_the_checkpoint_is_of_the_state_right_after_its_sequence_number_even_when_more_was_committed():
    ahead = make_server(checkpoint_interval=2)
    deliver(ahead, committing(SECOND, 3) + committing(ELSEWHERE, 2) + committing(FIRST, 1))
    assert ahead.store.last_applied == 3
    assert [each.digest for each in checkpoints_sent(ahead)] == [digest_after([FIRST, ELSEWHERE])]


def test_a_request_is_executed_before_a_checkpoint_that_arrives_in_the_same_step_throws_it_away():
    server = make_server(checkpoint_interval=2)
    theirs = [checkpoint(sender, 2, "their state") for sender in ("a", "c", "d")]
    deliver(server, committing(FIRST, 1) + committing(ELSEWHERE, 2) + theirs)
    assert server.replica.low_watermark == 2
    assert server.store.last_applied == 2
    commit_all(server, [SECOND])
    assert value_of(server) == 2


def test_a_server_that_fell_behind_a_stable_checkpoint_executes_nothing_more_and_keeps_running():
    server = make_server(checkpoint_interval=2)
    commit_all(server, [FIRST])
    future = server.submit(SECOND)
    deliver(server, [checkpoint(sender, 4, "their state") for sender in ("a", "c", "d")])
    assert (server.replica.low_watermark, server.replica.commit_index) == (4, 4)
    deliver(server, committing(SECOND, 5))
    assert server.replica.commit_index == 5
    for _ in range(3):
        server.step()
    assert server.store.last_applied == 1
    assert value_of(server) == 1
    assert not future.done()


def count_saves(server):
    saves = []
    server.persistence.on_save = lambda: saves.append(1)
    return saves


def test_a_server_that_only_heard_something_saves_nothing():
    server = make_server("b")
    deliver(server, [pre_prepare(FIRST, 1)])
    saves = count_saves(server)
    deliver(server, [prepare("c", SECOND, 2)])
    server.step(time_passed=False)
    assert saves == []


def test_a_batch_costs_a_backup_three_saves_for_its_prepare_its_commit_and_the_result():
    server = make_server("b")
    saves = count_saves(server)
    for message in committing(FIRST, 1):
        deliver(server, [message])
    assert server.store.last_applied == 1
    assert len(saves) == 3
    assert server.persistence.saved.committed == {1: (FIRST,)}


def test_a_checkpoint_that_became_stable_is_saved_at_once_though_nothing_is_said():
    server = make_server("b", checkpoint_interval=1)
    commit_all(server, [FIRST])
    state = server.state_digest()
    deliver(server, [checkpoint("a", 1, state)])
    saves = count_saves(server)
    server.transport.take_sent()
    deliver(server, [checkpoint("c", 1, state)])
    assert server.transport.sent == []
    assert server.replica.low_watermark == 1
    assert len(saves) == 1
    assert len(server.persistence.saved.stable_checkpoint) == 3


def test_a_backup_does_not_relay_a_new_request_of_a_client_whose_earlier_one_still_waits():
    server = make_server("c")
    server.submit(FIRST)
    server.submit(SECOND)
    server.step()
    assert server.transport.sent == []
