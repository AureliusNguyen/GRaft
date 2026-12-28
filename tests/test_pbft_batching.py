"""The primary puts the requests that wait into one batch, every replica agrees on the whole batch, and each client still gets its own answer."""

import dataclasses

import pytest

from graft.pbft.messages import PrePrepare, Reply, ViewChange
from graft.pbft.replica import Replica
from graft.signing import SignedMessage, digest
from tests.pbft_samples import CLIENT_PUBLIC_KEYS, IDS, KEYS, PUBLIC_KEYS, checkpoint, commit, pre_prepare, prepare, sign, signed_request
from tests.pbft_server_cluster import PbftServerCluster
from tests.test_pbft_server import deliver, make_server, value_of


def write(client, timestamp=1, value=None, key="x"):
    return signed_request({"op": "set", "key": key, "value": client if value is None else value}, timestamp, client)


A, B, C, D = (write(client) for client in ("c0", "c1", "c2", "c3"))


def replica(replica_id="a", **options):
    return Replica(replica_id, KEYS[replica_id], PUBLIC_KEYS, CLIENT_PUBLIC_KEYS, **options)


def proposals(messages):
    return [(signed.message.sequence_number, signed.message.requests) for signed in messages if type(signed.message) is PrePrepare]


def agree(member, requests, sequence_number, view=0):
    others = [replica_id for replica_id in IDS if replica_id != member.replica_id]
    backups = [replica_id for replica_id in others if replica_id != IDS[view % 4]]
    sent = []
    for signed in [prepare(sender, requests, sequence_number, view) for sender in backups] + [commit(sender, requests, sequence_number, view) for sender in others]:
        sent += member.handle(signed)
    return sent


def test_a_primary_with_nothing_in_progress_proposes_a_request_at_once():
    assert proposals(replica().handle_request(A)) == [(1, (A,))]


@pytest.mark.parametrize("window", [1, 2, 3])
def test_requests_wait_while_the_window_is_full_and_go_out_together_in_the_order_they_came(window):
    primary = replica(window=window)
    waiting = [A, B, C, D]
    for number in range(window):
        assert proposals(primary.handle_request(waiting.pop(0))) == [(number + 1, ([A, B, C, D][number],))]
    for each in waiting:
        assert primary.handle_request(each) == []
    sent = agree(primary, (A,), 1)
    assert proposals(sent) == [(window + 1, tuple(waiting))]


def test_the_window_moves_only_when_the_oldest_batch_commits():
    primary = replica(window=2)
    for each in (A, B, C):
        primary.handle_request(each)
    assert proposals(agree(primary, (B,), 2)) == []
    assert primary.commit_index == 0
    assert proposals(agree(primary, (A,), 1)) == [(3, (C,))]
    assert primary.commit_index == 2


def test_a_request_handed_over_again_is_never_proposed_twice():
    primary = replica(window=1)
    for each in (A, B, A, B, A):
        primary.handle_request(each)
    assert proposals(agree(primary, (A,), 1)) == [(2, (B,))]
    assert agree(primary, (B,), 2) != []
    assert primary.handle_request(A) == []
    assert primary.handle_request(B) == []
    assert primary.sequence_number == 2


def test_a_batch_stays_within_the_size_limit_and_the_rest_follows_in_the_next_one():
    text = "t" * 100
    big = [write(client, value=text) for client in ("c1", "c2", "c3")]
    primary = replica(window=1, max_batch_bytes=300)
    for each in [A, *big]:
        primary.handle_request(each)
    assert proposals(agree(primary, (A,), 1)) == [(2, tuple(big[:2]))]
    assert proposals(agree(primary, tuple(big[:2]), 2)) == [(3, (big[2],))]


def test_a_request_larger_than_the_limit_goes_out_alone():
    huge = write("c1", value="t" * 1_000)
    primary = replica(window=1, max_batch_bytes=300)
    for each in (A, huge, C):
        primary.handle_request(each)
    assert proposals(agree(primary, (A,), 1)) == [(2, (huge,))]
    assert proposals(agree(primary, (huge,), 2)) == [(3, (C,))]


def test_a_backup_proposes_nothing():
    backup = replica("b")
    for each in (A, B, C):
        assert backup.handle_request(each) == []
    assert backup.pre_prepares == {}


def test_what_waits_at_the_high_water_mark_goes_out_when_the_checkpoint_is_stable():
    primary = replica(window=5, log_size=2)
    for each in (A, B, C, D):
        primary.handle_request(each)
    agree(primary, (A,), 1)
    assert agree(primary, (B,), 2) != []
    assert primary.sequence_number == 2
    sent = [message for sender in ("b", "c", "d") for message in primary.handle(checkpoint(sender, 2))]
    assert proposals(sent) == [(3, (C, D))]


def test_a_backup_agrees_to_a_batch_as_a_whole():
    backup = replica("b")
    assert backup.handle(pre_prepare((A, B, C))) == [prepare("b", (A, B, C))]


def bad_batches():
    changed = SignedMessage(dataclasses.replace(B.message, operation={"op": "delete", "key": "x"}), B.signature)
    return {
        "one request was changed": sign(PrePrepare("a", 0, 1, digest((A, changed)), (A, changed))),
        "the digest is of another order": sign(PrePrepare("a", 0, 1, digest((B, A)), (A, B))),
        "the digest leaves a request out": sign(PrePrepare("a", 0, 1, digest((A,)), (A, B))),
    }


@pytest.mark.parametrize("reason", bad_batches())
def test_a_backup_refuses_a_whole_batch_when(reason):
    backup = replica("b")
    assert backup.handle(bad_batches()[reason]) == []
    assert backup.pre_prepares == {}


def test_the_next_primary_proposes_a_prepared_batch_again_and_then_what_still_waits():
    backup = replica("b", window=2)
    for each in (A, B, C, D):
        backup.handle_request(each)
    backup.handle(pre_prepare((A, B)))
    backup.handle(prepare("c", (A, B)))
    sent = [message for sender in ("c", "d") for message in backup.handle(sign(ViewChange(sender, 1, (), ())))]
    assert backup.view == 1
    assert backup.requests_at(1) == (A, B)
    assert proposals(sent) == [(2, (C, D))]


def agreed(requests, sequence_number=1):
    return [pre_prepare(requests, sequence_number)] + [prepare(sender, requests, sequence_number) for sender in ("c", "d")] + [commit(sender, requests, sequence_number) for sender in ("a", "c", "d")]


def test_a_batch_is_executed_in_order_under_one_number_and_every_client_gets_its_own_answer():
    server = make_server("b")
    futures = [server.submit(each) for each in (A, B, C)]
    server.step()
    deliver(server, agreed((A, B, C)))
    assert server.store.last_applied == 1
    assert value_of(server) == "c2"
    for client, future in zip(("c0", "c1", "c2"), futures):
        assert future.result(timeout=0).message == Reply(sender="b", view=0, timestamp=1, client=client, result={"ok": True, "value": client})


def test_repeats_inside_a_batch_and_requests_already_executed_are_skipped():
    later = write("c1", timestamp=2, value="later")
    server = make_server("b")
    deliver(server, agreed((A, A, B, later, B)))
    assert value_of(server) == "later"
    assert server.latest_replies["c1"] == (2, {"ok": True, "value": "later"})
    deliver(server, agreed((A, B, C), 2))
    assert server.store.last_applied == 2
    assert value_of(server) == "c2"
    assert server.latest_replies["c1"] == (2, {"ok": True, "value": "later"})


def test_an_empty_batch_takes_a_number_and_changes_nothing():
    server = make_server("b")
    deliver(server, agreed((A,)))
    deliver(server, agreed((), 2))
    assert server.store.last_applied == 2
    assert value_of(server) == "c0"


@pytest.mark.parametrize("seed", range(4))
def test_clients_that_ask_at_the_same_time_share_batches(seed):
    cluster = PbftServerCluster("abcd", seed)
    cluster.ask_everyone([{"op": "set", "key": f"k{number}", "value": number} for number in range(40)])
    assert cluster.run_until(cluster.all_answered)
    sizes = [len(commands) for commands in cluster.executed.values()]
    assert sum(sizes) == 40
    assert max(sizes) > 1
    assert len(sizes) < 40
    assert set(cluster.views().values()) == {0}


def test_a_small_request_does_not_overtake_a_large_one_that_no_longer_fits():
    large = write("c2", value="t" * 200)
    primary = replica(window=1, max_batch_bytes=300)
    for each in (A, write("c1", value="t" * 100), large, D):
        primary.handle_request(each)
    [(number, requests)] = proposals(agree(primary, (A,), 1))
    assert [signed.message.client for signed in requests] == ["c1"]
    assert proposals(agree(primary, requests, 2)) == [(3, (large, D))]


def test_a_primary_whose_own_checkpoint_comes_last_proposes_what_waited_for_it():
    primary = replica(window=5, log_size=1)
    for each in (A, B):
        primary.handle_request(each)
    agree(primary, (A,), 1)
    for sender in ("b", "c"):
        primary.handle(checkpoint(sender, 1))
    assert proposals(primary.take_checkpoint(1, checkpoint("b", 1).message.digest)) == [(2, (B,))]
