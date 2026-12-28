"""A replica saves what it signed before anyone sees it, and after a restart it stands by all of it."""

import pytest

from graft.pbft.messages import Checkpoint, Commit, NewView, PrePrepare, Prepare, Status, ViewChange
from graft.pbft.persistence.sqlite import SQLitePbftPersistence
from graft.pbft.replica import Replica
from graft.pbft.server import PbftServer, digest_of
from graft.store.in_memory import MemoryStore
from tests.pbft_fakes import FakePbftPersistence
from tests.pbft_samples import CLIENT_PUBLIC_KEYS, KEYS, PUBLIC_KEYS, checkpoint, commit, pre_prepare, prepare, sign, signed_request
from tests.pbft_server_cluster import PbftServerCluster
from tests.test_pbft_server import FakeTransport, commit_all, committing, deliver

NEVER = 10_000
FIRST = signed_request({"op": "set", "key": "x", "value": 1}, 1, "c1")
OTHER = signed_request({"op": "set", "key": "x", "value": 2}, 1, "c2")


class Crash(Exception):
    pass


def start(persistence, replica_id="b", timeout=NEVER, resend_interval=NEVER, **options):
    replica = Replica(replica_id, KEYS[replica_id], PUBLIC_KEYS, CLIENT_PUBLIC_KEYS, view_change_timeout=timeout, resend_interval=resend_interval)
    return PbftServer(replica, FakeTransport(), MemoryStore(), persistence, **options)


def sent(server, kind):
    return [signed.message for receiver, signed in server.transport.take_sent() if isinstance(signed.message, kind)]


def requests(count):
    return [signed_request({"op": "set", "key": f"k{number % 3}", "value": number}, number, "c1") for number in range(1, count + 1)]


@pytest.fixture
def disk():
    return FakePbftPersistence()


def test_a_backup_that_accepted_a_proposal_refuses_another_one_after_a_restart(disk):
    deliver(start(disk), [pre_prepare(FIRST, 1)])
    server = start(disk)
    deliver(server, [pre_prepare(OTHER, 1)])
    assert sent(server, Prepare) == []
    assert server.replica.pre_prepares[1].message.requests == (FIRST,)


def test_a_primary_does_not_give_out_a_number_again_after_a_restart(disk):
    server = start(disk, "a")
    server.submit(FIRST)
    server.step()
    assert [message.sequence_number for message in sent(server, PrePrepare)] == [1] * 3
    server = start(disk, "a")
    server.replica.window = 2
    server.submit(OTHER)
    server.step()
    assert [(message.sequence_number, message.requests) for message in sent(server, PrePrepare)] == [(2, (OTHER,))] * 3


def test_a_primary_that_restarts_right_after_a_checkpoint_goes_on_above_it(disk):
    server = start(disk, "a", checkpoint_interval=4)
    for number, request in enumerate(requests(4), start=1):
        server.submit(request)
        server.step()
        deliver(server, [kind(sender, request, number) for kind in (prepare, commit) for sender in ("b", "c", "d")])
    deliver(server, [checkpoint(sender, 4, server.state_digest()) for sender in ("b", "c", "d")])
    assert (disk.saved.pre_prepares, server.replica.low_watermark) == ({}, 4)
    server = start(disk, "a", checkpoint_interval=4)
    server.submit(OTHER)
    server.step()
    assert [message.sequence_number for message in sent(server, PrePrepare)] == [5] * 3


def test_a_replica_that_left_a_view_does_not_go_back_to_it(disk):
    server = start(disk, timeout=5)
    server.submit(FIRST)
    for _ in range(5):
        server.step()
    assert sent(server, ViewChange)
    server = start(disk)
    assert (server.replica.view, server.replica.in_view_change) == (1, True)
    deliver(server, [pre_prepare(FIRST, 1)])
    assert sent(server, Prepare) == []


def test_a_view_change_after_a_restart_still_proves_what_was_prepared(disk):
    server = start(disk, "c")
    deliver(server, [pre_prepare(FIRST, 1), prepare("b", FIRST, 1), prepare("d", FIRST, 1)])
    assert sent(server, Commit)
    server = start(disk, "c")
    [signed] = server.replica.start_view_change()
    [certificate] = signed.message.prepared
    assert certificate.pre_prepare.message.requests == (FIRST,)
    assert len(certificate.prepares) >= 2


def test_a_restarted_replica_can_still_send_its_own_messages_to_those_who_lack_them(disk):
    deliver(start(disk, "c"), [pre_prepare(FIRST, 1), prepare("b", FIRST, 1), prepare("d", FIRST, 1)])
    server = start(disk, "c")
    deliver(server, [sign(Status("d", 0, False, 0, 0))])
    assert {(receiver, type(signed.message)) for receiver, signed in server.transport.take_sent()} == {("d", Prepare), ("d", Commit)}


def test_a_new_primary_can_still_send_its_new_view_after_a_restart(disk):
    server = start(disk, "b")
    deliver(server, [sign(ViewChange(sender, 1, (), ())) for sender in ("c", "d")])
    [announced, *_] = sent(server, NewView)
    server = start(disk, "b")
    assert (server.replica.view, server.replica.in_view_change) == (1, False)
    deliver(server, [sign(Status("d", 0, False, 0, 0))])
    assert sent(server, NewView) == [announced]


def test_a_restarted_replica_can_still_prove_its_stable_checkpoint(disk):
    server = start(disk, checkpoint_interval=4)
    commit_all(server, requests(4))
    deliver(server, [checkpoint(sender, 4, server.state_digest()) for sender in ("a", "c", "d")])
    server = start(disk, checkpoint_interval=4)
    deliver(server, [sign(Status("d", 0, False, 0, 0))])
    assert {message.sender for message in sent(server, Checkpoint)} >= {"a", "c"} and len(server.replica.stable_checkpoint) == 3


def test_committed_requests_are_executed_again_and_the_client_gets_its_old_answer(disk):
    server = start(disk)
    commit_all(server, [FIRST, OTHER])
    before = server.current_state()
    server = start(disk)
    server.step()
    assert server.current_state() == before
    assert server.store.snapshot() == {"x": 2}
    again = server.submit(FIRST)
    server.step()
    assert again.result(timeout=0).message.result == {"ok": True, "value": 1}


def test_a_committed_request_is_neither_awaited_nor_proposed_again(disk):
    commit_all(start(disk, "b"), [FIRST])
    server = start(disk, "b", timeout=3)
    assert server.replica.handle_request(FIRST) == []
    assert server.replica.waiting_for == {}


@pytest.mark.parametrize("count", [4, 6, 8, 11])
def test_a_replica_starts_from_its_stable_checkpoint_and_executes_what_followed(disk, count):
    server = start(disk, checkpoint_interval=4)
    for number, request in enumerate(requests(count), start=1):
        deliver(server, committing(request, number))
        if number % 4 == 0:
            digest = server.state_digest()
            deliver(server, [checkpoint(sender, number, digest) for sender in ("a", "c", "d")])
    before, low = server.current_state(), server.replica.low_watermark
    assert low == count - count % 4
    assert set(disk.saved.committed) == set(range(low + 1, count + 1))
    server = start(disk, checkpoint_interval=4)
    assert (server.replica.low_watermark, server.replica.commit_index) == (low, count)
    server.step()
    assert server.store.last_applied == count
    assert server.state_digest() == digest_of(before)
    assert server.checkpoint_states[low] is not None


def test_a_replica_that_restarts_while_its_state_is_missing_asks_for_it(disk):
    server = start(disk)
    deliver(server, [checkpoint(sender, 100, "a state it never had") for sender in ("a", "c", "d")])
    assert server.needs_state()
    server = start(disk)
    assert server.replica.low_watermark == 100
    server.step()
    assert server.fetches_sent == 1


def test_everything_is_saved_before_anything_is_sent(disk):
    server = start(disk)
    seen = []
    disk.on_save = lambda: seen.append((len(server.transport.sent), set(disk.saved.prepares)))
    deliver(server, [pre_prepare(FIRST, 1), pre_prepare(OTHER, 2)])
    assert seen == [(0, {1, 2})]
    assert len(server.transport.sent) == 6


def test_no_client_hears_a_result_before_it_is_saved(disk):
    server = start(disk)
    answer = server.submit(FIRST)
    seen = []
    disk.on_save = lambda: seen.append((answer.done(), set(disk.saved.committed)))
    deliver(server, committing(FIRST, 1))
    assert seen == [(False, {1})]
    assert answer.done()


def test_when_saving_fails_nothing_is_sent_or_answered(disk):
    server = start(disk)
    answer = server.submit(FIRST)
    server.step()
    server.transport.take_sent()
    disk.error = OSError("the disk is full")
    server.transport.arriving += committing(FIRST, 1)
    with pytest.raises(OSError):
        server.step()
    assert server.transport.sent == []
    assert not answer.done()


def new_cluster(seed, **options):
    return PbftServerCluster("abcd", seed, checkpoint_interval=5, log_size=10, **options)


def operations(count, start=0):
    return [{"op": "set", "key": f"k{number % 4}", "value": number} for number in range(start, start + count)]


def test_a_cluster_that_loses_power_goes_on_with_all_its_data(tmp_path):
    cluster = new_cluster(1, new_persistence=lambda replica_id: SQLitePbftPersistence.create(tmp_path / f"{replica_id}.db"))
    cluster.ask_everyone(operations(13))
    assert cluster.run_until(cluster.all_answered)
    before = max(cluster.last_applied().values())
    data = next(data for replica_id, data in cluster.data().items() if cluster.last_applied()[replica_id] == before)
    for replica_id in cluster.ids:
        cluster.crash(replica_id)
        cluster.persistences[replica_id].close()
        cluster.persistences[replica_id] = SQLitePbftPersistence.open(tmp_path / f"{replica_id}.db")
        cluster.restart(replica_id)
    cluster.ask("c0", [{"op": "get", "key": "k0"}])
    assert cluster.run_until(cluster.all_answered)
    assert cluster.accepted[-1][2] == {"ok": True, "value": data["k0"]}
    assert max(cluster.last_applied().values()) > before


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("liars", [(), ("c",)])
def test_replicas_that_crash_at_any_moment_never_contradict_themselves(seed, liars):
    cluster = new_cluster(seed, liars=liars, drop_rate=0.05, max_delay=2)
    rng = cluster.rng
    cluster.ask_everyone(operations(24))

    def crash_while_saving():
        raise Crash

    for _ in range(12):
        victim = rng.choice(cluster.ids)
        cluster.persistences[victim].on_save = crash_while_saving if rng.random() < 0.5 else lambda: None
        for _ in range(rng.randrange(5, 25)):
            try:
                cluster.step()
            except Crash:
                break
        cluster.persistences[victim].on_save = lambda: None
        victims = cluster.ids if rng.random() < 0.2 else [victim]
        for replica_id in victims:
            cluster.crash(replica_id)
        for _ in range(0 if len(victims) > 1 else rng.randrange(20)):
            cluster.step()
        for replica_id in victims:
            cluster.restart(replica_id)
    assert cluster.run_until(cluster.all_answered, limit=cluster.steps + 3000), f"seed {seed}: {cluster.views()} {cluster.last_applied()}"
    assert len(cluster.accepted) == 24
