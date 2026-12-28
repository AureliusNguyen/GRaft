"""Every replica regularly says what it has, and the others send only what is missing, only to the replica that misses it."""

import dataclasses
import time

import pytest

from graft.pbft.messages import Commit, NewView, Prepare, Status, ViewChange
from graft.pbft.replica import RESEND_LIMIT
from tests import pbft_samples
from tests.pbft_samples import batch
from tests.pbft_server_cluster import PbftServerCluster
from tests.test_pbft_server import FIRST, SECOND, commit_all, committing, deliver, make_server
from tests.test_pbft_timers import (
    IDS,
    OTHER,
    REQUEST,
    STATE,
    THIRD,
    certificate,
    checkpoint,
    commit,
    commit_on,
    forged,
    new_view,
    numbered,
    pass_ticks,
    pre_prepare,
    prepare,
    prepare_on,
    replica,
    resending,
    same_messages,
    sign,
    view_change,
)


def status(sender="d", view=0, in_view_change=False, low_watermark=0, commit_index=0, prepared=(), committed=(), view_changes=()):
    return sign(Status(sender, view, in_view_change, low_watermark, commit_index, tuple(prepared), tuple(committed), tuple(view_changes)))


def stable_on(target, sequence_number, senders=("a", "b", "d")):
    for sender in senders:
        target.handle(checkpoint(sender, sequence_number))
    assert target.low_watermark == sequence_number


def test_a_replica_says_what_it_has_at_every_resend_interval():
    backup = resending("c")
    for _ in range(3):
        assert [backup.tick(), backup.tick()] == [[], []]
        assert backup.tick() == [status("c")]


def test_a_status_names_what_is_prepared_and_committed_above_the_commit_index():
    backup = resending("c")
    for number in (1, 2, 5):
        commit_on(backup, numbered(number), number)
    prepare_on(backup, numbered(4), 4)
    backup.handle(pre_prepare(numbered(6), 6))
    assert backup.status() == status("c", commit_index=2, prepared=(4, 5), committed=(5,))


def test_a_status_names_the_stable_checkpoint():
    backup = resending("c")
    for number in (1, 2, 3):
        commit_on(backup, numbered(number), number)
    stable_on(backup, 2)
    assert backup.status() == status("c", low_watermark=2, commit_index=3)


def test_a_replica_that_changes_views_says_whose_view_changes_it_has():
    backup = resending("d")
    backup.handle(view_change("c", view=2))
    backup.start_view_change()
    backup.handle(view_change("a"))
    assert backup.status() == status("d", view=1, in_view_change=True, view_changes=("a",))


def test_a_busy_replica_still_sends_one_status_and_nothing_else():
    backup = resending("c")
    for number in range(1, 6):
        commit_on(backup, numbered(number), number)
    assert len(pass_ticks(backup, 3)) == 1


def test_nothing_is_sent_to_a_replica_that_has_everything():
    backup = resending("c")
    for number in (1, 2, 4):
        commit_on(backup, numbered(number), number)
    assert backup.messages_missing_at(status(commit_index=2, prepared=(4,), committed=(4,))) == []
    assert backup.messages_missing_at(status(commit_index=9)) == []


def test_a_backup_sends_its_prepare_and_commit_to_a_replica_that_has_not_prepared():
    backup = resending("c")
    prepare_on(backup, REQUEST, 1)
    assert same_messages(backup.messages_missing_at(status()), [prepare("c"), commit("c")])


def test_the_primary_sends_its_pre_prepare_and_commit_to_a_replica_that_has_not_prepared():
    primary = resending("a")
    primary.propose(batch(REQUEST))
    assert primary.messages_missing_at(status()) == [pre_prepare(REQUEST, 1)]
    prepare_on(primary, REQUEST, 1)
    assert same_messages(primary.messages_missing_at(status()), [pre_prepare(REQUEST, 1), commit("a")])


@pytest.mark.parametrize("replica_id", ["a", "c"])
def test_a_replica_that_prepared_gets_only_the_commit(replica_id):
    target = resending(replica_id)
    if replica_id == "a":
        target.propose(batch(REQUEST))
    commit_on(target, REQUEST, 1)
    assert target.messages_missing_at(status(prepared=(1,))) == [commit(replica_id)]


def test_a_replica_without_messages_of_its_own_passes_on_nobody_elses():
    backup = resending("c")
    backup.handle(prepare("b"))
    backup.handle(commit("b"))
    backup.handle(checkpoint("a", 4))
    assert backup.messages_missing_at(status()) == []


def test_only_the_numbers_that_are_missing_are_sent():
    backup = resending("c")
    for number, request in enumerate((REQUEST, OTHER, THIRD), start=1):
        commit_on(backup, request, number)
    sent = backup.messages_missing_at(status(commit_index=1, prepared=(3,), committed=(3,)))
    assert same_messages(sent, [prepare("c", OTHER, 2), commit("c", OTHER, 2)])


def test_a_replica_far_behind_gets_the_oldest_missing_numbers_first_and_not_all_at_once():
    backup = resending("c", log_size=3 * RESEND_LIMIT)
    for number in range(1, 2 * RESEND_LIMIT + 1):
        commit_on(backup, numbered(number), number)
    sent = backup.messages_missing_at(status(commit_index=3))
    assert {signed.message.sequence_number for signed in sent} == set(range(4, 4 + RESEND_LIMIT))
    assert len(sent) == 2 * RESEND_LIMIT


def test_a_replica_behind_the_stable_checkpoint_gets_the_proof_of_it():
    backup = resending("c")
    for number in (1, 2, 3):
        commit_on(backup, numbered(number), number)
    stable_on(backup, 2)
    sent = backup.messages_missing_at(status(commit_index=1))
    proof = [checkpoint(sender, 2) for sender in ("a", "b", "d")]
    assert same_messages(sent, proof + [prepare("c", numbered(3), 3), commit("c", numbered(3), 3)])
    assert backup.messages_missing_at(status(low_watermark=2, commit_index=3)) == []
    late = replica("d")
    for signed in sent[:3]:
        late.handle(signed)
    assert late.low_watermark == 2


def test_a_checkpoint_that_is_not_stable_yet_is_sent_by_the_replica_that_took_it():
    backup = resending("c")
    commit_on(backup, REQUEST, 1)
    backup.take_checkpoint(1, STATE)
    backup.handle(checkpoint("a", 1))
    assert backup.messages_missing_at(status(commit_index=1)) == [checkpoint("c", 1)]
    assert backup.messages_missing_at(status(low_watermark=1, commit_index=1)) == []


def test_a_stable_checkpoint_is_sent_once_and_not_again_as_the_replicas_own():
    backup = resending("c")
    commit_on(backup, REQUEST, 1)
    backup.take_checkpoint(1, STATE)
    stable_on(backup, 1, ("a", "b"))
    assert same_messages(backup.messages_missing_at(status(commit_index=1)), [checkpoint(sender, 1) for sender in ("a", "b", "c")])


def test_a_replica_that_changes_views_sends_its_view_change_to_those_who_lack_it():
    backup = resending("c")
    prepare_on(backup, REQUEST, 1)
    started = backup.start_view_change()
    assert backup.messages_missing_at(status(view=0)) == started
    assert backup.messages_missing_at(status(view=0, in_view_change=True, view_changes=("c",))) == started
    assert backup.messages_missing_at(status(view=1, in_view_change=True, view_changes=("a",))) == started
    assert backup.messages_missing_at(status(view=1, in_view_change=True, view_changes=("a", "c"))) == []
    assert backup.messages_missing_at(status(view=1)) == []
    assert backup.messages_missing_at(status(view=2, in_view_change=True)) == []


def new_primary():
    primary = resending("b")
    primary.handle(view_change("c", certificates=[certificate(REQUEST, 1)]))
    [announced] = primary.handle(view_change("d"))
    assert isinstance(announced.message, NewView)
    return primary, announced


def test_a_new_primary_sends_its_new_view_to_those_who_have_not_entered_it():
    primary, announced = new_primary()
    assert primary.messages_missing_at(status(view=0)) == [announced]
    assert primary.messages_missing_at(status(view=1, in_view_change=True, view_changes=("b",))) == [announced]
    assert primary.messages_missing_at(status(view=1)) == [pre_prepare(REQUEST, 1, view=1)]
    assert primary.messages_missing_at(status(view=2, in_view_change=True)) == []


def test_a_backup_that_followed_a_new_view_sends_only_messages_of_that_view():
    backup = resending("d")
    prepare_on(backup, REQUEST, 1)
    changes = [view_change("b", certificates=[certificate(REQUEST, 1)]), view_change("a"), view_change("c")]
    backup.handle(new_view(changes, [(1, REQUEST)]))
    assert backup.messages_missing_at(status("c", view=0)) == []
    assert backup.messages_missing_at(status("c", view=1)) == [prepare("d", REQUEST, 1, view=1)]


def test_a_primary_that_left_its_view_no_longer_sends_its_new_view():
    primary, _ = new_primary()
    started = primary.start_view_change()
    assert primary.messages_missing_at(status(view=1, in_view_change=True)) == started


def test_a_status_that_is_forged_or_unsigned_or_the_replicas_own_is_not_answered():
    backup = resending("c")
    prepare_on(backup, REQUEST, 1)
    real = status()
    assert backup.messages_missing_at(real) != []
    assert backup.messages_missing_at(forged(real.message, "b")) == []
    assert backup.messages_missing_at(dataclasses.replace(real, signature=b"")) == []
    assert backup.messages_missing_at(status("c")) == []
    assert backup.messages_missing_at(prepare("d")) == []


def test_the_same_status_again_is_answered_once_per_resend_interval():
    backup = resending("c")
    prepare_on(backup, REQUEST, 1)
    answer = backup.answer_status(status())
    assert same_messages(answer, [prepare("c"), commit("c")])
    assert [backup.answer_status(status()) for _ in range(50)] == [[]] * 50
    assert backup.answer_status(status("b")) == answer
    pass_ticks(backup, 3)
    assert backup.answer_status(status()) == answer
    assert backup.answer_status(status()) == []


@pytest.mark.parametrize("newer", [{"commit_index": 1}, {"view": 1, "in_view_change": True}])
def test_a_status_with_more_progress_is_answered_at_once_and_an_older_one_never_again(newer):
    backup = resending("c")
    for number in (1, 2):
        commit_on(backup, numbered(number), number)
    if "view" in newer:
        backup.start_view_change()
    assert backup.answer_status(status()) != []
    assert backup.answer_status(status(**newer)) != []
    for _ in range(3):
        assert backup.answer_status(status()) == []
        pass_ticks(backup, 3)
    assert backup.answer_status(status(**newer)) != []


def test_a_status_from_before_the_new_view_cannot_take_the_place_of_one_from_after_it():
    primary, announced = new_primary()
    assert primary.answer_status(status(view=1, in_view_change=True, view_changes=("b",))) == [announced]
    entered = status(view=1)
    assert primary.answer_status(entered) == [pre_prepare(REQUEST, 1, view=1)]
    pass_ticks(primary, 3)
    assert primary.answer_status(status(view=1, in_view_change=True, view_changes=("b",))) == []
    assert primary.answer_status(entered) == [pre_prepare(REQUEST, 1, view=1)]


def test_a_forged_status_does_not_keep_the_real_one_from_an_answer():
    backup = resending("c")
    for number in (1, 2):
        commit_on(backup, numbered(number), number)
    assert backup.answer_status(forged(status(commit_index=1).message, "b")) == []
    assert backup.answer_status(status()) != []


def test_a_huge_status_costs_little_more_than_its_signature():
    backup = resending("c", log_size=200)
    for number in range(1, 101):
        commit_on(backup, numbered(number), number)
    far = range(10**6, 10**6 + 200_000)
    lie = status(prepared=far, committed=far)
    started = time.perf_counter()
    assert backup.verifier.verify(lie)
    signature_seconds = time.perf_counter() - started
    started = time.perf_counter()
    assert len(backup.messages_missing_at(lie)) == 2 * RESEND_LIMIT
    assert time.perf_counter() - started < 2 * signature_seconds + 0.05


def test_a_lost_message_costs_one_status_and_its_answer():
    replicas = {replica_id: resending(replica_id) for replica_id in IDS[:4]}
    for replica_id in ("a", "b", "c"):
        if replica_id == "a":
            replicas["a"].propose(batch(REQUEST))
        commit_on(replicas[replica_id], REQUEST, 1)
    asked = replicas["d"].status()
    for replica_id in ("a", "b", "c"):
        for missing in replicas[replica_id].messages_missing_at(asked):
            replicas["d"].handle(missing)
    assert replicas["d"].commit_index == 1
    for replica_id in ("a", "b", "c"):
        assert replicas[replica_id].messages_missing_at(replicas["d"].status()) == []


def server_status(sender, commit_index=0):
    return pbft_samples.sign(Status(sender, 0, False, 0, commit_index))


def sent_to(server):
    return [(receiver, type(signed.message)) for receiver, signed in server.transport.take_sent()]


def test_the_server_tells_every_other_replica_its_status():
    server = make_server(resend_interval=2)
    server.step()
    assert sent_to(server) == []
    server.step()
    assert sent_to(server) == [("a", Status), ("c", Status), ("d", Status)]


def test_the_server_answers_a_status_to_the_one_who_sent_it():
    server = make_server()
    deliver(server, committing(FIRST, 1))
    server.transport.take_sent()
    deliver(server, [server_status("d")])
    assert sorted(sent_to(server), key=str) == [("d", Commit), ("d", Prepare)]
    deliver(server, [server_status("d", commit_index=1)])
    assert sent_to(server) == []


def test_a_replayed_status_is_not_answered_again_and_again():
    server = make_server()
    deliver(server, committing(FIRST, 1))
    server.transport.take_sent()
    deliver(server, [server_status("d")] * 1000)
    assert sorted(sent_to(server), key=str) == [("d", Commit), ("d", Prepare)]


def test_an_answer_to_a_status_is_saved_before_it_is_sent():
    server = make_server()
    seen = []
    server.persistence.on_save = lambda: seen.append((list(server.transport.sent), set(server.persistence.saved.prepares)))
    deliver(server, [pbft_samples.pre_prepare(FIRST, 1), server_status("d")])
    assert seen == [([], {1})]
    assert ("d", Prepare) in sent_to(server)


def test_finished_requests_cost_nothing_more():
    server = make_server(resend_interval=1)
    commit_all(server, [FIRST, SECOND])
    server.transport.take_sent()
    for _ in range(5):
        deliver(server, [server_status(sender, commit_index=2) for sender in ("a", "c", "d")])
    assert sent_to(server) == [("a", Status), ("c", Status), ("d", Status)] * 5


@pytest.mark.parametrize("seed", range(4))
def test_a_replica_that_went_ahead_alone_catches_up_at_the_next_checkpoint(seed):
    cluster = PbftServerCluster("abcd", seed, checkpoint_interval=5, log_size=10)
    cluster.servers["b"].replica.start_view_change()
    cluster.ask("c0", [{"op": "set", "key": f"k{number % 4}", "value": number} for number in range(16)])
    assert cluster.run_until(cluster.all_answered)
    assert cluster.run_until(lambda: cluster.last_applied()["b"] >= 15, limit=cluster.steps + 400)
