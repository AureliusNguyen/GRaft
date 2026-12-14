"""A replica that waits too long for a request starts a view change by itself, and every replica sends its own messages again so that a lost message only costs time."""

import dataclasses

from graft.pbft.messages import Checkpoint, Commit, NewView, PreparedCertificate, PrePrepare, Prepare, Request, ViewChange
from graft.pbft.replica import RESEND_INTERVAL, VIEW_CHANGE_TIMEOUT, Replica
from graft.signing import SignedMessage, Signer, digest, generate_private_key, public_key_of
from tests.pbft_samples import CLIENT_PUBLIC_KEYS, signed_request

IDS = ("a", "b", "c", "d", "e", "f", "g")
KEYS = {replica_id: generate_private_key() for replica_id in IDS}
REQUEST = signed_request({"op": "set", "key": "x", "value": 1}, 1, "c1")
OTHER = signed_request({"op": "set", "key": "x", "value": 2}, 2, "c1")
THIRD = signed_request({"op": "delete", "key": "y"}, 3, "c2")
STATE = "state so far"
NEVER = 10_000


def numbered(number):
    return signed_request({"op": "set", "key": "n", "value": number}, 100 + number, "c3")


def public_keys(size=4):
    return {replica_id: public_key_of(KEYS[replica_id]) for replica_id in IDS[:size]}


def replica(replica_id, size=4, timeout=10, resend=NEVER, log_size=8):
    return Replica(replica_id, KEYS[replica_id], public_keys(size), CLIENT_PUBLIC_KEYS, log_size=log_size, view_change_timeout=timeout, resend_interval=resend)


def resending(replica_id, size=4, log_size=8):
    return replica(replica_id, size, timeout=NEVER, resend=3, log_size=log_size)


def sign(message):
    return Signer(message.sender, KEYS[message.sender]).sign(message)


def forged(message, signer_id):
    return SignedMessage(message, Signer(signer_id, KEYS[signer_id]).sign(dataclasses.replace(message, sender=signer_id)).signature)


def primary_of(view, size=4):
    return IDS[view % size]


def pre_prepare(request=REQUEST, sequence_number=1, view=0):
    return sign(PrePrepare(sender=primary_of(view), view=view, sequence_number=sequence_number, digest=digest(request), request=request))


def prepare(sender, request=REQUEST, sequence_number=1, view=0):
    return sign(Prepare(sender=sender, view=view, sequence_number=sequence_number, digest=digest(request)))


def commit(sender, request=REQUEST, sequence_number=1, view=0):
    return sign(Commit(sender=sender, view=view, sequence_number=sequence_number, digest=digest(request)))


def checkpoint(sender, sequence_number, state=STATE):
    return sign(Checkpoint(sender=sender, sequence_number=sequence_number, digest=state))


def certificate(request=REQUEST, sequence_number=1, view=0):
    senders = [replica_id for replica_id in IDS[:4] if replica_id != primary_of(view)][:2]
    prepares = tuple(prepare(sender, request, sequence_number, view) for sender in senders)
    return PreparedCertificate(pre_prepare(request, sequence_number, view), prepares)


def view_change(sender, view=1, certificates=()):
    return sign(ViewChange(sender=sender, view=view, prepared=tuple(certificates)))


def new_view(view_changes, proposals=(), view=1):
    pre_prepares = tuple(pre_prepare(request, number, view) for number, request in proposals)
    return sign(NewView(sender=primary_of(view), view=view, view_changes=tuple(view_changes), pre_prepares=pre_prepares))


def helpers_of(target, view=0):
    return [replica_id for replica_id in IDS[:4] if replica_id not in (primary_of(view), target.replica_id)]


def prepare_on(target, request=REQUEST, sequence_number=1, view=0):
    helpers = helpers_of(target, view)
    if target.replica_id != primary_of(view):
        target.handle(pre_prepare(request, sequence_number, view))
    for helper in helpers:
        target.handle(prepare(helper, request, sequence_number, view))
    assert target.prepared(sequence_number)
    return helpers


def commit_on(target, request=REQUEST, sequence_number=1, view=0):
    helpers = prepare_on(target, request, sequence_number, view)
    senders = helpers[:2] if target.replica_id == primary_of(view) else [primary_of(view), helpers[0]]
    for sender in senders:
        target.handle(commit(sender, request, sequence_number, view))
    assert target.committed_local(sequence_number)


def pass_ticks(target, ticks):
    sent = []
    for _ in range(ticks):
        sent += target.tick()
    return sent


def view_changes_in(messages):
    return [signed for signed in messages if isinstance(signed.message, ViewChange)]


def ticks_until_a_view_change(target, limit=500):
    for count in range(1, limit + 1):
        if view_changes_in(target.tick()):
            return count
    return None


def same_messages(found, expected):
    return len(found) == len(expected) and all(each in found for each in expected)


def waiting_for_the_new_view(replica_id="d"):
    backup = replica(replica_id)
    backup.start_view_change()
    for sender in helpers_of(backup, view=1):
        backup.handle(view_change(sender))
    assert (backup.view, backup.in_view_change) == (1, True)
    return backup


def test_the_timers_have_defaults_and_a_message_is_sent_again_well_before_the_view_changes():
    assert 0 < RESEND_INTERVAL * 4 <= VIEW_CHANGE_TIMEOUT
    backup = Replica("c", KEYS["c"], public_keys(), CLIENT_PUBLIC_KEYS)
    backup.handle_request(REQUEST)
    assert ticks_until_a_view_change(backup) == VIEW_CHANGE_TIMEOUT


def test_the_primary_proposes_a_request_it_is_handed():
    primary = replica("a")
    assert primary.handle_request(REQUEST) == [pre_prepare(REQUEST, 1)]
    assert primary.handle_request(OTHER) == [pre_prepare(OTHER, 2)]
    assert primary.sequence_number == 2


def test_the_primary_does_not_propose_again_a_request_it_is_still_working_on():
    primary = replica("a")
    primary.handle_request(REQUEST)
    assert primary.handle_request(REQUEST) == []
    assert primary.sequence_number == 1


def test_a_backup_handed_a_request_sends_nothing():
    backup = replica("c")
    assert backup.handle_request(REQUEST) == []
    assert backup.sequence_number == 0
    assert backup.view == 0


def test_a_primary_changing_views_does_not_propose_a_request_it_is_handed():
    primary = replica("a")
    primary.start_view_change()
    assert primary.handle_request(REQUEST) == []


def test_a_request_refused_at_the_high_water_mark_is_proposed_when_it_is_handed_over_again_later():
    primary = replica("a", log_size=2)
    primary.handle_request(numbered(1))
    primary.handle_request(numbered(2))
    assert primary.handle_request(REQUEST) == []
    assert primary.handle_request(REQUEST) == []
    for sender in ("b", "c", "d"):
        primary.handle(checkpoint(sender, 2))
    assert primary.low_watermark == 2
    assert primary.handle_request(REQUEST) == [pre_prepare(REQUEST, 3)]


def test_the_next_primary_proposes_a_request_it_was_handed_as_a_backup_when_it_is_handed_over_again():
    primary = replica("b")
    assert primary.handle_request(REQUEST) == []
    primary.handle(view_change("c"))
    primary.handle(view_change("d"))
    assert primary.primary == "b"
    assert primary.handle_request(REQUEST) == [pre_prepare(REQUEST, 1, view=1)]


def test_the_next_primary_does_not_propose_twice_what_the_new_view_already_proposes_again():
    primary = replica("b")
    primary.handle(view_change("c", certificates=[certificate(REQUEST, 1)]))
    primary.handle(view_change("d"))
    assert primary.handle_request(REQUEST) == []
    assert primary.handle_request(OTHER) == [pre_prepare(OTHER, 2, view=1)]


def test_a_replica_that_waits_for_nothing_never_starts_a_view_change():
    backup = replica("c")
    assert pass_ticks(backup, 500) == []
    assert (backup.view, backup.in_view_change) == (0, False)


def test_a_backup_that_waits_too_long_for_a_request_starts_a_view_change():
    backup = replica("c")
    backup.handle_request(REQUEST)
    assert pass_ticks(backup, 9) == []
    assert backup.view == 0
    assert backup.tick() == [view_change("c")]
    assert (backup.view, backup.in_view_change) == (1, True)


def test_the_view_change_started_by_the_timer_carries_what_was_prepared():
    backup = replica("c")
    backup.handle_request(REQUEST)
    prepare_on(backup, REQUEST, 1)
    sent = pass_ticks(backup, 10)
    assert len(sent) == 1
    assert [each.pre_prepare for each in sent[0].message.prepared] == [pre_prepare(REQUEST, 1)]


def test_the_primary_also_gives_up_its_view_when_a_request_takes_too_long():
    primary = replica("a")
    primary.handle_request(REQUEST)
    assert ticks_until_a_view_change(primary) == 10
    assert primary.view == 1


def test_the_wait_starts_when_the_request_arrives():
    backup = replica("c")
    pass_ticks(backup, 7)
    backup.handle_request(REQUEST)
    assert ticks_until_a_view_change(backup) == 10


def test_handing_over_the_same_request_again_does_not_start_the_wait_again():
    backup = replica("c")
    backup.handle_request(REQUEST)
    pass_ticks(backup, 6)
    backup.handle_request(REQUEST)
    assert ticks_until_a_view_change(backup) == 4


def test_a_request_committed_in_time_starts_no_view_change():
    backup = replica("c")
    backup.handle_request(REQUEST)
    pass_ticks(backup, 9)
    commit_on(backup, REQUEST, 1)
    assert pass_ticks(backup, 500) == []
    assert backup.view == 0


def test_a_request_the_primary_itself_commits_in_time_starts_no_view_change():
    primary = replica("a")
    primary.handle_request(REQUEST)
    pass_ticks(primary, 9)
    commit_on(primary, REQUEST, 1)
    assert pass_ticks(primary, 500) == []
    assert primary.view == 0


def test_when_one_awaited_request_commits_the_wait_for_the_others_starts_again():
    backup = replica("c")
    backup.handle_request(REQUEST)
    backup.handle_request(THIRD)
    pass_ticks(backup, 6)
    commit_on(backup, REQUEST, 1)
    assert ticks_until_a_view_change(backup) == 10


def test_a_committed_request_nobody_waited_for_does_not_start_the_wait_again():
    backup = replica("c")
    backup.handle_request(REQUEST)
    pass_ticks(backup, 6)
    commit_on(backup, THIRD, 1)
    assert ticks_until_a_view_change(backup) == 4


def test_a_request_committed_above_a_gap_is_still_awaited():
    backup = replica("c")
    backup.handle_request(REQUEST)
    pass_ticks(backup, 6)
    commit_on(backup, REQUEST, 2)
    assert backup.commit_index == 0
    assert ticks_until_a_view_change(backup) == 4


def test_a_request_committed_above_a_gap_is_no_longer_awaited_once_the_gap_is_filled():
    backup = replica("c")
    backup.handle_request(REQUEST)
    commit_on(backup, REQUEST, 2)
    commit_on(backup, OTHER, 1)
    assert backup.commit_index == 2
    assert pass_ticks(backup, 500) == []


def test_a_replica_that_jumps_to_a_stable_checkpoint_no_longer_waits_for_what_it_was_handed():
    backup = replica("c")
    backup.handle_request(REQUEST)
    for sender in ("a", "b", "d"):
        backup.handle(checkpoint(sender, 4))
    assert backup.commit_index == 4
    assert pass_ticks(backup, 500) == []
    assert backup.view == 0


def test_a_request_handed_over_after_a_wait_that_ended_without_a_commit_gets_a_full_wait():
    backup = replica("c")
    backup.handle_request(REQUEST)
    pass_ticks(backup, 6)
    for sender in ("a", "b", "d"):
        backup.handle(checkpoint(sender, 4))
    pass_ticks(backup, 3)
    backup.handle_request(OTHER)
    assert ticks_until_a_view_change(backup) == 10


def test_a_stable_checkpoint_the_replica_had_already_reached_does_not_end_its_wait():
    backup = replica("c")
    backup.handle_request(REQUEST)
    for number in (1, 2):
        commit_on(backup, numbered(number), number)
    backup.take_checkpoint(2, STATE)
    for sender in ("a", "b"):
        backup.handle(checkpoint(sender, 2))
    assert backup.low_watermark == 2
    assert ticks_until_a_view_change(backup) == 10


def test_a_replica_changing_views_alone_stays_in_the_next_view():
    backup = replica("d")
    backup.handle_request(REQUEST)
    assert ticks_until_a_view_change(backup) == 10
    assert pass_ticks(backup, 500) == []
    assert (backup.view, backup.in_view_change) == (1, True)


def test_one_other_view_change_is_not_enough_to_start_the_wait_for_the_new_view():
    backup = replica("d")
    backup.start_view_change()
    backup.handle(view_change("a"))
    assert pass_ticks(backup, 500) == []
    assert backup.view == 1


def test_seven_replicas_wait_for_the_new_view_only_with_four_other_view_changes():
    backup = replica("g", size=7)
    backup.start_view_change()
    for sender in ("a", "c", "d"):
        backup.handle(view_change(sender))
    assert pass_ticks(backup, 500) == []
    backup.handle(view_change("e"))
    assert ticks_until_a_view_change(backup) == 20


def test_a_replica_that_holds_a_quorum_of_view_changes_waits_twice_as_long_for_the_new_view():
    backup = waiting_for_the_new_view("d")
    assert pass_ticks(backup, 19) == []
    assert backup.tick() == [view_change("d", view=2)]
    assert (backup.view, backup.in_view_change) == (2, True)


def test_the_wait_for_the_new_view_starts_when_the_quorum_of_view_changes_is_reached():
    backup = replica("d")
    backup.start_view_change()
    pass_ticks(backup, 15)
    backup.handle(view_change("a"))
    pass_ticks(backup, 15)
    backup.handle(view_change("c"))
    assert ticks_until_a_view_change(backup) == 20


def test_every_further_view_change_doubles_the_wait():
    backup = waiting_for_the_new_view("d")
    assert ticks_until_a_view_change(backup) == 20
    backup.handle(view_change("a", view=2))
    backup.handle(view_change("b", view=2))
    assert ticks_until_a_view_change(backup) == 40
    assert backup.view == 3


def test_a_view_change_for_a_later_view_also_counts_toward_the_wait():
    backup = replica("d")
    backup.start_view_change()
    backup.handle(view_change("a"))
    assert backup.handle(view_change("c", view=5)) == []
    assert backup.view == 1
    assert ticks_until_a_view_change(backup) == 20
    assert backup.view == 2


def test_a_new_view_ends_the_wait_for_it():
    backup = waiting_for_the_new_view("d")
    pass_ticks(backup, 15)
    backup.handle(new_view([view_change("b"), view_change("a"), view_change("c")]))
    assert (backup.view, backup.in_view_change) == (1, False)
    assert pass_ticks(backup, 500) == []


def test_in_the_new_view_an_awaited_request_gets_the_doubled_wait_counted_from_the_new_view():
    backup = replica("d")
    backup.handle_request(REQUEST)
    assert ticks_until_a_view_change(backup) == 10
    backup.handle(view_change("a"))
    backup.handle(view_change("c"))
    pass_ticks(backup, 15)
    backup.handle(new_view([view_change("b"), view_change("a"), view_change("c")]))
    assert pass_ticks(backup, 19) == []
    assert backup.tick() == [view_change("d", view=2)]


def test_an_awaited_request_that_commits_brings_the_wait_back_to_its_normal_length():
    backup = replica("d")
    backup.handle_request(REQUEST)
    assert ticks_until_a_view_change(backup) == 10
    backup.handle(new_view([view_change("b"), view_change("a"), view_change("c")]))
    commit_on(backup, REQUEST, 1, view=1)
    assert backup.commit_index == 1
    backup.handle_request(OTHER)
    assert ticks_until_a_view_change(backup) == 10


def test_a_replica_that_follows_a_new_view_gives_the_new_primary_a_full_wait():
    backup = replica("d")
    backup.handle_request(REQUEST)
    pass_ticks(backup, 6)
    backup.handle(new_view([view_change("b"), view_change("a"), view_change("c")]))
    assert backup.view == 1
    assert ticks_until_a_view_change(backup) == 10


def test_the_next_primary_gives_itself_a_full_wait_after_announcing_the_new_view():
    primary = replica("b")
    primary.handle_request(REQUEST)
    pass_ticks(primary, 6)
    primary.handle(view_change("c"))
    primary.handle(view_change("d"))
    assert (primary.view, primary.in_view_change) == (1, False)
    assert ticks_until_a_view_change(primary) == 10


def test_one_view_change_for_a_later_view_moves_nobody():
    backup = replica("c")
    assert backup.handle(view_change("a", view=3)) == []
    assert (backup.view, backup.in_view_change) == (0, False)


def test_a_replica_joins_a_view_change_once_more_replicas_than_can_lie_want_a_later_view():
    for first, second in ((("a", 3), ("d", 5)), (("d", 5), ("a", 3))):
        backup = replica("c")
        assert backup.handle(view_change(*first)) == []
        assert backup.handle(view_change(*second)) == [view_change("c", view=3)]
        assert (backup.view, backup.in_view_change) == (3, True)


def test_seven_replicas_join_after_three_view_changes_and_take_the_lowest_of_the_three_views():
    backup = replica("g", size=7)
    assert backup.handle(view_change("a", view=9)) == []
    assert backup.handle(view_change("b", view=4)) == []
    assert backup.handle(view_change("c", view=2)) == [view_change("g", view=2)]
    assert backup.view == 2


def test_two_view_changes_from_the_same_replica_count_once_toward_joining():
    backup = replica("c")
    backup.handle(view_change("a", view=3))
    assert backup.handle(view_change("a", view=4)) == []
    assert backup.view == 0


def test_a_forged_view_change_does_not_count_toward_joining():
    backup = replica("c")
    backup.handle(view_change("a", view=3))
    assert backup.handle(forged(ViewChange(sender="b", view=3, prepared=()), "d")) == []
    assert backup.view == 0


def test_a_replica_already_changing_views_joins_a_later_view_change():
    backup = replica("c")
    backup.start_view_change()
    backup.handle(view_change("a", view=4))
    assert backup.handle(view_change("d", view=4)) == [view_change("c", view=4)]
    assert backup.view == 4


def test_view_changes_for_the_view_a_replica_is_already_waiting_for_do_not_move_it():
    backup = replica("c")
    backup.start_view_change()
    assert backup.handle(view_change("a")) == []
    assert backup.handle(view_change("d")) == []
    assert (backup.view, backup.in_view_change) == (1, True)


def test_a_replica_that_joins_reports_what_it_prepared():
    backup = replica("c")
    prepare_on(backup, REQUEST, 1)
    backup.handle(view_change("a", view=3))
    sent = backup.handle(view_change("d", view=3))
    assert len(sent) == 1
    assert [each.pre_prepare for each in sent[0].message.prepared] == [pre_prepare(REQUEST, 1)]


def test_a_replica_with_nothing_of_its_own_sends_nothing_again():
    backup = resending("c")
    backup.handle(prepare("b"))
    backup.handle(commit("b"))
    backup.handle(checkpoint("a", 4))
    assert pass_ticks(backup, 30) == []


def test_the_primary_sends_its_pre_prepare_again_at_every_resend_interval():
    primary = resending("a")
    primary.propose(REQUEST)
    for _ in range(3):
        assert primary.tick() == []
        assert primary.tick() == []
        assert primary.tick() == [pre_prepare(REQUEST, 1)]


def test_a_backup_sends_its_prepare_again_and_not_the_pre_prepare_of_the_primary():
    backup = resending("c")
    backup.handle(pre_prepare(REQUEST, 1))
    assert pass_ticks(backup, 3) == [prepare("c")]


def test_a_backup_sends_its_prepare_and_its_commit_again():
    backup = resending("c")
    prepare_on(backup, REQUEST, 1)
    assert same_messages(pass_ticks(backup, 3), [prepare("c"), commit("c")])


def test_the_primary_sends_its_pre_prepare_and_its_commit_again():
    primary = resending("a")
    primary.propose(REQUEST)
    prepare_on(primary, REQUEST, 1)
    assert same_messages(pass_ticks(primary, 3), [pre_prepare(REQUEST, 1), commit("a")])


def test_messages_for_a_committed_request_are_still_sent_again_for_the_replicas_that_lag():
    backup = resending("c")
    commit_on(backup, REQUEST, 1)
    assert backup.commit_index == 1
    assert same_messages(pass_ticks(backup, 3), [prepare("c"), commit("c")])


def test_the_messages_of_every_sequence_number_are_sent_again():
    backup = resending("c")
    prepare_on(backup, REQUEST, 1)
    backup.handle(pre_prepare(OTHER, 2))
    backup.handle(pre_prepare(THIRD, 5))
    expected = [prepare("c"), commit("c"), prepare("c", OTHER, 2), prepare("c", THIRD, 5)]
    assert same_messages(pass_ticks(backup, 3), expected)


def test_a_replica_sends_its_own_checkpoint_again_and_nobody_elses():
    backup = resending("c")
    commit_on(backup, REQUEST, 1)
    backup.take_checkpoint(1, STATE)
    backup.handle(checkpoint("a", 1))
    assert same_messages(pass_ticks(backup, 3), [checkpoint("c", 1), prepare("c"), commit("c")])


def test_only_the_latest_own_checkpoint_is_sent_again():
    backup = resending("c")
    commit_on(backup, numbered(1), 1)
    commit_on(backup, numbered(2), 2)
    backup.take_checkpoint(1, STATE)
    backup.take_checkpoint(2, "a later state")
    sent = pass_ticks(backup, 3)
    assert checkpoint("c", 2, "a later state") in sent
    assert checkpoint("c", 1) not in sent


def test_nothing_at_or_below_the_stable_checkpoint_is_sent_again_except_the_checkpoint_itself():
    backup = resending("c")
    for number in (1, 2):
        commit_on(backup, numbered(number), number)
    backup.handle(pre_prepare(REQUEST, 3))
    backup.take_checkpoint(2, STATE)
    for sender in ("a", "b"):
        backup.handle(checkpoint(sender, 2))
    assert backup.low_watermark == 2
    assert same_messages(pass_ticks(backup, 3), [checkpoint("c", 2), prepare("c", REQUEST, 3)])


def test_a_replica_changing_views_sends_only_its_view_change_again():
    backup = resending("c")
    prepare_on(backup, REQUEST, 1)
    started = backup.start_view_change()
    assert len(started) == 1
    for _ in range(2):
        assert backup.tick() == []
        assert backup.tick() == []
        assert backup.tick() == started


def test_a_replica_changing_views_still_sends_its_checkpoint_again():
    backup = resending("c")
    commit_on(backup, REQUEST, 1)
    backup.take_checkpoint(1, STATE)
    started = backup.start_view_change()
    assert same_messages(pass_ticks(backup, 3), [checkpoint("c", 1)] + started)


def test_the_primary_that_announced_a_new_view_sends_it_again_with_its_pre_prepares():
    primary = resending("b")
    primary.handle(view_change("c", certificates=[certificate(REQUEST, 1)]))
    announced = primary.handle(view_change("d"))
    assert len(announced) == 1
    assert isinstance(announced[0].message, NewView)
    assert same_messages(pass_ticks(primary, 3), announced + [pre_prepare(REQUEST, 1, view=1)])
    assert same_messages(pass_ticks(primary, 3), announced + [pre_prepare(REQUEST, 1, view=1)])


def test_a_backup_that_followed_a_new_view_does_not_send_the_new_view_again():
    backup = resending("d")
    changes = [view_change("b", certificates=[certificate(REQUEST, 1)]), view_change("a"), view_change("c")]
    backup.handle(new_view(changes, [(1, REQUEST)]))
    assert backup.view == 1
    assert pass_ticks(backup, 3) == [prepare("d", REQUEST, 1, view=1)]


def test_a_primary_that_left_its_view_no_longer_sends_its_new_view_again():
    primary = resending("b")
    primary.handle(view_change("c"))
    primary.handle(view_change("d"))
    started = primary.start_view_change()
    assert pass_ticks(primary, 3) == started
    primary.handle(new_view([view_change("c", 2), view_change("a", 2), view_change("d", 2)], view=2))
    assert (primary.view, primary.in_view_change) == (2, False)
    assert pass_ticks(primary, 30) == []


def test_messages_from_the_old_view_are_not_sent_again_in_the_new_one():
    backup = resending("d")
    prepare_on(backup, REQUEST, 1)
    backup.handle(new_view([view_change("b"), view_change("a"), view_change("c")]))
    assert backup.view == 1
    assert pass_ticks(backup, 30) == []


def test_sending_again_goes_on_at_its_own_pace_while_a_request_is_awaited():
    backup = replica("c", timeout=10, resend=4)
    backup.handle_request(REQUEST)
    backup.handle(pre_prepare(REQUEST, 1))
    sent = [backup.tick() for _ in range(10)]
    assert sent[3] == [prepare("c")]
    assert sent[7] == [prepare("c")]
    assert view_changes_in(sent[9]) == [view_change("c")]
    assert [each for position, each in enumerate(sent) if position not in (3, 7, 9)] == [[]] * 7
