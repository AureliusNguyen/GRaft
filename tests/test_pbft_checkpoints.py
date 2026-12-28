"""Replicas agree on checkpoints, throw away everything older, and accept only sequence numbers in the log_size above the last stable checkpoint."""

import dataclasses

import pytest

from graft.pbft.messages import Checkpoint, Commit, NewView, PreparedCertificate, PrePrepare, Prepare, Request, ViewChange
from graft.pbft.replica import LOG_SIZE, Replica
from graft.signing import SignedMessage, Signer, Verifier, digest, generate_private_key, public_key_of
from tests.pbft_samples import CLIENT_PUBLIC_KEYS, NOTHING, batch, signed_request

IDS = ("a", "b", "c", "d", "e", "f", "g")
KEYS = {replica_id: generate_private_key() for replica_id in IDS + ("z",)}
STATE = "state after four"
OTHER_STATE = "another state"


def numbered(number):
    return signed_request({"op": "set", "key": "x", "value": number}, number, "c1")


def public_keys(size=4):
    return {replica_id: public_key_of(KEYS[replica_id]) for replica_id in IDS[:size]}


def replica(replica_id, size=4, log_size=8):
    return Replica(replica_id, KEYS[replica_id], public_keys(size), CLIENT_PUBLIC_KEYS, log_size=log_size)


def sign(message):
    return Signer(message.sender, KEYS[message.sender]).sign(message)


def forged(message, signer_id):
    return SignedMessage(message, Signer(signer_id, KEYS[signer_id]).sign(dataclasses.replace(message, sender=signer_id)).signature)


def primary_of(view, size=4):
    return IDS[view % size]


def pre_prepare(sequence_number, view=0, request=None, sender=None):
    request = numbered(sequence_number) if request is None else request
    sender = sender or primary_of(view)
    return sign(PrePrepare(sender=sender, view=view, sequence_number=sequence_number, digest=digest(batch(request)), requests=batch(request)))


def prepare(sender, sequence_number, view=0, request=None):
    return sign(Prepare(sender=sender, view=view, sequence_number=sequence_number, digest=digest(batch(numbered(sequence_number) if request is None else request))))


def commit(sender, sequence_number, view=0, request=None):
    return sign(Commit(sender=sender, view=view, sequence_number=sequence_number, digest=digest(batch(numbered(sequence_number) if request is None else request))))


def checkpoint(sender, sequence_number=4, state=STATE):
    return sign(Checkpoint(sender=sender, sequence_number=sequence_number, digest=state))


def proof(sequence_number=4, state=STATE, senders=("a", "b", "c")):
    return tuple(checkpoint(sender, sequence_number, state) for sender in senders)


def certificate(sequence_number, view=0, request=None, senders=None):
    senders = senders or [replica_id for replica_id in IDS[:4] if replica_id != primary_of(view)][:2]
    prepares = tuple(prepare(sender, sequence_number, view, request) for sender in senders)
    return PreparedCertificate(pre_prepare(sequence_number, view, request), prepares)


def view_change(sender, view=1, certificates=(), stable=()):
    return sign(ViewChange(sender=sender, view=view, prepared=tuple(certificates), checkpoint=tuple(stable)))


def new_view(view_changes, proposals=(), view=1):
    sender = primary_of(view)
    pre_prepares = tuple(pre_prepare(number, view, request, sender) for number, request in proposals)
    return sign(NewView(sender=sender, view=view, view_changes=tuple(view_changes), pre_prepares=pre_prepares))


def commit_up_to(backup, last, view=0):
    others = [replica_id for replica_id in IDS[:4] if replica_id != backup.replica_id]
    backups = [replica_id for replica_id in others if replica_id != primary_of(view)]
    for sequence_number in range(backup.commit_index + 1, last + 1):
        backup.handle(pre_prepare(sequence_number, view))
        backup.handle(prepare(backups[0], sequence_number, view))
        for sender in others[:2]:
            backup.handle(commit(sender, sequence_number, view))
    assert backup.commit_index == last
    return backup


def with_stable_checkpoint(replica_id="d", sequence_number=4):
    backup = commit_up_to(replica(replica_id), sequence_number)
    for signed in proof(sequence_number):
        backup.handle(signed)
    assert backup.low_watermark == sequence_number
    return backup


def the_new_view(messages):
    found = [signed for signed in messages if isinstance(signed.message, NewView)]
    assert len(found) == 1
    return found[0].message


def test_a_checkpoint_exposes_its_parts_and_can_be_signed_and_checked():
    message = Checkpoint(sender="b", sequence_number=4, digest=STATE)
    assert (message.sender, message.sequence_number, message.digest) == ("b", 4, STATE)
    with pytest.raises(dataclasses.FrozenInstanceError):
        message.digest = OTHER_STATE
    signed = sign(message)
    verifier = Verifier(public_keys())
    assert verifier.verify(signed) is True
    assert verifier.verify(SignedMessage(dataclasses.replace(message, sequence_number=8), signed.signature)) is False
    assert verifier.verify(SignedMessage(dataclasses.replace(message, digest=OTHER_STATE), signed.signature)) is False


def test_a_view_change_carries_no_checkpoint_unless_it_is_given_one():
    assert ViewChange(sender="c", view=1, prepared=()).checkpoint == ()
    assert ViewChange(sender="c", view=1, prepared=(), checkpoint=proof()).checkpoint == proof()


def test_the_signature_on_a_view_change_covers_its_checkpoint():
    change = view_change("c", 1, stable=proof())
    verifier = Verifier(public_keys())
    assert verifier.verify(change) is True
    for swapped in ((), proof(8), proof(4, OTHER_STATE), proof(senders=("a", "b", "d"))):
        assert verifier.verify(SignedMessage(dataclasses.replace(change.message, checkpoint=swapped), change.signature)) is False


def test_a_new_replica_has_no_stable_checkpoint_and_a_low_water_mark_of_zero():
    new = replica("c", log_size=8)
    assert new.low_watermark == 0
    assert new.high_watermark == 8
    assert new.stable_checkpoint == ()


def test_the_log_size_is_two_hundred_unless_another_size_is_given():
    assert LOG_SIZE == 200
    assert Replica("c", KEYS["c"], public_keys(), CLIENT_PUBLIC_KEYS).high_watermark == 200


def test_a_backup_accepts_a_pre_prepare_at_the_high_watermark_and_none_above_it():
    backup = replica("c", log_size=8)
    assert backup.handle(pre_prepare(9)) == []
    assert backup.handle(pre_prepare(1_000_000_000)) == []
    assert backup.handle(pre_prepare(8)) == [prepare("c", 8)]


def test_prepares_and_commits_above_the_high_watermark_are_not_kept():
    backup = commit_up_to(replica("d"), 4)
    for sender in ("a", "b", "c"):
        backup.handle(prepare(sender, 9))
        backup.handle(commit(sender, 9))
    for signed in proof(4):
        backup.handle(signed)
    assert backup.high_watermark == 12
    assert backup.handle(pre_prepare(9)) == [prepare("d", 9)]
    assert backup.prepared(9) is False


def test_the_primary_proposes_up_to_the_high_watermark_and_no_further():
    primary = replica("a", log_size=3)
    for sequence_number in (1, 2, 3):
        assert primary.propose(batch(numbered(sequence_number))) == [pre_prepare(sequence_number)]
    assert primary.propose(batch(numbered(4))) == []
    assert primary.propose(batch(numbered(4))) == []
    assert primary.sequence_number == 3


def test_taking_a_checkpoint_multicasts_a_signed_checkpoint():
    backup = commit_up_to(replica("d"), 4)
    assert backup.take_checkpoint(4, STATE) == [checkpoint("d", 4, STATE)]
    assert backup.low_watermark == 0


def test_a_checkpoint_cannot_be_taken_beyond_what_was_committed():
    backup = commit_up_to(replica("d"), 3)
    with pytest.raises(ValueError):
        backup.take_checkpoint(4, STATE)
    assert backup.take_checkpoint(3, STATE) == [checkpoint("d", 3, STATE)]


def test_a_checkpoint_is_stable_once_a_quorum_counting_the_replica_itself_signed_the_same_one():
    backup = commit_up_to(replica("d"), 4)
    backup.take_checkpoint(4, STATE)
    assert backup.handle(checkpoint("a")) == []
    assert backup.low_watermark == 0
    assert backup.handle(checkpoint("b")) == []
    assert backup.low_watermark == 4
    assert backup.high_watermark == 12
    assert set(backup.stable_checkpoint) == {checkpoint("a"), checkpoint("b"), checkpoint("d")}
    assert isinstance(backup.stable_checkpoint, tuple)


def test_a_checkpoint_is_stable_when_the_replicas_own_is_the_last_to_come():
    backup = commit_up_to(replica("d"), 4)
    backup.handle(checkpoint("a"))
    backup.handle(checkpoint("c"))
    assert backup.low_watermark == 0
    backup.take_checkpoint(4, STATE)
    assert backup.low_watermark == 4
    assert set(backup.stable_checkpoint) == {checkpoint("a"), checkpoint("c"), checkpoint("d")}


def test_a_checkpoint_is_stable_without_the_replicas_own_when_a_quorum_of_others_signed_it():
    backup = commit_up_to(replica("d"), 4)
    for signed in proof(4):
        backup.handle(signed)
    assert backup.low_watermark == 4
    assert set(backup.stable_checkpoint) == set(proof(4))


def test_seven_replicas_need_five_checkpoints():
    backup = replica("g", size=7)
    for sender in ("a", "b", "c", "d"):
        backup.handle(checkpoint(sender))
    assert backup.low_watermark == 0
    backup.handle(checkpoint("e"))
    assert backup.low_watermark == 4


def test_checkpoints_with_different_digests_do_not_add_up():
    backup = commit_up_to(replica("d"), 4)
    backup.take_checkpoint(4, STATE)
    backup.handle(checkpoint("a", 4, OTHER_STATE))
    backup.handle(checkpoint("b", 4, OTHER_STATE))
    assert backup.low_watermark == 0
    backup.handle(checkpoint("c", 4, STATE))
    assert backup.low_watermark == 0


def test_checkpoints_for_different_sequence_numbers_do_not_add_up():
    backup = replica("d")
    backup.handle(checkpoint("a", 4))
    backup.handle(checkpoint("b", 8))
    backup.handle(checkpoint("c", 12))
    assert backup.low_watermark == 0


def test_the_same_checkpoint_many_times_counts_once():
    backup = replica("d")
    for _ in range(4):
        backup.handle(checkpoint("a"))
    backup.handle(checkpoint("b"))
    assert backup.low_watermark == 0


def test_a_checkpoint_that_is_not_honestly_signed_does_not_count():
    backup = replica("d")
    backup.handle(checkpoint("a"))
    backup.handle(checkpoint("b"))
    assert backup.handle(forged(Checkpoint("c", 4, STATE), "a")) == []
    assert backup.handle(SignedMessage(Checkpoint("c", 4, STATE), b"\x00" * 64)) == []
    assert backup.handle(checkpoint("z")) == []
    assert backup.low_watermark == 0


def test_an_older_checkpoint_from_a_replica_does_not_replace_its_newer_one():
    backup = replica("d")
    backup.handle(checkpoint("a", 8))
    backup.handle(checkpoint("a", 4))
    backup.handle(checkpoint("b", 4))
    backup.handle(checkpoint("c", 4))
    assert backup.low_watermark == 0
    backup.handle(checkpoint("b", 8))
    backup.handle(checkpoint("c", 8))
    assert backup.low_watermark == 8


def test_a_newer_checkpoint_from_a_replica_replaces_its_older_one():
    backup = replica("d")
    backup.handle(checkpoint("a", 4, OTHER_STATE))
    backup.handle(checkpoint("a", 8))
    backup.handle(checkpoint("b", 8))
    backup.handle(checkpoint("c", 8))
    assert backup.low_watermark == 8


def test_a_stable_checkpoint_moves_the_water_marks_up():
    backup = with_stable_checkpoint("d", 4)
    assert backup.handle(pre_prepare(13)) == []
    assert backup.handle(pre_prepare(12)) == [prepare("d", 12)]


def test_nothing_at_or_below_a_stable_checkpoint_is_accepted_any_more():
    backup = with_stable_checkpoint("d", 4)
    assert backup.handle(pre_prepare(4, request=numbered(99))) == []
    assert backup.handle(prepare("b", 3)) == []
    assert backup.handle(commit("b", 3)) == []
    assert backup.handle(checkpoint("c", 4)) == []
    assert backup.handle(checkpoint("c", 2)) == []
    assert backup.take_checkpoint(4, STATE) == []
    assert backup.take_checkpoint(2, STATE) == []
    assert backup.low_watermark == 4
    assert set(backup.stable_checkpoint) == set(proof(4))


def test_what_lies_below_a_stable_checkpoint_counts_as_committed():
    backup = with_stable_checkpoint("d", 4)
    assert backup.commit_index == 4
    assert all(backup.committed_local(sequence_number) for sequence_number in (1, 2, 3, 4))
    assert backup.committed_local(5) is False


def test_a_stable_checkpoint_throws_away_the_certificates_below_it():
    backup = commit_up_to(replica("d"), 6)
    before = backup.start_view_change()[0].message
    assert [each.pre_prepare.message.sequence_number for each in before.prepared] == [1, 2, 3, 4, 5, 6]
    backup = commit_up_to(replica("d"), 6)
    for signed in proof(4):
        backup.handle(signed)
    after = backup.start_view_change()[0].message
    assert [each.pre_prepare.message.sequence_number for each in after.prepared] == [5, 6]
    assert set(after.checkpoint) == set(proof(4))


def test_what_was_committed_above_a_stable_checkpoint_is_kept():
    backup = commit_up_to(replica("d"), 6)
    for signed in proof(4):
        backup.handle(signed)
    assert backup.commit_index == 6
    assert [backup.requests_at(5), backup.requests_at(6)] == [(numbered(5),), (numbered(6),)]


def test_a_replica_that_fell_behind_jumps_to_a_stable_checkpoint():
    behind = commit_up_to(replica("d"), 1)
    for signed in proof(4):
        behind.handle(signed)
    assert behind.low_watermark == 4
    assert behind.commit_index == 4
    assert behind.committed_local(4) is True


def test_a_replica_that_jumped_goes_on_from_the_checkpoint():
    behind = replica("d")
    for signed in proof(4):
        behind.handle(signed)
    commit_up_to(behind, 6)
    assert [behind.requests_at(5), behind.requests_at(6)] == [(numbered(5),), (numbered(6),)]


def test_a_replica_that_jumped_commits_at_once_what_it_already_held_above_the_checkpoint():
    behind = replica("d")
    behind.handle(pre_prepare(5))
    behind.handle(prepare("b", 5))
    behind.handle(commit("a", 5))
    behind.handle(commit("b", 5))
    assert behind.committed_local(5) is True
    assert behind.commit_index == 0
    for signed in proof(4):
        behind.handle(signed)
    assert behind.commit_index == 5


def test_a_primary_that_fell_behind_numbers_its_next_request_after_the_checkpoint():
    primary = replica("a")
    primary.propose(batch(numbered(1)))
    for signed in proof(4, senders=("b", "c", "d")):
        primary.handle(signed)
    assert primary.propose(batch(numbered(5))) == [pre_prepare(5)]


def test_a_later_checkpoint_replaces_an_earlier_stable_one():
    backup = with_stable_checkpoint("d", 4)
    commit_up_to(backup, 8)
    for signed in proof(8, "state after eight"):
        backup.handle(signed)
    assert backup.low_watermark == 8
    assert backup.high_watermark == 16
    assert set(backup.stable_checkpoint) == set(proof(8, "state after eight"))


def test_a_view_change_carries_the_stable_checkpoint_as_proof():
    backup = with_stable_checkpoint("d", 4)
    message = backup.start_view_change()[0].message
    assert set(message.checkpoint) == set(proof(4))
    assert message.prepared == ()


def test_the_next_primary_proposes_again_only_what_lies_above_the_latest_stable_checkpoint():
    primary = replica("b")
    primary.handle(view_change("c", certificates=[certificate(3), certificate(6)]))
    announced = the_new_view(primary.handle(view_change("d", certificates=[certificate(7)], stable=proof(4))))
    assert announced.pre_prepares == (
        pre_prepare(5, 1, NOTHING),
        pre_prepare(6, 1, numbered(6)),
        pre_prepare(7, 1, numbered(7)),
    )


def test_the_next_primary_takes_over_a_stable_checkpoint_it_did_not_have():
    primary = replica("b")
    primary.handle(view_change("c", stable=proof(4)))
    primary.handle(view_change("d", certificates=[certificate(6)], stable=proof(4)))
    assert primary.low_watermark == 4
    assert primary.commit_index == 4
    assert set(primary.stable_checkpoint) == set(proof(4))
    assert primary.propose(batch(numbered(7))) == [pre_prepare(7, 1)]


def test_the_latest_of_several_stable_checkpoints_wins():
    primary = replica("b", log_size=16)
    primary.handle(view_change("c", certificates=[certificate(5), certificate(9)], stable=proof(4)))
    announced = the_new_view(primary.handle(view_change("d", stable=proof(8, "state after eight"))))
    assert announced.pre_prepares == (pre_prepare(9, 1, numbered(9)),)
    assert primary.low_watermark == 8


def test_a_next_primary_with_only_a_checkpoint_to_go_on_numbers_after_it():
    primary = replica("b")
    primary.handle(view_change("c", stable=proof(4)))
    announced = the_new_view(primary.handle(view_change("d")))
    assert announced.pre_prepares == ()
    assert primary.propose(batch(numbered(5))) == [pre_prepare(5, 1)]


def bad_view_changes():
    return {
        "a checkpoint signed by one replica too few": view_change("c", stable=proof(senders=("a", "b"))),
        "a checkpoint signed twice by the same replica": view_change("c", stable=proof(senders=("a", "b", "b"))),
        "a checkpoint with two digests": view_change("c", stable=proof(senders=("a", "b")) + proof(4, OTHER_STATE, ("d",))),
        "a checkpoint with two sequence numbers": view_change("c", stable=proof(senders=("a", "b")) + proof(8, STATE, ("d",))),
        "a checkpoint with a forged signature": view_change("c", stable=proof(senders=("a", "b")) + (forged(Checkpoint("d", 4, STATE), "c"),)),
        "a checkpoint signed by a stranger": view_change("c", stable=proof(senders=("a", "b", "z"))),
        "prepares in place of a checkpoint": view_change("c", stable=(prepare("a", 4), prepare("b", 4), prepare("d", 4))),
        "a checkpoint for sequence number zero": view_change("c", stable=proof(0)),
        "a certificate at its own checkpoint": view_change("c", certificates=[certificate(4)], stable=proof(4)),
        "a certificate below its own checkpoint": view_change("c", certificates=[certificate(2)], stable=proof(4)),
        "a certificate above its own log_size": view_change("c", certificates=[certificate(13)], stable=proof(4)),
        "a certificate above the log_size with no checkpoint": view_change("c", certificates=[certificate(9)]),
        "a certificate far beyond any log_size": view_change("c", certificates=[certificate(1_000_000_000)]),
    }


@pytest.mark.parametrize("reason", bad_view_changes())
def test_the_next_primary_does_not_count_a_view_change_with(reason):
    primary = replica("b", log_size=8)
    assert primary.handle(bad_view_changes()[reason]) == []
    assert primary.handle(view_change("d")) == []
    assert primary.view == 0
    announced = the_new_view(primary.handle(view_change("a")))
    assert announced.pre_prepares == ()
    assert primary.low_watermark == 0


def test_a_certificate_at_its_high_water_mark_is_still_good():
    primary = replica("b", log_size=8)
    primary.handle(view_change("c", certificates=[certificate(12)], stable=proof(4)))
    announced = the_new_view(primary.handle(view_change("d")))
    assert [signed.message.sequence_number for signed in announced.pre_prepares] == [5, 6, 7, 8, 9, 10, 11, 12]
    assert announced.pre_prepares[-1] == pre_prepare(12, 1, numbered(12))


def test_a_backup_takes_over_the_stable_checkpoint_a_new_view_proves():
    backup = replica("d")
    changes = [view_change("a"), view_change("b", stable=proof(4)), view_change("c", certificates=[certificate(5)], stable=proof(4))]
    assert backup.handle(new_view(changes, [(5, numbered(5))])) == [prepare("d", 5, 1)]
    assert backup.view == 1
    assert backup.low_watermark == 4
    assert backup.commit_index == 4
    assert set(backup.stable_checkpoint) == set(proof(4))


def test_a_backup_with_a_later_stable_checkpoint_skips_what_a_new_view_proposes_below_it():
    backup = with_stable_checkpoint("d", 4)
    changes = [view_change("a", certificates=[certificate(2), certificate(5)]), view_change("b"), view_change("c")]
    proposals = [(1, NOTHING), (2, numbered(2)), (3, NOTHING), (4, NOTHING), (5, numbered(5))]
    assert backup.handle(new_view(changes, proposals)) == [prepare("d", 5, 1)]
    assert backup.view == 1
    assert backup.low_watermark == 4
    assert backup.commit_index == 4


def test_a_stable_checkpoint_taken_over_from_a_new_view_is_not_replaced_by_an_older_one():
    backup = replica("d", log_size=16)
    changes = [view_change("a"), view_change("b"), view_change("c", stable=proof(8, "state after eight"))]
    backup.handle(new_view(changes))
    assert backup.low_watermark == 8
    for signed in proof(4):
        backup.handle(signed)
    assert backup.low_watermark == 8
    assert set(backup.stable_checkpoint) == set(proof(8, "state after eight"))


def bad_new_views():
    with_checkpoint = [view_change("a"), view_change("b", stable=proof(4)), view_change("c", certificates=[certificate(6)], stable=proof(4))]
    return {
        "it proposes from one again though a checkpoint is stable": new_view(
            with_checkpoint, [(number, NOTHING) for number in (1, 2, 3, 4, 5)] + [(6, numbered(6))]
        ),
        "it leaves the gap above the checkpoint unfilled": new_view(with_checkpoint, [(6, numbered(6))]),
        "it proposes nothing though a request is prepared above the checkpoint": new_view(with_checkpoint, []),
        "one view change holds a checkpoint that proves nothing": new_view(
            [view_change("a"), view_change("b"), view_change("c", stable=proof(senders=("a", "b")))]
        ),
    }


@pytest.mark.parametrize("reason", bad_new_views())
def test_a_backup_refuses_a_new_view_when(reason):
    backup = replica("d")
    assert backup.handle(bad_new_views()[reason]) == []
    assert backup.view == 0
    assert backup.low_watermark == 0
    changes = [view_change("a"), view_change("b", stable=proof(4)), view_change("c", certificates=[certificate(6)], stable=proof(4))]
    assert backup.handle(new_view(changes, [(5, NOTHING), (6, numbered(6))])) == [prepare("d", 5, 1, NOTHING), prepare("d", 6, 1)]


def test_checkpoints_go_on_working_in_a_new_view():
    backup = replica("d")
    backup.handle(new_view([view_change("a"), view_change("b"), view_change("c")]))
    commit_up_to(backup, 4, view=1)
    backup.take_checkpoint(4, STATE)
    backup.handle(checkpoint("a"))
    backup.handle(checkpoint("c"))
    assert backup.low_watermark == 4
    assert backup.handle(pre_prepare(12, 1)) == [prepare("d", 12, 1)]
