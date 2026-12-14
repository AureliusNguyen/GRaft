"""When the primary is replaced, the next primary proves with signed messages what was prepared before, and every request that may have been committed keeps its sequence number in the new view."""

import dataclasses

import pytest

from graft.pbft.messages import Commit, NewView, PreparedCertificate, PrePrepare, Prepare, Request, ViewChange
from graft.pbft.replica import NULL_REQUEST, Replica
from graft.signing import SignedMessage, Signer, Verifier, digest, generate_private_key, public_key_of
from tests.pbft_samples import CLIENT_PUBLIC_KEYS, signed_request

IDS = ("a", "b", "c", "d", "e", "f", "g")
KEYS = {replica_id: generate_private_key() for replica_id in IDS + ("z",)}
REQUEST = signed_request({"op": "set", "key": "x", "value": 1}, 1, "c1")
OTHER = signed_request({"op": "set", "key": "x", "value": 2}, 1, "c1")
THIRD = signed_request({"op": "delete", "key": "y"}, 2, "c2")


def public_keys(size=4):
    return {replica_id: public_key_of(KEYS[replica_id]) for replica_id in IDS[:size]}


def replica(replica_id, size=4):
    return Replica(replica_id, KEYS[replica_id], public_keys(size), CLIENT_PUBLIC_KEYS)


def sign(message):
    return Signer(message.sender, KEYS[message.sender]).sign(message)


def forged(message, signer_id):
    return SignedMessage(message, Signer(signer_id, KEYS[signer_id]).sign(dataclasses.replace(message, sender=signer_id)).signature)


def primary_of(view, size=4):
    return IDS[view % size]


def pre_prepare(request=REQUEST, sequence_number=1, view=0, sender=None):
    sender = sender or primary_of(view)
    return sign(PrePrepare(sender=sender, view=view, sequence_number=sequence_number, digest=digest(request), request=request))


def prepare(sender, request=REQUEST, sequence_number=1, view=0):
    return sign(Prepare(sender=sender, view=view, sequence_number=sequence_number, digest=digest(request)))


def commit(sender, request=REQUEST, sequence_number=1, view=0):
    return sign(Commit(sender=sender, view=view, sequence_number=sequence_number, digest=digest(request)))


def certificate(request=REQUEST, sequence_number=1, view=0, senders=None):
    senders = senders or [replica_id for replica_id in IDS[:4] if replica_id != primary_of(view)][:2]
    prepares = tuple(prepare(sender, request, sequence_number, view) for sender in senders)
    return PreparedCertificate(pre_prepare(request, sequence_number, view), prepares)


def view_change(sender, view=1, certificates=()):
    return sign(ViewChange(sender=sender, view=view, prepared=tuple(certificates)))


def new_view(view_changes, proposals=(), view=1, sender=None):
    sender = sender or primary_of(view)
    pre_prepares = tuple(pre_prepare(request, number, view, sender) for number, request in proposals)
    return sign(NewView(sender=sender, view=view, view_changes=tuple(view_changes), pre_prepares=pre_prepares))


def three_view_changes(view=1, certificates=()):
    return [view_change("b", view, certificates), view_change("c", view), view_change("d", view)]


def prepared_backup(replica_id="c", request=REQUEST, sequence_number=1):
    backup = replica(replica_id)
    backup.handle(pre_prepare(request, sequence_number))
    backup.handle(prepare("b" if replica_id != "b" else "d", request, sequence_number))
    assert backup.prepared(sequence_number)
    return backup


def committed_backup(replica_id="d"):
    backup = prepared_backup(replica_id)
    backup.handle(commit("a"))
    backup.handle(commit("b"))
    assert backup.commit_index == 1
    return backup


def the_new_view(messages):
    found = [signed for signed in messages if isinstance(signed.message, NewView)]
    assert len(found) == 1
    return found[0].message


def senders_of(signed_messages):
    return sorted(signed.message.sender for signed in signed_messages)


def assert_is_a_certificate_for(found, request, sequence_number, view=0):
    assert isinstance(found, PreparedCertificate)
    assert found.pre_prepare == pre_prepare(request, sequence_number, view)
    senders = senders_of(found.prepares)
    assert len(senders) == len(set(senders)) >= 2
    assert primary_of(view) not in senders
    for signed in found.prepares:
        assert signed == prepare(signed.message.sender, request, sequence_number, view)


def test_the_null_request_does_nothing_and_belongs_to_nobody():
    assert NULL_REQUEST == SignedMessage(Request(operation=None, timestamp=0, client=""), b"")


def test_a_view_change_and_a_new_view_expose_their_parts():
    proof = certificate()
    change = ViewChange(sender="c", view=1, prepared=(proof,))
    assert (change.sender, change.view, change.prepared) == ("c", 1, (proof,))
    assert (proof.pre_prepare, proof.prepares) == (pre_prepare(), (prepare("b"), prepare("c")))
    signed = pre_prepare(view=1)
    announced = NewView(sender="b", view=1, view_changes=(sign(change),), pre_prepares=(signed,))
    assert (announced.sender, announced.view, announced.view_changes, announced.pre_prepares) == ("b", 1, (sign(change),), (signed,))
    with pytest.raises(dataclasses.FrozenInstanceError):
        change.view = 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        announced.view = 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        proof.prepares = ()


def test_a_view_change_and_a_new_view_can_be_signed_and_checked():
    verifier = Verifier(public_keys())
    change = view_change("c", 1, [certificate()])
    announced = new_view(three_view_changes(certificates=[certificate()]), [(1, REQUEST)])
    assert verifier.verify(change) is True
    assert verifier.verify(announced) is True
    assert verifier.verify(SignedMessage(dataclasses.replace(change.message, view=2), change.signature)) is False
    assert verifier.verify(SignedMessage(dataclasses.replace(announced.message, pre_prepares=()), announced.signature)) is False


def test_the_signature_on_a_view_change_covers_the_certificates_inside_it():
    verifier = Verifier(public_keys())
    change = view_change("c", 1, [certificate(REQUEST)])
    for swapped in (certificate(OTHER), certificate(REQUEST, senders=["b", "d"]), certificate(REQUEST, sequence_number=2)):
        assert verifier.verify(SignedMessage(dataclasses.replace(change.message, prepared=(swapped,)), change.signature)) is False
    assert verifier.verify(SignedMessage(dataclasses.replace(change.message, prepared=()), change.signature)) is False


def test_a_new_replica_is_not_changing_views():
    assert replica("c").in_view_change is False


@pytest.mark.parametrize("view, primary", [(0, "a"), (1, "b"), (2, "c"), (3, "d"), (4, "a"), (9, "b")])
def test_the_primary_of_a_view_goes_round_the_replicas(view, primary):
    assert replica("c").primary_of(view) == primary


def test_starting_a_view_change_moves_to_the_next_view_and_multicasts_a_signed_view_change():
    backup = replica("c")
    assert backup.start_view_change() == [view_change("c", 1)]
    assert backup.view == 1
    assert backup.in_view_change is True
    assert backup.primary == "b"


def test_starting_a_view_change_again_moves_one_view_further():
    backup = replica("d")
    backup.start_view_change()
    assert backup.start_view_change() == [view_change("d", 2)]
    assert backup.view == 2
    assert backup.primary == "c"


def test_a_view_change_carries_a_certificate_for_a_prepared_request():
    backup = prepared_backup("c")
    sent = backup.start_view_change()
    assert len(sent) == 1
    message = sent[0].message
    assert (message.sender, message.view) == ("c", 1)
    assert Verifier(public_keys()).verify(sent[0]) is True
    assert len(message.prepared) == 1
    assert_is_a_certificate_for(message.prepared[0], REQUEST, 1)


def test_a_certificate_leaves_out_prepares_for_another_request():
    backup = replica("c")
    backup.handle(pre_prepare())
    backup.handle(prepare("d", OTHER))
    backup.handle(prepare("b"))
    message = backup.start_view_change()[0].message
    assert_is_a_certificate_for(message.prepared[0], REQUEST, 1)


def test_a_view_change_carries_no_certificate_for_a_request_that_was_only_pre_prepared():
    backup = replica("c")
    backup.handle(pre_prepare())
    assert backup.start_view_change() == [view_change("c", 1)]


def test_a_view_change_carries_its_certificates_in_the_order_of_their_sequence_numbers():
    backup = replica("c")
    for sequence_number, request in ((3, THIRD), (1, REQUEST), (2, OTHER)):
        backup.handle(pre_prepare(request, sequence_number))
        backup.handle(prepare("d", request, sequence_number))
    message = backup.start_view_change()[0].message
    assert len(message.prepared) == 3
    for position, request in enumerate((REQUEST, OTHER, THIRD)):
        assert_is_a_certificate_for(message.prepared[position], request, position + 1)


def test_the_primary_also_keeps_a_certificate_for_what_it_prepared():
    primary = replica("a")
    primary.propose(REQUEST)
    primary.handle(prepare("b"))
    primary.handle(prepare("c"))
    message = primary.start_view_change()[0].message
    assert len(message.prepared) == 1
    assert_is_a_certificate_for(message.prepared[0], REQUEST, 1)


def test_a_committed_request_is_still_reported_as_prepared():
    backup = committed_backup("d")
    message = backup.start_view_change()[0].message
    assert len(message.prepared) == 1
    assert_is_a_certificate_for(message.prepared[0], REQUEST, 1)


def test_a_replica_changing_views_accepts_nothing_from_the_old_view():
    backup = replica("c")
    backup.start_view_change()
    assert backup.handle(pre_prepare(view=0)) == []
    assert backup.handle(prepare("d", view=0)) == []
    assert backup.handle(commit("d", view=0)) == []
    assert backup.prepared(1) is False


def test_a_replica_changing_views_accepts_no_pre_prepare_before_the_new_view_is_announced():
    backup = replica("c")
    backup.start_view_change()
    assert backup.handle(pre_prepare(view=1)) == []
    assert backup.handle(new_view(three_view_changes())) == []
    assert backup.handle(pre_prepare(view=1)) == [prepare("c", view=1)]


def test_a_replica_changing_views_does_not_propose():
    waiting = replica("b")
    waiting.start_view_change()
    assert waiting.primary == "b"
    assert waiting.propose(REQUEST) == []


def test_what_was_prepared_in_the_old_view_is_not_prepared_in_the_new_one():
    backup = prepared_backup("c")
    backup.start_view_change()
    assert backup.prepared(1) is False
    assert backup.committed_local(1) is False


def test_what_was_committed_stays_committed_through_a_view_change():
    backup = committed_backup("d")
    backup.start_view_change()
    assert backup.commit_index == 1
    assert backup.committed_local(1) is True
    assert backup.request_at(1) == REQUEST
    backup.start_view_change()
    assert backup.commit_index == 1
    assert backup.request_at(1) == REQUEST


def test_the_next_primary_announces_the_new_view_once_a_quorum_wants_it_counting_itself():
    primary = replica("b")
    assert primary.handle(view_change("c")) == []
    assert primary.view == 0
    sent = primary.handle(view_change("d"))
    assert len(sent) == 1
    assert Verifier(public_keys()).verify(sent[0]) is True
    announced = the_new_view(sent)
    assert (announced.sender, announced.view, announced.pre_prepares) == ("b", 1, ())
    assert senders_of(announced.view_changes) == ["b", "c", "d"]
    assert set(announced.view_changes) == {view_change("b"), view_change("c"), view_change("d")}
    assert primary.view == 1
    assert primary.in_view_change is False
    assert primary.primary == "b"


def test_the_next_primary_that_started_the_view_change_itself_announces_just_the_same():
    primary = replica("b")
    assert primary.start_view_change() == [view_change("b")]
    assert primary.handle(view_change("a")) == []
    announced = the_new_view(primary.handle(view_change("d")))
    assert senders_of(announced.view_changes) == ["a", "b", "d"]
    assert primary.in_view_change is False


def test_the_next_primary_that_starts_after_one_view_change_came_in_still_needs_one_more():
    primary = replica("b")
    assert primary.handle(view_change("c")) == []
    assert primary.start_view_change() == [view_change("b")]
    announced = the_new_view(primary.handle(view_change("a")))
    assert senders_of(announced.view_changes) == ["a", "b", "c"]


def test_the_same_view_change_twice_counts_once():
    primary = replica("b")
    assert primary.handle(view_change("c")) == []
    assert primary.handle(view_change("c")) == []
    assert primary.view == 0
    assert primary.in_view_change is False


def test_seven_replicas_need_five_view_changes_counting_the_primarys_own():
    primary = replica("b", size=7)
    for sender in ("c", "d"):
        assert primary.handle(view_change(sender)) == []
    assert primary.handle(view_change("e")) == [view_change("b")]
    announced = the_new_view(primary.handle(view_change("g")))
    assert senders_of(announced.view_changes) == ["b", "c", "d", "e", "g"]


def test_a_replica_that_is_not_the_next_primary_does_not_announce_the_view():
    backup = replica("c")
    assert backup.handle(view_change("a")) == []
    assert backup.handle(view_change("b")) == [view_change("c")]
    assert backup.handle(view_change("d")) == []
    assert backup.view == 1
    assert backup.in_view_change is True


def test_the_primary_of_a_later_view_can_announce_it_straight_from_an_earlier_view():
    primary = replica("c")
    primary.handle(view_change("a", view=2))
    announced = the_new_view(primary.handle(view_change("d", view=2)))
    assert (announced.sender, announced.view) == ("c", 2)
    assert set(announced.view_changes) == {view_change("a", 2), view_change("c", 2), view_change("d", 2)}
    assert primary.view == 2


def test_view_changes_for_different_views_do_not_add_up():
    primary = replica("c")
    assert primary.handle(view_change("a", view=2)) == []
    assert primary.handle(view_change("b", view=6)) == [view_change("c", view=2)]
    assert primary.view == 2
    assert primary.in_view_change is True
    announced = the_new_view(primary.handle(view_change("a", view=6)))
    assert announced.view == 6
    assert senders_of(announced.view_changes) == ["a", "b", "c"]


def test_an_older_view_change_does_not_replace_a_newer_one_from_the_same_replica():
    primary = replica("c")
    primary.handle(view_change("a", view=6))
    primary.handle(view_change("a", view=2))
    assert primary.handle(view_change("b", view=2)) == [view_change("c", view=2)]
    assert primary.in_view_change is True
    announced = the_new_view(primary.handle(view_change("b", view=6)))
    assert announced.view == 6


def test_a_view_change_for_the_view_a_primary_already_announced_is_ignored():
    primary = replica("b")
    primary.handle(view_change("c"))
    primary.handle(view_change("d"))
    assert primary.handle(view_change("a")) == []
    assert primary.view == 1


def test_a_view_change_for_a_view_already_left_behind_is_ignored():
    primary = replica("b")
    primary.start_view_change()
    primary.start_view_change()
    assert primary.handle(view_change("c", view=1)) == []
    assert primary.handle(view_change("d", view=1)) == []
    assert primary.view == 2
    assert primary.in_view_change is True


def test_a_view_change_that_is_not_honestly_signed_does_not_count():
    primary = replica("b")
    primary.handle(view_change("c"))
    assert primary.handle(forged(ViewChange("d", 1, ()), "a")) == []
    assert primary.handle(SignedMessage(ViewChange("d", 1, ()), b"\x00" * 64)) == []
    assert primary.handle(view_change("z")) == []
    assert primary.view == 0


def bad_certificates():
    good = certificate()
    lying_pre_prepare = sign(PrePrepare(sender="a", view=0, sequence_number=1, digest=digest(OTHER), request=REQUEST))
    return {
        "one prepare too few": [PreparedCertificate(good.pre_prepare, (prepare("b"),))],
        "no prepares": [PreparedCertificate(good.pre_prepare, ())],
        "a prepare from the primary of that view": [PreparedCertificate(good.pre_prepare, (prepare("a"), prepare("b")))],
        "the same prepare twice": [PreparedCertificate(good.pre_prepare, (prepare("b"), prepare("b")))],
        "a prepare for another request": [PreparedCertificate(good.pre_prepare, (prepare("b"), prepare("c", OTHER)))],
        "a prepare for another sequence number": [PreparedCertificate(good.pre_prepare, (prepare("b"), prepare("c", sequence_number=2)))],
        "a prepare for another view": [PreparedCertificate(good.pre_prepare, (prepare("b"), prepare("c", view=1)))],
        "a forged prepare": [PreparedCertificate(good.pre_prepare, (prepare("b"), forged(prepare("c").message, "d")))],
        "a prepare from a stranger": [PreparedCertificate(good.pre_prepare, (prepare("b"), prepare("z")))],
        "commits in place of prepares": [PreparedCertificate(good.pre_prepare, (commit("b"), commit("c")))],
        "a pre-prepare from a replica that was not the primary": [
            PreparedCertificate(pre_prepare(sender="c"), (prepare("b"), prepare("d")))
        ],
        "a forged pre-prepare": [PreparedCertificate(forged(good.pre_prepare.message, "c"), good.prepares)],
        "a pre-prepare whose digest does not fit its request": [
            PreparedCertificate(lying_pre_prepare, (prepare("b", OTHER), prepare("c", OTHER)))
        ],
        "a prepare in place of the pre-prepare": [PreparedCertificate(prepare("b"), good.prepares)],
        "a certificate from the view being entered": [certificate(view=1, senders=["c", "d"])],
        "a certificate from a later view": [certificate(view=2, senders=["a", "d"])],
        "a sequence number below one": [certificate(sequence_number=0)],
        "two certificates for one sequence number": [certificate(REQUEST), certificate(REQUEST)],
        "something that is not a certificate": [good.pre_prepare],
        "nothing where a certificate should be": [None],
        "one bad certificate next to a good one": [certificate(REQUEST, 1), PreparedCertificate(pre_prepare(OTHER, 2), ())],
    }


@pytest.mark.parametrize("reason", bad_certificates())
def test_a_view_change_with_a_bad_certificate_does_not_count(reason):
    primary = replica("b")
    assert primary.handle(view_change("c", 1, bad_certificates()[reason])) == []
    assert primary.handle(view_change("d")) == []
    assert primary.view == 0
    announced = the_new_view(primary.handle(view_change("a")))
    assert senders_of(announced.view_changes) == ["a", "b", "d"]
    assert announced.pre_prepares == ()


def test_the_next_primary_proposes_again_what_any_view_change_shows_as_prepared():
    primary = replica("b")
    primary.handle(view_change("c", 1, [certificate(REQUEST, 1)]))
    sent = primary.handle(view_change("d"))
    announced = the_new_view(sent)
    assert announced.pre_prepares == (pre_prepare(REQUEST, 1, view=1),)
    assert len(sent) == 1
    assert primary.prepared(1) is False


def test_the_next_primary_proposes_again_what_it_prepared_itself():
    primary = prepared_backup("b")
    primary.handle(view_change("c"))
    announced = the_new_view(primary.handle(view_change("d")))
    assert announced.pre_prepares == (pre_prepare(REQUEST, 1, view=1),)
    assert_is_a_certificate_for([signed for signed in announced.view_changes if signed.message.sender == "b"][0].message.prepared[0], REQUEST, 1)


def test_the_next_primary_fills_a_gap_with_the_null_request():
    primary = replica("b")
    primary.handle(view_change("c", 1, [certificate(REQUEST, 3)]))
    announced = the_new_view(primary.handle(view_change("d", 1, [certificate(OTHER, 5)])))
    assert announced.pre_prepares == (
        pre_prepare(NULL_REQUEST, 1, view=1),
        pre_prepare(NULL_REQUEST, 2, view=1),
        pre_prepare(REQUEST, 3, view=1),
        pre_prepare(NULL_REQUEST, 4, view=1),
        pre_prepare(OTHER, 5, view=1),
    )


@pytest.mark.parametrize("first, second", [("a", "d"), ("d", "a")])
def test_when_two_certificates_disagree_the_one_from_the_later_view_wins(first, second):
    old = certificate(REQUEST, 1, view=0)
    newer = certificate(OTHER, 1, view=1, senders=["a", "c"])
    changes = {"a": view_change("a", 2, [old]), "d": view_change("d", 2, [newer])}
    primary = replica("c")
    primary.handle(changes[first])
    announced = the_new_view(primary.handle(changes[second]))
    assert announced.pre_prepares == (pre_prepare(OTHER, 1, view=2),)


def test_the_next_primary_goes_on_numbering_after_what_it_proposed_again():
    primary = replica("b")
    primary.handle(view_change("c", 1, [certificate(REQUEST, 2)]))
    primary.handle(view_change("d"))
    assert primary.propose(THIRD) == [pre_prepare(THIRD, 3, view=1)]


def test_a_next_primary_with_nothing_to_propose_again_starts_numbering_at_one():
    primary = replica("b")
    primary.handle(view_change("c"))
    primary.handle(view_change("d"))
    assert primary.propose(THIRD) == [pre_prepare(THIRD, 1, view=1)]


def test_the_next_primary_takes_prepares_for_what_it_proposed_again():
    primary = replica("b")
    primary.handle(view_change("c", 1, [certificate(REQUEST, 1)]))
    primary.handle(view_change("d"))
    assert primary.handle(prepare("c", view=1)) == []
    assert primary.handle(prepare("d", view=1)) == [commit("b", view=1)]


def test_a_backup_enters_the_view_a_valid_new_view_announces():
    backup = replica("d")
    assert backup.handle(new_view(three_view_changes())) == []
    assert backup.view == 1
    assert backup.in_view_change is False
    assert backup.primary == "b"


def test_a_backup_that_was_waiting_for_the_new_view_enters_it():
    backup = replica("d")
    backup.start_view_change()
    assert backup.handle(new_view(three_view_changes())) == []
    assert backup.view == 1
    assert backup.in_view_change is False


def test_a_backup_prepares_every_request_the_new_view_proposes_again():
    backup = replica("d")
    changes = three_view_changes(certificates=[certificate(REQUEST, 1), certificate(OTHER, 3)])
    proposals = [(1, REQUEST), (2, NULL_REQUEST), (3, OTHER)]
    sent = backup.handle(new_view(changes, proposals))
    assert sent == [prepare("d", REQUEST, 1, view=1), prepare("d", NULL_REQUEST, 2, view=1), prepare("d", OTHER, 3, view=1)]


def test_prepares_and_commits_for_the_awaited_view_that_came_before_its_announcement_count():
    backup = replica("d")
    backup.start_view_change()
    assert backup.handle(prepare("c", view=1)) == []
    assert backup.handle(commit("b", view=1)) == []
    assert backup.handle(commit("c", view=1)) == []
    sent = backup.handle(new_view(three_view_changes(certificates=[certificate()]), [(1, REQUEST)]))
    assert sent == [prepare("d", view=1), commit("d", view=1)]
    assert backup.commit_index == 1
    assert backup.request_at(1) == REQUEST


def test_a_backup_can_jump_over_a_view_it_never_saw():
    backup = replica("d")
    changes = [view_change(sender, 2) for sender in ("a", "b", "c")]
    assert backup.handle(new_view(changes, view=2)) == []
    assert backup.view == 2
    assert backup.primary == "c"


def test_the_old_primary_follows_the_new_view_too():
    old = replica("a")
    old.propose(REQUEST)
    assert old.handle(new_view(three_view_changes())) == []
    assert old.view == 1
    assert old.propose(OTHER) == []
    assert old.handle(pre_prepare(OTHER, 1, view=1)) == [prepare("a", OTHER, 1, view=1)]


def bad_new_views():
    proof = certificate(REQUEST, 1)
    with_proof = three_view_changes(certificates=[proof])
    plain = three_view_changes()
    gap = three_view_changes(certificates=[certificate(REQUEST, 2)])
    wrong_view_pre_prepare = sign(NewView("b", 1, tuple(with_proof), (pre_prepare(REQUEST, 1, view=2, sender="b"),)))
    wrong_signer_pre_prepare = sign(NewView("b", 1, tuple(with_proof), (pre_prepare(REQUEST, 1, view=1, sender="c"),)))
    lying_digest = sign(PrePrepare(sender="b", view=1, sequence_number=1, digest=digest(OTHER), request=REQUEST))
    return {
        "it comes from a replica that is not the primary of that view": new_view(plain, sender="c"),
        "it comes from the old primary": new_view(plain, sender="a"),
        "it is not honestly signed": forged(new_view(plain).message, "c"),
        "it holds one view change too few": new_view(plain[:2]),
        "it holds no view changes": new_view([]),
        "it holds the same view change twice": new_view([plain[0], plain[1], plain[1]]),
        "one view change is for another view": new_view([plain[0], plain[1], view_change("d", 2)]),
        "one view change is forged": new_view([plain[0], plain[1], forged(ViewChange("d", 1, ()), "b")]),
        "one view change is from a stranger": new_view([plain[0], plain[1], view_change("z")]),
        "one view change holds a bad certificate": new_view(
            [plain[0], plain[1], view_change("d", 1, [PreparedCertificate(proof.pre_prepare, (prepare("b"),))])], [(1, REQUEST)]
        ),
        "it leaves out a prepared request": new_view(with_proof, []),
        "it proposes another request under a prepared sequence number": new_view(with_proof, [(1, OTHER)]),
        "it puts the null request under a prepared sequence number": new_view(with_proof, [(1, NULL_REQUEST)]),
        "it moves a prepared request to another sequence number": new_view(with_proof, [(1, NULL_REQUEST), (2, REQUEST)]),
        "it proposes a request nobody prepared": new_view(plain, [(1, REQUEST)]),
        "it adds a request after the prepared ones": new_view(with_proof, [(1, REQUEST), (2, OTHER)]),
        "it proposes the same request twice": new_view(with_proof, [(1, REQUEST), (1, REQUEST)]),
        "it leaves a gap unfilled": new_view(gap, [(2, REQUEST)]),
        "it fills a gap with something other than the null request": new_view(gap, [(1, OTHER), (2, REQUEST)]),
        "it proposes in the wrong order": new_view(gap, [(2, REQUEST), (1, NULL_REQUEST)]),
        "its pre-prepare is for another view": wrong_view_pre_prepare,
        "its pre-prepare is signed by another replica": wrong_signer_pre_prepare,
        "its pre-prepare is forged": sign(NewView("b", 1, tuple(with_proof), (forged(pre_prepare(REQUEST, 1, view=1).message, "c"),))),
        "its pre-prepare has a digest that does not fit": sign(NewView("b", 1, tuple(with_proof), (lying_digest,))),
        "it holds a prepare in place of a pre-prepare": sign(NewView("b", 1, tuple(with_proof), (prepare("b", view=1),))),
    }


@pytest.mark.parametrize("reason", bad_new_views())
@pytest.mark.parametrize("waiting", [False, True])
def test_a_backup_refuses_a_new_view_when(reason, waiting):
    backup = replica("d")
    if waiting:
        backup.start_view_change()
    assert backup.handle(bad_new_views()[reason]) == []
    assert backup.view == (1 if waiting else 0)
    assert backup.in_view_change is waiting
    assert backup.prepared(1) is False
    good = new_view(three_view_changes(certificates=[certificate(REQUEST, 1)]), [(1, REQUEST)])
    assert backup.handle(good) == [prepare("d", view=1)]


def test_a_new_view_is_followed_only_once():
    backup = replica("d")
    announced = new_view(three_view_changes(certificates=[certificate()]), [(1, REQUEST)])
    assert backup.handle(announced) == [prepare("d", view=1)]
    assert backup.handle(announced) == []
    other = new_view([view_change("a"), view_change("b"), view_change("c")])
    assert backup.handle(other) == []
    assert backup.handle(prepare("c", view=1)) == [commit("d", view=1)]


def test_a_new_view_for_a_view_already_left_behind_is_ignored():
    backup = replica("d")
    backup.start_view_change()
    backup.start_view_change()
    assert backup.handle(new_view(three_view_changes())) == []
    assert backup.view == 2
    assert backup.in_view_change is True


def test_the_primary_ignores_its_own_new_view_coming_back():
    primary = replica("b")
    primary.handle(view_change("c", 1, [certificate()]))
    sent = primary.handle(view_change("d"))
    assert primary.handle(sent[0]) == []
    assert primary.handle(prepare("c", view=1)) == []
    assert primary.handle(prepare("d", view=1)) == [commit("b", view=1)]


def test_in_the_new_view_the_old_primary_can_no_longer_pre_prepare():
    backup = replica("d")
    backup.handle(new_view(three_view_changes()))
    assert backup.handle(pre_prepare(REQUEST, 1, view=0)) == []
    assert backup.handle(pre_prepare(REQUEST, 1, view=1, sender="a")) == []
    assert backup.handle(pre_prepare(OTHER, 1, view=1)) == [prepare("d", OTHER, 1, view=1)]


def test_in_the_new_view_a_prepare_from_the_new_primary_does_not_count_and_one_from_the_old_primary_does():
    backup = replica("d")
    backup.handle(new_view(three_view_changes()))
    backup.handle(pre_prepare(REQUEST, 1, view=1))
    assert backup.handle(prepare("b", view=1)) == []
    assert backup.prepared(1) is False
    assert backup.handle(prepare("a", view=1)) == [commit("d", view=1)]


def test_messages_from_the_old_view_do_not_count_in_the_new_one():
    backup = replica("d")
    backup.handle(new_view(three_view_changes(certificates=[certificate()]), [(1, REQUEST)]))
    assert backup.handle(prepare("c", view=0)) == []
    assert backup.handle(prepare("a", view=0)) == []
    assert backup.prepared(1) is False
    assert backup.handle(prepare("c", view=1)) == [commit("d", view=1)]
    backup.handle(commit("a", view=0))
    backup.handle(commit("c", view=0))
    assert backup.commit_index == 0
    backup.handle(commit("a", view=1))
    backup.handle(commit("c", view=1))
    assert backup.commit_index == 1


def test_a_request_committed_before_the_view_change_is_prepared_again_and_not_committed_twice():
    backup = committed_backup("d")
    sent = backup.handle(new_view(three_view_changes(certificates=[certificate()]), [(1, REQUEST)]))
    assert sent == [prepare("d", view=1)]
    assert backup.commit_index == 1
    assert backup.handle(prepare("c", view=1)) == [commit("d", view=1)]
    backup.handle(commit("b", view=1))
    backup.handle(commit("c", view=1))
    assert backup.commit_index == 1
    assert backup.request_at(1) == REQUEST
    backup.handle(pre_prepare(OTHER, 2, view=1))
    backup.handle(prepare("c", OTHER, 2, view=1))
    backup.handle(commit("b", OTHER, 2, view=1))
    backup.handle(commit("c", OTHER, 2, view=1))
    assert backup.commit_index == 2
    assert [backup.request_at(1), backup.request_at(2)] == [REQUEST, OTHER]


def test_a_certificate_from_the_new_view_replaces_the_one_from_the_old_view():
    backup = prepared_backup("d")
    changes = [view_change("b"), view_change("c"), view_change("a")]
    backup.handle(new_view(changes, []))
    backup.handle(pre_prepare(OTHER, 1, view=1))
    backup.handle(prepare("c", OTHER, 1, view=1))
    message = backup.start_view_change()[0].message
    assert (message.view, len(message.prepared)) == (2, 1)
    assert_is_a_certificate_for(message.prepared[0], OTHER, 1, view=1)


def test_a_replica_alone_changes_views_on_its_own():
    alone = replica("a", size=1)
    alone.propose(REQUEST)
    sent = alone.start_view_change()
    assert alone.view == 1
    assert alone.in_view_change is False
    assert the_new_view(sent).pre_prepares == (pre_prepare(REQUEST, 1, view=1, sender="a"),)
    alone.propose(OTHER)
    assert alone.commit_index == 2
    assert [alone.request_at(1), alone.request_at(2)] == [REQUEST, OTHER]


def test_four_replicas_keep_a_prepared_request_when_the_primary_goes_silent():
    replicas = {replica_id: replica(replica_id) for replica_id in ("b", "c", "d")}
    for each in replicas.values():
        each.handle(pre_prepare())
    replicas["c"].handle(prepare("d"))
    assert replicas["c"].prepared(1)
    in_flight = []
    for replica_id, each in replicas.items():
        in_flight.extend((other, signed) for signed in each.start_view_change() for other in replicas if other != replica_id)
    while in_flight:
        receiver, signed = in_flight.pop(0)
        for answer in replicas[receiver].handle(signed):
            in_flight.extend((other, answer) for other in replicas if other != receiver)
    assert [each.view for each in replicas.values()] == [1, 1, 1]
    assert [each.commit_index for each in replicas.values()] == [1, 1, 1]
    assert [each.request_at(1) for each in replicas.values()] == [REQUEST] * 3
