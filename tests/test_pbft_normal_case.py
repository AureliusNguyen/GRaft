"""With a fixed primary, a PBFT replica takes a request through pre-prepare, prepare and commit, and no lie from one replica can make it commit something else."""

import dataclasses

import pytest

from graft.raft.messages import RequestVote
from graft.pbft.messages import Commit, PrePrepare, Prepare, Request
from graft.pbft.replica import Replica
from graft.signing import SignedMessage, Signer, Verifier, digest, generate_private_key, public_key_of
from tests.pbft_samples import CLIENT_PUBLIC_KEYS, batch, signed_request

IDS = ("a", "b", "c", "d", "e", "f", "g", "h", "i", "j")
KEYS = {replica_id: generate_private_key() for replica_id in IDS + ("z",)}
REQUEST = signed_request({"op": "set", "key": "x", "value": 1}, 1, "c1")
OTHER = signed_request({"op": "set", "key": "x", "value": 2}, 1, "c1")
THIRD = signed_request({"op": "delete", "key": "y"}, 2, "c2")
D = digest(batch(REQUEST))


def public_keys(size=4):
    return {replica_id: public_key_of(KEYS[replica_id]) for replica_id in IDS[:size]}


def replica(replica_id="b", size=4):
    return Replica(replica_id, KEYS[replica_id], public_keys(size), CLIENT_PUBLIC_KEYS)


def sign(message):
    return Signer(message.sender, KEYS[message.sender]).sign(message)


def pre_prepare(request=REQUEST, sequence_number=1, view=0, sender="a"):
    return sign(PrePrepare(sender=sender, view=view, sequence_number=sequence_number, digest=digest(batch(request)), requests=batch(request)))


def prepare(sender, request=REQUEST, sequence_number=1, view=0):
    return sign(Prepare(sender=sender, view=view, sequence_number=sequence_number, digest=digest(batch(request))))


def commit(sender, request=REQUEST, sequence_number=1, view=0):
    return sign(Commit(sender=sender, view=view, sequence_number=sequence_number, digest=digest(batch(request))))


def forged(message, signer_id):
    return SignedMessage(message, Signer(signer_id, KEYS[signer_id]).sign(dataclasses.replace(message, sender=signer_id)).signature)


def prepared_backup(request=REQUEST, sequence_number=1):
    backup = replica("b")
    backup.handle(pre_prepare(request, sequence_number))
    backup.handle(prepare("c", request, sequence_number))
    assert backup.prepared(sequence_number)
    return backup


def test_a_request_exposes_its_parts():
    assert REQUEST.message.operation == {"op": "set", "key": "x", "value": 1}
    assert REQUEST.message.timestamp == 1
    assert REQUEST.message.client == "c1"


def test_a_pre_prepare_exposes_its_parts():
    message = PrePrepare(sender="a", view=2, sequence_number=7, digest=D, requests=batch(REQUEST))
    assert (message.sender, message.view, message.sequence_number, message.digest, message.requests) == ("a", 2, 7, D, (REQUEST,))


@pytest.mark.parametrize("kind", [Prepare, Commit])
def test_a_prepare_and_a_commit_expose_their_parts(kind):
    message = kind(sender="b", view=2, sequence_number=7, digest=D)
    assert (message.sender, message.view, message.sequence_number, message.digest) == ("b", 2, 7, D)


def test_messages_compare_by_value_and_a_prepare_is_not_a_commit():
    assert Prepare("b", 0, 1, D) == Prepare("b", 0, 1, D)
    assert Prepare("b", 0, 1, D) != Prepare("c", 0, 1, D)
    assert Prepare("b", 0, 1, D) != Commit("b", 0, 1, D)
    assert PrePrepare("a", 0, 1, D, (REQUEST,)) == PrePrepare("a", 0, 1, D, (REQUEST,))
    assert Request({"op": "get"}, 1, "c1") == Request({"op": "get"}, 1, "c1")
    assert Request({"op": "get"}, 1, "c1") != Request({"op": "get"}, 2, "c1")


@pytest.mark.parametrize(
    "message", [REQUEST.message, PrePrepare("a", 0, 1, D, (REQUEST,)), Prepare("b", 0, 1, D), Commit("b", 0, 1, D)]
)
def test_messages_are_immutable(message):
    with pytest.raises(dataclasses.FrozenInstanceError):
        message.timestamp = 9


def test_a_digest_is_the_sha256_of_the_signed_request_as_64_hex_characters():
    assert isinstance(D, str) and len(D) == 64
    assert set(D) <= set("0123456789abcdef")


def test_equal_requests_have_the_same_digest_whatever_the_order_of_keys():
    first = signed_request({"op": "set", "key": "x", "value": {"a": 1, "b": 2}}, 1, "c1")
    second = signed_request({"value": {"b": 2, "a": 1}, "key": "x", "op": "set"}, 1, "c1")
    assert digest((first,)) == digest((second,))


@pytest.mark.parametrize(
    "other",
    [
        OTHER,
        signed_request(REQUEST.message.operation, 2, "c1"),
        signed_request(REQUEST.message.operation, 1, "c2"),
        signed_request({"op": "set", "key": "x", "value": "1"}, 1, "c1"),
        signed_request({"op": "set", "key": "x", "value": True}, 1, "c1"),
        signed_request({"op": "set", "key": "x", "value": 1, "extra": None}, 1, "c1"),
        SignedMessage(REQUEST.message, OTHER.signature),
    ],
)
def test_requests_that_differ_in_any_part_have_different_digests(other):
    assert digest((other,)) != D


@pytest.mark.parametrize("message", [PrePrepare("a", 0, 1, D, (REQUEST,)), Prepare("a", 0, 1, D), Commit("a", 0, 1, D)])
def test_every_pbft_message_can_be_signed_and_checked(message):
    signed = sign(message)
    assert Verifier(public_keys()).verify(signed) is True
    assert Verifier(public_keys()).verify(SignedMessage(dataclasses.replace(message, sequence_number=2), signed.signature)) is False
    assert Verifier(public_keys()).verify(SignedMessage(dataclasses.replace(message, view=1), signed.signature)) is False
    assert Verifier(public_keys()).verify(SignedMessage(dataclasses.replace(message, digest=digest(batch(OTHER))), signed.signature)) is False


def test_a_signed_pre_prepare_covers_the_request_inside_it():
    signed = pre_prepare()
    changed = dataclasses.replace(signed.message, requests=(OTHER,))
    assert Verifier(public_keys()).verify(SignedMessage(changed, signed.signature)) is False


def test_a_prepare_signature_cannot_be_used_as_a_commit():
    signed = prepare("b")
    assert Verifier(public_keys()).verify(SignedMessage(Commit("b", 0, 1, D), signed.signature)) is False


def test_a_new_replica_is_in_view_zero_with_nothing_committed():
    new = replica("c")
    assert new.replica_id == "c"
    assert new.view == 0
    assert new.commit_index == 0
    assert new.prepared(1) is False
    assert new.committed_local(1) is False


def test_a_replica_knows_every_replica_in_sorted_order():
    keys = public_keys()
    shuffled = {replica_id: keys[replica_id] for replica_id in ("c", "a", "d", "b")}
    assert Replica("c", KEYS["c"], shuffled, CLIENT_PUBLIC_KEYS).replicas == ["a", "b", "c", "d"]


@pytest.mark.parametrize("replica_id", ["a", "b", "c", "d"])
def test_the_primary_of_view_zero_is_the_first_replica(replica_id):
    assert replica(replica_id).primary == "a"


@pytest.mark.parametrize(
    "size, f, quorum",
    [(1, 0, 1), (2, 0, 2), (3, 0, 2), (4, 1, 3), (5, 1, 4), (6, 1, 4), (7, 2, 5), (8, 2, 6), (9, 2, 6), (10, 3, 7)],
)
def test_the_number_of_liars_tolerated_and_the_quorum_follow_from_the_size(size, f, quorum):
    new = replica("a", size)
    assert new.f == f
    assert new.quorum == quorum


@pytest.mark.parametrize("size", range(1, 11))
def test_two_quorums_always_share_an_honest_replica_and_a_quorum_can_form_without_the_liars(size):
    new = replica("a", size)
    assert 2 * new.quorum - size > new.f
    assert new.quorum <= size - new.f


def test_a_replica_refuses_a_private_key_that_is_not_its_own():
    with pytest.raises(ValueError):
        Replica("b", KEYS["c"], public_keys(), CLIENT_PUBLIC_KEYS)


def test_a_replica_refuses_to_start_when_it_is_not_one_of_the_replicas():
    with pytest.raises(ValueError):
        Replica("z", KEYS["z"], public_keys(), CLIENT_PUBLIC_KEYS)


def test_the_primary_multicasts_a_signed_pre_prepare_for_a_request():
    assert replica("a").propose(batch(REQUEST)) == [pre_prepare(REQUEST, sequence_number=1)]


def test_the_primary_numbers_requests_one_two_three():
    primary = replica("a")
    sent = [primary.propose(batch(request)) for request in (REQUEST, OTHER, THIRD)]
    assert sent == [[pre_prepare(REQUEST, 1)], [pre_prepare(OTHER, 2)], [pre_prepare(THIRD, 3)]]


def test_the_primary_has_not_prepared_its_own_request_on_its_own():
    primary = replica("a")
    primary.propose(batch(REQUEST))
    assert primary.prepared(1) is False
    assert primary.commit_index == 0


def test_a_backup_does_not_propose():
    backup = replica("b")
    assert backup.propose(batch(REQUEST)) == []
    assert backup.prepared(1) is False
    assert backup.handle(pre_prepare(OTHER)) == [prepare("b", OTHER)]


def test_a_replica_alone_commits_a_request_at_once():
    alone = replica("a", size=1)
    alone.propose(batch(REQUEST))
    alone.propose(batch(OTHER))
    assert alone.commit_index == 2
    assert alone.requests_at(1) == batch(REQUEST)
    assert alone.requests_at(2) == batch(OTHER)


def test_a_backup_answers_a_pre_prepare_with_its_own_signed_prepare():
    assert replica("b").handle(pre_prepare()) == [prepare("b")]


def test_a_backup_prepares_under_the_sequence_number_it_was_given():
    assert replica("c").handle(pre_prepare(OTHER, sequence_number=5)) == [prepare("c", OTHER, sequence_number=5)]


def test_a_pre_prepare_alone_is_not_enough_to_be_prepared():
    backup = replica("b")
    backup.handle(pre_prepare())
    assert backup.prepared(1) is False
    assert backup.committed_local(1) is False


def test_a_pre_prepare_with_a_signature_that_is_not_the_primarys_is_refused():
    backup = replica("b")
    message = pre_prepare().message
    assert backup.handle(forged(message, "c")) == []
    assert backup.handle(SignedMessage(message, b"\x00" * 64)) == []
    assert backup.handle(pre_prepare()) == [prepare("b")]


@pytest.mark.parametrize("sender", ["b", "c", "d"])
def test_a_pre_prepare_from_a_replica_that_is_not_the_primary_is_refused(sender):
    backup = replica("b" if sender != "b" else "c")
    assert backup.handle(pre_prepare(sender=sender)) == []
    assert backup.handle(pre_prepare(OTHER)) == [prepare(backup.replica_id, OTHER)]


def test_a_pre_prepare_from_a_stranger_is_refused():
    assert replica("b").handle(pre_prepare(sender="z")) == []


def test_a_pre_prepare_whose_digest_is_not_the_digest_of_its_request_is_refused():
    backup = replica("b")
    lie = sign(PrePrepare(sender="a", view=0, sequence_number=1, digest=digest(batch(OTHER)), requests=batch(REQUEST)))
    assert backup.handle(lie) == []
    assert backup.handle(pre_prepare()) == [prepare("b")]


@pytest.mark.parametrize("request_", [None, "set x 1", {"op": "set"}, 7, ("op", 1, "c1")])
def test_a_pre_prepare_that_does_not_hold_a_request_is_refused_without_an_error(request_):
    backup = replica("b")
    lie = sign(PrePrepare(sender="a", view=0, sequence_number=1, digest=D, requests=batch(request_)))
    assert backup.handle(lie) == []
    assert backup.handle(pre_prepare()) == [prepare("b")]


@pytest.mark.parametrize("view", [1, 2, -1])
def test_a_pre_prepare_for_another_view_is_refused(view):
    backup = replica("b")
    assert backup.handle(pre_prepare(view=view)) == []
    assert backup.handle(pre_prepare()) == [prepare("b")]


@pytest.mark.parametrize("sequence_number", [0, -1])
def test_a_pre_prepare_with_a_sequence_number_below_one_is_refused(sequence_number):
    assert replica("b").handle(pre_prepare(sequence_number=sequence_number)) == []


def test_a_second_pre_prepare_for_the_same_sequence_number_with_another_request_is_refused():
    backup = replica("b")
    backup.handle(pre_prepare(REQUEST))
    assert backup.handle(pre_prepare(OTHER)) == []
    assert backup.handle(prepare("c", OTHER)) == []
    assert backup.handle(prepare("d", OTHER)) == []
    assert backup.prepared(1) is False


def test_the_first_pre_prepare_wins_when_the_primary_sends_two():
    backup = replica("b")
    backup.handle(pre_prepare(REQUEST))
    backup.handle(pre_prepare(OTHER))
    assert backup.handle(prepare("c", REQUEST)) == [commit("b", REQUEST)]
    assert backup.requests_at(1) == batch(REQUEST)


def test_the_same_pre_prepare_twice_is_answered_once():
    backup = replica("b")
    assert backup.handle(pre_prepare()) == [prepare("b")]
    assert backup.handle(pre_prepare()) == []


def test_the_primary_ignores_a_pre_prepare():
    primary = replica("a")
    assert primary.handle(pre_prepare(sequence_number=4)) == []
    assert primary.handle(pre_prepare(sender="b")) == []
    assert primary.propose(batch(REQUEST)) == [pre_prepare(REQUEST, 1)]


def test_a_backup_is_prepared_after_the_pre_prepare_and_one_more_prepare_and_then_sends_its_commit():
    backup = replica("b")
    backup.handle(pre_prepare())
    assert backup.handle(prepare("c")) == [commit("b")]
    assert backup.prepared(1) is True
    assert backup.committed_local(1) is False


def test_a_commit_is_sent_only_once():
    backup = prepared_backup()
    assert backup.handle(prepare("d")) == []
    assert backup.handle(prepare("c")) == []


def test_prepares_that_came_before_the_pre_prepare_still_count():
    backup = replica("b")
    assert backup.handle(prepare("c")) == []
    assert backup.handle(prepare("d")) == []
    assert backup.prepared(1) is False
    assert backup.handle(pre_prepare()) == [prepare("b"), commit("b")]
    assert backup.prepared(1) is True


def test_a_prepare_from_the_primary_does_not_count():
    backup = replica("b")
    backup.handle(pre_prepare())
    assert backup.handle(prepare("a")) == []
    assert backup.prepared(1) is False


def test_a_prepare_from_the_primary_that_came_first_does_not_count():
    backup = replica("b")
    backup.handle(prepare("a"))
    assert backup.handle(pre_prepare()) == [prepare("b")]
    assert backup.prepared(1) is False


def test_a_prepare_for_another_request_does_not_count():
    backup = replica("b")
    backup.handle(pre_prepare())
    assert backup.handle(prepare("c", OTHER)) == []
    assert backup.prepared(1) is False
    assert backup.handle(prepare("d")) == [commit("b")]


def test_a_prepare_for_another_sequence_number_does_not_count():
    backup = replica("b")
    backup.handle(pre_prepare())
    assert backup.handle(prepare("c", sequence_number=2)) == []
    assert backup.prepared(1) is False
    assert backup.prepared(2) is False


@pytest.mark.parametrize("view", [1, -1])
def test_a_prepare_for_another_view_does_not_count(view):
    backup = replica("b")
    backup.handle(pre_prepare())
    assert backup.handle(prepare("c", view=view)) == []
    assert backup.prepared(1) is False


def test_a_prepare_with_a_sequence_number_below_one_is_ignored():
    backup = replica("b")
    assert backup.handle(prepare("c", sequence_number=0)) == []
    assert backup.handle(commit("c", sequence_number=0)) == []
    assert backup.prepared(0) is False


def test_a_prepare_signed_by_one_replica_in_the_name_of_another_does_not_count():
    backup = replica("b")
    backup.handle(pre_prepare())
    assert backup.handle(forged(Prepare("c", 0, 1, D), "d")) == []
    assert backup.handle(SignedMessage(Prepare("c", 0, 1, D), b"")) == []
    assert backup.prepared(1) is False


def test_a_prepare_from_a_stranger_does_not_count():
    backup = replica("b")
    backup.handle(pre_prepare())
    assert backup.handle(prepare("z")) == []
    assert backup.prepared(1) is False


def test_the_same_prepare_many_times_counts_once():
    backup = replica("b", size=7)
    backup.handle(pre_prepare())
    for _ in range(5):
        assert backup.handle(prepare("c")) == []
    assert backup.handle(prepare("d")) == []
    assert backup.prepared(1) is False
    assert backup.handle(prepare("e")) == [commit("b")]


def test_seven_replicas_need_four_prepares_and_five_commits():
    backup = replica("b", size=7)
    backup.handle(pre_prepare())
    backup.handle(prepare("c"))
    backup.handle(prepare("d"))
    assert backup.prepared(1) is False
    backup.handle(prepare("e"))
    assert backup.prepared(1) is True
    for sender in ("a", "c", "d"):
        backup.handle(commit(sender))
    assert backup.commit_index == 0
    backup.handle(commit("e"))
    assert backup.commit_index == 1


def test_five_replicas_need_three_prepares_and_four_commits():
    backup = replica("b", size=5)
    backup.handle(pre_prepare())
    backup.handle(prepare("c"))
    assert backup.prepared(1) is False
    backup.handle(prepare("d"))
    assert backup.prepared(1) is True
    backup.handle(commit("a"))
    backup.handle(commit("c"))
    assert backup.commit_index == 0
    backup.handle(commit("d"))
    assert backup.commit_index == 1


def test_the_primary_is_prepared_after_two_backups_prepared():
    primary = replica("a")
    primary.propose(batch(REQUEST))
    assert primary.handle(prepare("b")) == []
    assert primary.prepared(1) is False
    assert primary.handle(prepare("c")) == [commit("a")]
    assert primary.prepared(1) is True
    assert primary.handle(prepare("d")) == []


def test_the_primary_does_not_count_a_prepare_for_a_request_it_did_not_propose():
    primary = replica("a")
    primary.propose(batch(REQUEST))
    primary.handle(prepare("b", OTHER))
    primary.handle(prepare("c", OTHER))
    assert primary.prepared(1) is False


def test_a_prepared_replica_commits_after_commits_from_a_quorum_counting_its_own():
    backup = prepared_backup()
    assert backup.handle(commit("a")) == []
    assert backup.committed_local(1) is False
    assert backup.commit_index == 0
    assert backup.handle(commit("c")) == []
    assert backup.committed_local(1) is True
    assert backup.commit_index == 1
    assert backup.requests_at(1) == batch(REQUEST)


def test_a_commit_from_the_primary_counts():
    primary = replica("a")
    primary.propose(batch(REQUEST))
    primary.handle(prepare("b"))
    primary.handle(prepare("c"))
    primary.handle(commit("b"))
    assert primary.commit_index == 0
    primary.handle(commit("d"))
    assert primary.commit_index == 1


def test_commits_alone_do_not_commit_a_request_that_is_not_prepared():
    backup = replica("b")
    for sender in ("a", "c", "d"):
        assert backup.handle(commit(sender)) == []
    assert backup.committed_local(1) is False
    backup.handle(pre_prepare())
    assert backup.prepared(1) is False
    assert backup.committed_local(1) is False
    assert backup.commit_index == 0


def test_commits_that_came_before_the_prepares_still_count():
    backup = replica("b")
    for sender in ("a", "c", "d"):
        backup.handle(commit(sender))
    backup.handle(pre_prepare())
    assert backup.handle(prepare("d")) == [commit("b")]
    assert backup.commit_index == 1


def test_everything_before_the_pre_prepare_still_counts():
    backup = replica("b")
    for sender in ("c", "d"):
        backup.handle(prepare(sender))
        backup.handle(commit(sender))
    assert backup.handle(pre_prepare()) == [prepare("b"), commit("b")]
    assert backup.commit_index == 1


def test_a_commit_for_another_request_does_not_count():
    backup = prepared_backup()
    backup.handle(commit("a", OTHER))
    backup.handle(commit("c", OTHER))
    backup.handle(commit("d", OTHER))
    assert backup.commit_index == 0
    assert backup.requests_at(1) == batch(REQUEST)


def test_the_same_commit_many_times_counts_once():
    backup = prepared_backup()
    for _ in range(5):
        backup.handle(commit("c"))
    assert backup.commit_index == 0


@pytest.mark.parametrize("view", [1, -1])
def test_a_commit_for_another_view_does_not_count(view):
    backup = prepared_backup()
    backup.handle(commit("a", view=view))
    backup.handle(commit("c", view=view))
    assert backup.commit_index == 0


def test_a_commit_for_another_sequence_number_does_not_count():
    backup = prepared_backup()
    backup.handle(commit("a", sequence_number=2))
    backup.handle(commit("c", sequence_number=2))
    assert backup.commit_index == 0


def test_a_commit_signed_by_one_replica_in_the_name_of_another_does_not_count():
    backup = prepared_backup()
    backup.handle(commit("a"))
    assert backup.handle(forged(Commit("c", 0, 1, D), "d")) == []
    assert backup.handle(forged(Commit("d", 0, 1, D), "a")) == []
    assert backup.handle(commit("z")) == []
    assert backup.commit_index == 0


def test_a_prepare_does_not_count_as_a_commit():
    backup = prepared_backup()
    backup.handle(prepare("d"))
    backup.handle(commit("a"))
    assert backup.commit_index == 0


def test_a_commit_does_not_count_as_a_prepare():
    backup = replica("b")
    backup.handle(pre_prepare())
    backup.handle(commit("c"))
    backup.handle(commit("d"))
    assert backup.prepared(1) is False


def test_the_commit_index_waits_for_every_lower_sequence_number():
    backup = replica("b")
    for sequence_number, request in ((2, OTHER), (3, THIRD)):
        backup.handle(pre_prepare(request, sequence_number))
        backup.handle(prepare("c", request, sequence_number))
        backup.handle(commit("a", request, sequence_number))
        backup.handle(commit("c", request, sequence_number))
    assert backup.committed_local(2) is True
    assert backup.committed_local(3) is True
    assert backup.commit_index == 0
    backup.handle(pre_prepare(REQUEST, 1))
    backup.handle(prepare("c", REQUEST, 1))
    backup.handle(commit("a", REQUEST, 1))
    assert backup.commit_index == 0
    backup.handle(commit("c", REQUEST, 1))
    assert backup.commit_index == 3
    assert [backup.requests_at(number) for number in (1, 2, 3)] == [(REQUEST,), (OTHER,), (THIRD,)]


@pytest.mark.parametrize("thing", [None, "commit", 7, b"bytes", Prepare("c", 0, 1, D), {"message": 1}])
def test_something_that_is_not_a_signed_message_is_dropped_without_an_error(thing):
    assert replica("b").handle(thing) == []


def test_a_signed_raft_message_is_dropped_without_an_error():
    vote = RequestVote(sender="a", receiver="b", term=1, last_log_index=0, last_log_term=0)
    assert replica("b").handle(sign(vote)) == []


def test_four_replicas_commit_a_request_when_every_message_is_delivered():
    replicas = {replica_id: replica(replica_id) for replica_id in ("a", "b", "c", "d")}
    in_flight = [(receiver, signed) for signed in replicas["a"].propose(batch(REQUEST)) for receiver in ("b", "c", "d")]
    while in_flight:
        receiver, signed = in_flight.pop(0)
        for answer in replicas[receiver].handle(signed):
            in_flight.extend((other, answer) for other in replicas if other != receiver)
    assert [each.commit_index for each in replicas.values()] == [1, 1, 1, 1]
    assert [each.requests_at(1) for each in replicas.values()] == [(REQUEST,)] * 4


def test_three_honest_replicas_commit_while_the_fourth_says_nothing():
    replicas = {replica_id: replica(replica_id) for replica_id in ("a", "b", "c")}
    in_flight = [(receiver, signed) for signed in replicas["a"].propose(batch(REQUEST)) for receiver in ("b", "c")]
    while in_flight:
        receiver, signed = in_flight.pop(0)
        for answer in replicas[receiver].handle(signed):
            in_flight.extend((other, answer) for other in replicas if other != receiver)
    assert [each.commit_index for each in replicas.values()] == [1, 1, 1]


def test_two_honest_replicas_cannot_commit_alone():
    replicas = {replica_id: replica(replica_id) for replica_id in ("a", "b")}
    in_flight = [("b", signed) for signed in replicas["a"].propose(batch(REQUEST))]
    while in_flight:
        receiver, signed = in_flight.pop(0)
        for answer in replicas[receiver].handle(signed):
            in_flight.extend((other, answer) for other in replicas if other != receiver)
    assert [each.commit_index for each in replicas.values()] == [0, 0]
    assert [each.prepared(1) for each in replicas.values()] == [False, False]
