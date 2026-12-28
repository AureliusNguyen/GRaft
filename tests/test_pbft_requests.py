"""A replica works only on requests that a known client signed, waits for one request per client, and ignores a request it has already seen committed."""

import dataclasses

import pytest

from graft.pbft.messages import NewView, PreparedCertificate, PrePrepare, Prepare, Request, ViewChange
from graft.pbft.replica import Replica
from graft.signing import SignedMessage, Signer, Verifier, bytes_to_sign, digest, generate_private_key, public_key_of, signer_of
from tests.pbft_samples import CLIENT_KEYS, CLIENT_PUBLIC_KEYS, IDS, KEYS, NOTHING, PUBLIC_KEYS, batch, commit, pre_prepare, prepare, sign, signed_request

NEVER = 10_000
FIRST = signed_request({"op": "set", "key": "x", "value": 1}, 5, "c1")
SECOND = signed_request({"op": "set", "key": "x", "value": 2}, 6, "c1")
EARLIER = signed_request({"op": "set", "key": "x", "value": 0}, 4, "c1")
SAME_TIME = signed_request({"op": "delete", "key": "x"}, 5, "c1")
ELSEWHERE = signed_request({"op": "set", "key": "y", "value": 1}, 1, "c2")
STRANGER_KEY = generate_private_key()


def replica(replica_id, timeout=10):
    return Replica(replica_id, KEYS[replica_id], PUBLIC_KEYS, CLIENT_PUBLIC_KEYS, view_change_timeout=timeout, resend_interval=NEVER)


def forged_request(request, signer_id="c2"):
    stolen = Signer(signer_id, CLIENT_KEYS[signer_id]).sign(dataclasses.replace(request, client=signer_id))
    return SignedMessage(request, stolen.signature)


def from_a_stranger():
    return Signer("c9", STRANGER_KEY).sign(Request(operation={"op": "get", "key": "x"}, timestamp=1, client="c9"))


def not_requests():
    request = FIRST.message
    return {
        "a request with no signature": request,
        "a request with an empty signature": SignedMessage(request, b""),
        "a request with a signature of the wrong length": SignedMessage(request, FIRST.signature[:-1]),
        "a request with a changed operation": SignedMessage(dataclasses.replace(request, operation={"op": "delete", "key": "x"}), FIRST.signature),
        "a request with a changed timestamp": SignedMessage(dataclasses.replace(request, timestamp=6), FIRST.signature),
        "a request with a changed client": SignedMessage(dataclasses.replace(request, client="c2"), FIRST.signature),
        "a request signed by another client": forged_request(request),
        "a request from a stranger": from_a_stranger(),
        "a request signed by a replica in its own name": Signer("b", KEYS["b"]).sign(dataclasses.replace(request, client="b")),
        "a request signed by a replica in the name of a client": SignedMessage(
            request, Signer("b", KEYS["b"]).sign(dataclasses.replace(request, client="b")).signature
        ),
        "a prepare signed by a client": Signer("c1", CLIENT_KEYS["c1"]).sign(Prepare("c1", 0, 1, digest(batch(FIRST)))),
        "a prepare signed by a replica": prepare("b", FIRST),
        "a request of nobody": SignedMessage(Request(operation=None, timestamp=0, client=""), b""),
        "a request of nobody with a signature": SignedMessage(Request(operation=None, timestamp=0, client=""), FIRST.signature),
        "nothing": None,
        "text": "request",
    }


def proposal(request, sequence_number=1, view=0):
    sender = IDS[view % 4]
    return sign(PrePrepare(sender=sender, view=view, sequence_number=sequence_number, digest=digest_of(request), requests=batch(request)))


def digest_of(request):
    return digest(batch(request)) if dataclasses.is_dataclass(request) or request == NOTHING else "0" * 64


def commit_on(backup, request, sequence_number=1):
    backup.handle(pre_prepare(request, sequence_number))
    for sender in IDS:
        if sender not in ("a", backup.replica_id):
            backup.handle(prepare(sender, request, sequence_number))
    for sender in IDS:
        if sender != backup.replica_id:
            backup.handle(commit(sender, request, sequence_number))


def commit_on_primary(primary, request):
    sent = primary.handle_request(request)
    assert [type(signed.message) for signed in sent] == [PrePrepare]
    number = sent[0].message.sequence_number
    for sender in ("b", "c"):
        primary.handle(prepare(sender, request, number))
    for sender in ("b", "c", "d"):
        primary.handle(commit(sender, request, number))
    assert primary.commit_index == number


def pass_ticks(target, ticks):
    for _ in range(ticks):
        assert not [signed for signed in target.tick() if isinstance(signed.message, ViewChange)]


def ticks_until_a_view_change(target, limit=100):
    for count in range(1, limit + 1):
        if [signed for signed in target.tick() if isinstance(signed.message, ViewChange)]:
            return count
    return None


def test_a_client_signs_its_request_and_the_keys_of_the_clients_check_it():
    assert type(FIRST) is SignedMessage and type(FIRST.message) is Request
    assert Verifier(CLIENT_PUBLIC_KEYS).verify(FIRST) is True


def test_the_one_who_signs_a_request_is_its_client_and_the_one_who_signs_anything_else_is_its_sender():
    assert signer_of(FIRST.message) == "c1"
    assert signer_of(Prepare("b", 0, 1, digest(batch(FIRST)))) == "b"


def test_a_client_cannot_sign_a_request_in_the_name_of_another_client():
    with pytest.raises(ValueError):
        Signer("c2", CLIENT_KEYS["c2"]).sign(FIRST.message)


def test_the_bytes_a_client_signs_cover_every_part_of_the_request():
    request = FIRST.message
    every = {
        bytes_to_sign(request),
        bytes_to_sign(dataclasses.replace(request, operation={"op": "set", "key": "x", "value": 2})),
        bytes_to_sign(dataclasses.replace(request, timestamp=6)),
        bytes_to_sign(dataclasses.replace(request, client="c2")),
    }
    assert len(every) == 4
    assert bytes_to_sign(request) == bytes_to_sign(Request({"value": 1, "key": "x", "op": "set"}, 5, "c1"))


@pytest.mark.parametrize("name", [name for name, value in not_requests().items() if isinstance(value, SignedMessage)])
def test_the_keys_of_the_clients_refuse_a_request_that_its_client_did_not_sign(name):
    found = not_requests()[name]
    assert Verifier(CLIENT_PUBLIC_KEYS).verify(found) is False or not isinstance(found.message, Request)


def test_the_keys_of_the_replicas_do_not_accept_the_request_of_a_client():
    assert Verifier(PUBLIC_KEYS).verify(FIRST) is False


def test_the_digest_of_a_request_covers_its_signature():
    assert digest(batch(FIRST)) == digest(batch(signed_request({"op": "set", "key": "x", "value": 1}, 5, "c1")))
    assert digest(batch(FIRST)) != digest(batch(SignedMessage(FIRST.message, SECOND.signature)))
    assert digest(batch(FIRST)) != digest(batch(SECOND))


def test_a_replica_needs_the_keys_of_the_clients():
    with pytest.raises(TypeError):
        Replica("a", KEYS["a"], PUBLIC_KEYS)


@pytest.mark.parametrize("shared", ["a", "b", "d"])
def test_a_client_cannot_share_an_id_with_a_replica(shared):
    clients = dict(CLIENT_PUBLIC_KEYS)
    clients[shared] = public_key_of(generate_private_key())
    with pytest.raises(ValueError):
        Replica("a", KEYS["a"], PUBLIC_KEYS, clients)


def test_a_replica_that_knows_no_client_refuses_every_request():
    primary = Replica("a", KEYS["a"], PUBLIC_KEYS, {})
    assert primary.handle_request(FIRST) == []
    assert primary.sequence_number == 0


def test_the_primary_proposes_the_signed_request_of_a_known_client():
    primary = replica("a")
    sent = primary.handle_request(FIRST)
    assert sent == [pre_prepare(FIRST, 1)]
    assert sent[0].message.requests == (FIRST,)
    assert sent[0].message.digest == digest(batch(FIRST))


@pytest.mark.parametrize("name", list(not_requests()))
def test_the_primary_proposes_nothing_for_what_no_known_client_signed(name):
    primary = replica("a")
    assert primary.handle_request(not_requests()[name]) == []
    assert primary.sequence_number == 0
    assert primary.pre_prepares == {}


@pytest.mark.parametrize("name", list(not_requests()))
def test_a_backup_does_not_wait_for_what_no_known_client_signed(name):
    backup = replica("c")
    assert backup.handle_request(not_requests()[name]) == []
    assert len(backup.waiting_for) == 0
    assert ticks_until_a_view_change(backup) is None


def test_a_backup_waits_for_the_signed_request_of_a_known_client():
    backup = replica("c")
    assert backup.handle_request(FIRST) == []
    assert ticks_until_a_view_change(backup) == 10


def test_many_forged_requests_never_make_a_replica_wait_or_grow():
    backup = replica("c")
    for timestamp in range(200):
        forged = forged_request(Request({"op": "set", "key": "x", "value": timestamp}, timestamp, "c1"))
        assert backup.handle_request(forged) == []
    assert len(backup.waiting_for) == 0
    assert ticks_until_a_view_change(backup) is None


def test_a_replica_waits_for_one_request_of_each_client_however_many_the_client_sends():
    backup = replica("c")
    for timestamp in range(1, 301):
        backup.handle_request(signed_request({"op": "set", "key": "x", "value": timestamp}, timestamp, "c1"))
    assert len(backup.waiting_for) == 1
    for timestamp in range(1, 301):
        backup.handle_request(signed_request({"op": "set", "key": "y", "value": timestamp}, timestamp, "c2"))
    assert len(backup.waiting_for) == 2


def test_a_later_request_of_a_client_takes_the_place_of_its_earlier_one():
    backup = replica("c")
    backup.handle_request(FIRST)
    backup.handle_request(SECOND)
    pass_ticks(backup, 6)
    commit_on(backup, SECOND, 1)
    assert len(backup.waiting_for) == 0
    assert ticks_until_a_view_change(backup) is None


def test_an_earlier_request_handed_over_again_does_not_take_the_place_of_a_later_one():
    backup = replica("c")
    backup.handle_request(SECOND)
    backup.handle_request(EARLIER)
    pass_ticks(backup, 6)
    commit_on(backup, EARLIER, 1)
    assert len(backup.waiting_for) == 1
    assert backup.waiting_for["c1"] == SECOND
    assert ticks_until_a_view_change(backup) == 4


def test_the_primary_skips_an_earlier_request_of_a_client_that_already_sent_a_later_one():
    primary = replica("a")
    assert primary.handle_request(SECOND) == [pre_prepare(SECOND, 1)]
    assert primary.handle_request(EARLIER) == []


def test_another_request_with_the_same_timestamp_takes_the_place_of_the_awaited_one():
    backup = replica("c")
    backup.handle_request(FIRST)
    backup.handle_request(SAME_TIME)
    assert backup.waiting_for["c1"] == SAME_TIME


def test_requests_of_different_clients_are_awaited_side_by_side():
    backup = replica("c")
    backup.handle_request(FIRST)
    backup.handle_request(ELSEWHERE)
    pass_ticks(backup, 6)
    commit_on(backup, FIRST, 1)
    assert len(backup.waiting_for) == 1
    assert ticks_until_a_view_change(backup) == 10


def test_a_replica_stops_waiting_when_a_later_request_of_the_same_client_commits():
    backup = replica("c")
    backup.handle_request(FIRST)
    pass_ticks(backup, 6)
    commit_on(backup, SECOND, 1)
    assert len(backup.waiting_for) == 0
    assert ticks_until_a_view_change(backup) is None


def test_a_replica_stops_waiting_when_another_request_with_the_same_timestamp_commits():
    backup = replica("c")
    backup.handle_request(FIRST)
    pass_ticks(backup, 6)
    commit_on(backup, SAME_TIME, 1)
    assert len(backup.waiting_for) == 0
    assert ticks_until_a_view_change(backup) is None


def test_a_replica_keeps_waiting_when_an_earlier_request_of_the_same_client_commits():
    backup = replica("c")
    backup.handle_request(SECOND)
    pass_ticks(backup, 6)
    commit_on(backup, EARLIER, 1)
    assert len(backup.waiting_for) == 1
    assert ticks_until_a_view_change(backup) == 4


def test_a_replica_keeps_waiting_when_the_request_of_another_client_commits():
    backup = replica("c")
    backup.handle_request(FIRST)
    pass_ticks(backup, 6)
    commit_on(backup, ELSEWHERE, 1)
    assert len(backup.waiting_for) == 1
    assert ticks_until_a_view_change(backup) == 4


def test_the_wait_for_the_next_request_starts_from_the_beginning_after_a_client_was_served():
    backup = replica("c")
    backup.handle_request(FIRST)
    pass_ticks(backup, 9)
    commit_on(backup, FIRST, 1)
    backup.handle_request(SECOND)
    assert ticks_until_a_view_change(backup) == 10


@pytest.mark.parametrize("repeated", [FIRST, EARLIER, SAME_TIME])
def test_a_backup_does_not_wait_for_a_request_that_is_not_newer_than_the_last_committed_one_of_its_client(repeated):
    backup = replica("c")
    commit_on(backup, FIRST, 1)
    assert backup.handle_request(repeated) == []
    assert len(backup.waiting_for) == 0
    assert ticks_until_a_view_change(backup) is None


@pytest.mark.parametrize("repeated", [FIRST, EARLIER, SAME_TIME])
def test_the_primary_does_not_propose_a_request_that_is_not_newer_than_the_last_committed_one_of_its_client(repeated):
    primary = replica("a")
    commit_on_primary(primary, FIRST)
    assert primary.handle_request(repeated) == []
    assert primary.sequence_number == 1
    assert len(primary.waiting_for) == 0


def test_a_committed_request_handed_over_many_times_is_committed_once():
    primary = replica("a")
    commit_on_primary(primary, FIRST)
    for _ in range(50):
        assert primary.handle_request(FIRST) == []
    assert (primary.sequence_number, primary.commit_index) == (1, 1)


def test_a_newer_request_of_the_same_client_is_proposed_after_the_older_one_committed():
    primary = replica("a")
    commit_on_primary(primary, FIRST)
    assert primary.handle_request(SECOND) == [pre_prepare(SECOND, 2)]


def test_the_requests_of_one_client_do_not_hold_back_another_client():
    primary = replica("a")
    commit_on_primary(primary, FIRST)
    assert primary.handle_request(ELSEWHERE) == [pre_prepare(ELSEWHERE, 2)]
    backup = replica("c")
    commit_on(backup, FIRST, 1)
    backup.handle_request(ELSEWHERE)
    assert ticks_until_a_view_change(backup) == 10


def test_a_request_that_is_proposed_and_not_yet_committed_is_not_proposed_twice():
    primary = replica("a")
    assert primary.handle_request(FIRST) == [pre_prepare(FIRST, 1)]
    assert primary.handle_request(FIRST) == []
    assert primary.sequence_number == 1


def test_the_newest_timestamp_of_a_client_never_goes_back():
    primary = replica("a")
    commit_on_primary(primary, SECOND)
    backup = replica("c")
    commit_on(backup, SECOND, 1)
    commit_on(backup, EARLIER, 2)
    assert backup.commit_index == 2
    assert backup.handle_request(FIRST) == []
    assert len(backup.waiting_for) == 0
    assert primary.handle_request(FIRST) == []


@pytest.mark.parametrize("timestamp", ["soon", "7", 1.5, None, True, [1]])
def test_a_request_whose_timestamp_is_not_a_whole_number_is_refused_everywhere(timestamp):
    odd = signed_request({"op": "set", "key": "x", "value": 1}, timestamp, "c1")
    assert Verifier(CLIENT_PUBLIC_KEYS).verify(odd)
    primary, backup = replica("a"), replica("b")
    assert primary.handle_request(odd) == []
    assert backup.handle_request(odd) == []
    assert backup.waiting_for == {}
    assert backup.handle(pre_prepare(odd)) == []
    assert backup.pre_prepares == {}
    assert [type(signed.message) for signed in primary.handle_request(FIRST)] == [PrePrepare]
    assert backup.handle_request(SECOND) == []
    assert backup.waiting_for == {"c1": SECOND}


def test_a_request_with_a_negative_timestamp_is_new_for_a_client_never_seen_before():
    primary = replica("a")
    old = signed_request({"op": "get", "key": "x"}, -3, "c3")
    assert primary.handle_request(old) == [pre_prepare(old, 1)]


def test_an_empty_batch_commits_and_changes_nothing_for_any_client():
    backup = replica("c")
    backup.handle_request(FIRST)
    pass_ticks(backup, 6)
    commit_on(backup, NOTHING, 1)
    assert backup.commit_index == 1
    assert len(backup.waiting_for) == 1
    assert ticks_until_a_view_change(backup) == 4


def test_a_backup_accepts_a_pre_prepare_that_carries_the_signed_request_of_a_known_client():
    backup = replica("c")
    assert backup.handle(proposal(FIRST)) == [prepare("c", FIRST)]


def test_a_backup_accepts_a_pre_prepare_with_an_empty_batch():
    backup = replica("c")
    assert backup.handle(proposal(NOTHING)) == [prepare("c", NOTHING)]


@pytest.mark.parametrize("name", list(not_requests()))
def test_a_backup_refuses_a_pre_prepare_whose_request_no_known_client_signed(name):
    backup = replica("c")
    assert backup.handle(proposal(not_requests()[name])) == []
    assert backup.pre_prepares == {}
    assert backup.handle(proposal(FIRST)) == [prepare("c", FIRST)]


def test_a_backup_refuses_a_signed_request_under_the_digest_of_another():
    backup = replica("c")
    wrong = sign(PrePrepare(sender="a", view=0, sequence_number=1, digest=digest(batch(SECOND)), requests=batch(FIRST)))
    unsigned_digest = sign(PrePrepare(sender="a", view=0, sequence_number=1, digest=digest(batch(FIRST.message)), requests=batch(FIRST)))
    assert backup.handle(wrong) == []
    assert backup.handle(unsigned_digest) == []
    assert backup.pre_prepares == {}


def test_a_backup_accepts_a_request_older_than_the_last_committed_one_because_the_store_skips_repeats():
    backup = replica("c")
    commit_on(backup, FIRST, 1)
    assert backup.handle(proposal(EARLIER, 2)) == [prepare("c", EARLIER, 2)]
    assert backup.handle(proposal(FIRST, 3)) == [prepare("c", FIRST, 3)]


def forged_certificate(request, sequence_number=1):
    accepted = proposal(request, sequence_number)
    prepares = tuple(sign(Prepare(sender, 0, sequence_number, accepted.message.digest)) for sender in ("b", "c"))
    return PreparedCertificate(accepted, prepares)


def view_change(sender, certificates=()):
    return sign(ViewChange(sender=sender, view=1, prepared=tuple(certificates)))


@pytest.mark.parametrize("name", ["a request signed by another client", "a request from a stranger", "a request with no signature", "a request with an empty signature"])
def test_a_view_change_that_proves_a_request_no_known_client_signed_is_not_counted(name):
    next_primary = replica("b")
    false_proof = view_change("c", [forged_certificate(not_requests()[name])])
    assert next_primary.handle(false_proof) == []
    assert next_primary.handle(view_change("d")) == []
    assert next_primary.view == 0
    sent = next_primary.handle(view_change("c"))
    assert [type(signed.message) for signed in sent] == [NewView]


def test_a_view_change_that_proves_a_signed_request_is_counted_and_the_request_is_proposed_again():
    next_primary = replica("b")
    next_primary.handle(view_change("c", [forged_certificate(FIRST)]))
    sent = next_primary.handle(view_change("d"))
    assert [type(signed.message) for signed in sent] == [NewView]
    assert [signed.message.requests for signed in sent[0].message.pre_prepares] == [(FIRST,)]


def test_a_new_view_built_on_a_request_no_known_client_signed_is_refused():
    backup = replica("d")
    forged = forged_request(FIRST.message)
    changes = (view_change("b"), view_change("c", [forged_certificate(forged)]), view_change("a"))
    pre_prepares = (sign(PrePrepare(sender="b", view=1, sequence_number=1, digest=digest(batch(forged)), requests=batch(forged))),)
    assert backup.handle(sign(NewView(sender="b", view=1, view_changes=changes, pre_prepares=pre_prepares))) == []
    assert backup.view == 0
    honest = (view_change("b"), view_change("c", [forged_certificate(FIRST)]), view_change("a"))
    proposed = (sign(PrePrepare(sender="b", view=1, sequence_number=1, digest=digest(batch(FIRST)), requests=batch(FIRST))),)
    sent = backup.handle(sign(NewView(sender="b", view=1, view_changes=honest, pre_prepares=proposed)))
    assert backup.view == 1
    assert sent == [sign(Prepare("d", 1, 1, digest(batch(FIRST))))]


def test_a_request_proposed_again_in_a_new_view_is_awaited_no_more_once_it_commits():
    backup = replica("d", timeout=40)
    backup.handle_request(FIRST)
    honest = (view_change("b"), view_change("c", [forged_certificate(FIRST)]), view_change("a"))
    proposed = (sign(PrePrepare(sender="b", view=1, sequence_number=1, digest=digest(batch(FIRST)), requests=batch(FIRST))),)
    backup.handle(sign(NewView(sender="b", view=1, view_changes=honest, pre_prepares=proposed)))
    backup.handle(prepare("c", FIRST, 1, view=1))
    for sender in ("a", "b", "c"):
        backup.handle(commit(sender, FIRST, 1, view=1))
    assert backup.commit_index == 1
    assert len(backup.waiting_for) == 0
    assert backup.handle_request(FIRST) == []
    assert ticks_until_a_view_change(backup) is None
