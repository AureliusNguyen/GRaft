"""A node signs the messages it sends with its own Ed25519 key, and anyone holding its public key can check them, even after another node passed them on."""

import dataclasses

import pytest

from graft import signing
from graft.raft.log import LogEntry
from graft.raft.messages import (
    AppendEntries,
    AppendEntriesResponse,
    InstallSnapshot,
    PreVote,
    PreVoteResponse,
    RequestVote,
    RequestVoteResponse,
)
import stat

from graft.signing import SignedMessage, Signer, Verifier, bytes_to_sign, generate_private_key, load_private_key, public_key_of, save_private_key

KEYS = {node_id: generate_private_key() for node_id in ("a", "b", "c", "d")}
PUBLIC = {node_id: public_key_of(key) for node_id, key in KEYS.items()}
VOTE = RequestVote(sender="a", receiver="b", term=4, last_log_index=7, last_log_term=3)
MESSAGES = [
    VOTE,
    RequestVoteResponse(sender="a", receiver="b", term=4, vote_granted=True),
    PreVote(sender="a", receiver="b", term=4, last_log_index=7, last_log_term=3),
    PreVoteResponse(sender="a", receiver="b", term=4, vote_granted=False),
    AppendEntries(
        sender="a",
        receiver="b",
        term=5,
        prev_log_index=2,
        prev_log_term=1,
        entries=(LogEntry(4, {"op": "set", "key": "x", "value": [1, {"deep": None}]}), LogEntry(5, None)),
        leader_commit=1,
        heartbeat_round=3,
    ),
    AppendEntriesResponse(sender="a", receiver="b", term=5, success=True, match_index=4, heartbeat_round=3),
    InstallSnapshot(
        sender="a", receiver="b", term=5, snapshot_index=9, snapshot_term=4, offset=0, data='{"x":1}', done=True
    ),
]


def signer(node_id="a"):
    return Signer(node_id, KEYS[node_id])


def verifier():
    return Verifier(PUBLIC)


def test_a_private_key_is_32_random_bytes_and_its_public_key_follows_from_it():
    first, second = generate_private_key(), generate_private_key()
    assert isinstance(first, bytes) and len(first) == 32
    assert first != second
    assert isinstance(public_key_of(first), bytes) and len(public_key_of(first)) == 32
    assert public_key_of(first) == public_key_of(first)
    assert public_key_of(first) != public_key_of(second)
    assert public_key_of(first) != first


@pytest.mark.parametrize("message", MESSAGES)
def test_a_signed_message_holds_the_message_and_a_64_byte_signature(message):
    signed = signer().sign(message)
    assert isinstance(signed, SignedMessage)
    assert signed.message == message
    assert isinstance(signed.signature, bytes) and len(signed.signature) == 64
    with pytest.raises(dataclasses.FrozenInstanceError):
        signed.signature = b""


@pytest.mark.parametrize("message", MESSAGES)
def test_every_kind_of_message_can_be_signed_and_checked(message):
    assert verifier().verify(signer().sign(message)) is True


def test_signing_the_same_message_twice_gives_the_same_signature():
    assert signer().sign(VOTE) == signer().sign(VOTE)


def test_two_nodes_sign_the_same_words_differently():
    as_b = dataclasses.replace(VOTE, sender="b")
    assert signer("a").sign(VOTE).signature != signer("b").sign(as_b).signature


@pytest.mark.parametrize(
    "change",
    [{"receiver": "c"}, {"term": 5}, {"last_log_index": 8}, {"last_log_term": 2}, {"term": 40}],
)
def test_a_message_changed_after_signing_is_refused(change):
    signed = signer().sign(VOTE)
    forged = SignedMessage(dataclasses.replace(VOTE, **change), signed.signature)
    assert verifier().verify(forged) is False


def test_a_changed_entry_or_command_is_refused():
    message = MESSAGES[4]
    signed = signer().sign(message)
    other_command = dataclasses.replace(message, entries=(LogEntry(4, {"op": "set", "key": "x", "value": [2, {"deep": None}]}), LogEntry(5, None)))
    fewer = dataclasses.replace(message, entries=message.entries[:1])
    other_term = dataclasses.replace(message, entries=(LogEntry(3, message.entries[0].command), LogEntry(5, None)))
    for changed in (other_command, fewer, other_term):
        assert verifier().verify(SignedMessage(changed, signed.signature)) is False


def test_a_changed_snapshot_is_refused():
    message = MESSAGES[6]
    signed = signer().sign(message)
    changed = dataclasses.replace(message, data='{"x":2}')
    assert verifier().verify(SignedMessage(changed, signed.signature)) is False


def test_a_signature_cannot_be_moved_to_another_kind_of_message_with_the_same_parts():
    signed = signer().sign(VOTE)
    as_pre_vote = PreVote(sender="a", receiver="b", term=4, last_log_index=7, last_log_term=3)
    assert verifier().verify(SignedMessage(as_pre_vote, signed.signature)) is False
    granted = signer().sign(RequestVoteResponse(sender="a", receiver="b", term=4, vote_granted=True))
    as_grant = PreVoteResponse(sender="a", receiver="b", term=4, vote_granted=True)
    assert verifier().verify(SignedMessage(as_grant, granted.signature)) is False


def test_a_node_cannot_pass_its_own_signature_off_as_another_nodes():
    by_b = signer("b").sign(dataclasses.replace(VOTE, sender="b"))
    claims_to_be_a = SignedMessage(VOTE, by_b.signature)
    assert verifier().verify(claims_to_be_a) is False


def test_a_signer_refuses_to_sign_a_message_in_another_nodes_name():
    with pytest.raises(ValueError):
        signer("b").sign(VOTE)


def test_a_message_passed_on_by_another_node_can_still_be_checked():
    signed = signer("a").sign(VOTE)
    passed_on = SignedMessage(signed.message, bytes(signed.signature))
    only_knows_a = Verifier({"a": PUBLIC["a"]})
    assert only_knows_a.verify(passed_on) is True


def test_a_message_from_a_node_whose_key_is_not_known_is_refused():
    signed = signer("d").sign(dataclasses.replace(VOTE, sender="d"))
    assert Verifier({"a": PUBLIC["a"], "b": PUBLIC["b"]}).verify(signed) is False


def test_a_message_checked_against_the_wrong_public_key_is_refused():
    signed = signer("a").sign(VOTE)
    assert Verifier({"a": PUBLIC["b"]}).verify(signed) is False


@pytest.mark.parametrize("signature", [b"", b"x", b"\x00" * 63, b"\x00" * 64, b"\x00" * 65, None, "text", 5, "00" * 64])
def test_a_signature_that_is_not_a_real_one_is_refused_without_an_error(signature):
    assert verifier().verify(SignedMessage(VOTE, signature)) is False


@pytest.mark.parametrize("flipped", [0, 31, 32, 63])
def test_a_signature_with_one_bit_changed_is_refused(flipped):
    signature = bytearray(signer().sign(VOTE).signature)
    signature[flipped] ^= 1
    assert verifier().verify(SignedMessage(VOTE, bytes(signature))) is False


@pytest.mark.parametrize("thing", [VOTE, None, "text", 5, {"message": VOTE}, SignedMessage(None, b"\x00" * 64), SignedMessage("text", b"\x00" * 64)])
def test_something_that_is_not_a_signed_message_is_refused_without_an_error(thing):
    assert verifier().verify(thing) is False


@pytest.mark.parametrize("key", [b"", b"short", b"\x00" * 31, b"\x00" * 33, None, "text"])
def test_a_private_key_of_the_wrong_shape_is_refused(key):
    with pytest.raises(ValueError):
        Signer("a", key)
    with pytest.raises(ValueError):
        public_key_of(key)


@pytest.mark.parametrize("key", [b"", b"short", b"\x00" * 31, b"\x00" * 33, None, "text"])
def test_a_public_key_of_the_wrong_shape_is_refused(key):
    with pytest.raises(ValueError):
        Verifier({"a": key})


def test_the_bytes_that_get_signed_do_not_depend_on_the_order_of_keys_in_a_command():
    first = AppendEntries("a", "b", 1, 0, 0, (LogEntry(1, {"op": "set", "key": "x", "value": {"p": 1, "q": 2}}),), 0)
    second = AppendEntries("a", "b", 1, 0, 0, (LogEntry(1, {"value": {"q": 2, "p": 1}, "key": "x", "op": "set"}),), 0)
    assert isinstance(bytes_to_sign(first), bytes)
    assert bytes_to_sign(first) == bytes_to_sign(second)
    assert verifier().verify(SignedMessage(second, signer().sign(first).signature)) is True


def test_the_bytes_that_get_signed_differ_for_every_message():
    every = [bytes_to_sign(message) for message in MESSAGES]
    assert len(set(every)) == len(MESSAGES)
    assert bytes_to_sign(VOTE) != bytes_to_sign(PreVote("a", "b", 4, 7, 3))
    assert bytes_to_sign(VOTE) == bytes_to_sign(RequestVote("a", "b", 4, 7, 3))


def test_the_bytes_that_get_signed_tell_numbers_from_text_and_true_from_one():
    def with_value(value):
        return bytes_to_sign(AppendEntries("a", "b", 1, 0, 0, (LogEntry(1, {"op": "set", "key": "x", "value": value}),), 0))

    assert len({with_value(1), with_value("1"), with_value(True), with_value(1.5), with_value(None), with_value([1]), with_value("")}) == 7


def test_only_raft_messages_have_bytes_to_sign():
    for thing in (None, "text", {"term": 1}, LogEntry(1, None)):
        with pytest.raises(TypeError):
            bytes_to_sign(thing)
        with pytest.raises(TypeError):
            signer().sign(thing)


def test_a_saved_private_key_is_loaded_as_the_same_bytes(tmp_path):
    key = generate_private_key()
    save_private_key(tmp_path / "private_key", key)
    assert load_private_key(tmp_path / "private_key") == key
    assert type(load_private_key(str(tmp_path / "private_key"))) is bytes


def test_a_private_key_is_saved_as_64_hex_digits_that_only_its_owner_can_read(tmp_path):
    key = generate_private_key()
    save_private_key(tmp_path / "private_key", key)
    assert (tmp_path / "private_key").read_text() == key.hex()
    assert stat.S_IMODE((tmp_path / "private_key").stat().st_mode) == 0o600


def test_saving_never_replaces_a_private_key_that_is_already_there(tmp_path):
    key = generate_private_key()
    save_private_key(tmp_path / "private_key", key)
    with pytest.raises(FileExistsError):
        save_private_key(tmp_path / "private_key", generate_private_key())
    assert load_private_key(tmp_path / "private_key") == key


def test_a_private_key_file_may_end_with_a_new_line(tmp_path):
    key = generate_private_key()
    (tmp_path / "private_key").write_text(key.hex() + "\n")
    assert load_private_key(tmp_path / "private_key") == key


@pytest.mark.parametrize("content", ["", "not a key", "0a" * 31, "0a" * 33, "zz" * 32, "0a" * 31 + "0"])
def test_a_private_key_file_that_does_not_hold_32_bytes_is_refused(tmp_path, content):
    (tmp_path / "private_key").write_text(content)
    with pytest.raises(ValueError):
        load_private_key(tmp_path / "private_key")


def test_a_missing_private_key_file_is_reported_as_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_private_key(tmp_path / "private_key")


class Broken:
    def verify(self, signature, data):
        raise ZeroDivisionError


def test_a_signature_checked_before_is_not_worked_out_again():
    checker = verifier()
    signed = signer().sign(VOTE)
    assert checker.verify(signed)
    checker.public_keys["a"] = Broken()
    assert checker.verify(signed)


@pytest.mark.parametrize("change", ["message", "signature", "signer"])
def test_a_remembered_signature_vouches_for_nothing_else(change):
    checker = verifier()
    signed = signer().sign(VOTE)
    assert checker.verify(signed)
    changed = {
        "message": SignedMessage(dataclasses.replace(VOTE, term=5), signed.signature),
        "signature": SignedMessage(VOTE, signer().sign(dataclasses.replace(VOTE, term=5)).signature),
        "signer": SignedMessage(dataclasses.replace(VOTE, sender="b"), signed.signature),
    }[change]
    assert checker.verify(changed) is False
    assert checker.verify(changed) is False


def test_only_a_bounded_number_of_signatures_is_remembered_and_the_oldest_go_first(monkeypatch):
    monkeypatch.setattr(signing, "MAX_REMEMBERED", 3)
    checker = verifier()
    votes = [signer().sign(dataclasses.replace(VOTE, term=term)) for term in range(5)]
    assert all(checker.verify(vote) for vote in votes)
    assert len(checker.remembered) == 3
    checker.public_keys["a"] = Broken()
    assert all(checker.verify(vote) for vote in votes[2:])
    with pytest.raises(ZeroDivisionError):
        checker.verify(votes[0])
