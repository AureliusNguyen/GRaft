"""A client signs its requests with growing timestamps and accepts a result only when f + 1 different replicas signed the same one."""

import dataclasses

import pytest

from graft.pbft.client.client import Client
from graft.pbft.messages import Reply, Request
from graft.pbft.replica import Replica
from graft.signing import SignedMessage, Signer, Verifier, bytes_to_sign, generate_private_key, public_key_of
from tests.pbft_samples import CLIENT_KEYS, CLIENT_PUBLIC_KEYS, IDS, KEYS, PUBLIC_KEYS, prepare, sign

DONE = {"ok": True, "value": 1}
LIE = {"ok": True, "value": 666}
SEVEN = ("a", "b", "c", "d", "e", "f", "g")
SEVEN_KEYS = {replica_id: generate_private_key() for replica_id in SEVEN}
SEVEN_PUBLIC_KEYS = {replica_id: public_key_of(key) for replica_id, key in SEVEN_KEYS.items()}


def client(client_id="c1"):
    return Client(client_id, CLIENT_KEYS[client_id], PUBLIC_KEYS)


def asking(operation=None):
    asker = client()
    asker.request(operation or {"op": "set", "key": "x", "value": 1})
    return asker


def reply(sender, result=DONE, timestamp=1, client_id="c1", view=0):
    return sign(Reply(sender=sender, view=view, timestamp=timestamp, client=client_id, result=result))


def forged_reply(victim, liar, result=LIE):
    return Signer(victim, KEYS[liar]).sign(Reply(sender=victim, view=0, timestamp=1, client="c1", result=result))


def test_a_reply_is_signed_by_the_replica_that_sends_it():
    signed = reply("b")
    assert Verifier(PUBLIC_KEYS).verify(signed)
    assert not Verifier(CLIENT_PUBLIC_KEYS).verify(signed)
    assert not Verifier(PUBLIC_KEYS).verify(forged_reply("b", "d"))
    with pytest.raises(ValueError):
        Signer("d", KEYS["d"]).sign(Reply(sender="b", view=0, timestamp=1, client="c1", result=DONE))


@pytest.mark.parametrize(
    "change",
    [{"sender": "c"}, {"view": 1}, {"timestamp": 2}, {"client": "c2"}, {"result": LIE}, {"result": {"ok": True, "value": True}}, {"result": None}],
)
def test_the_bytes_a_replica_signs_cover_every_part_of_the_reply(change):
    signed = reply("b")
    changed = dataclasses.replace(signed.message, **change)
    assert bytes_to_sign(changed) != bytes_to_sign(signed.message)
    assert not Verifier(PUBLIC_KEYS).verify(SignedMessage(changed, signed.signature))


def test_a_reply_is_not_a_message_a_replica_acts_on():
    backup = Replica("b", KEYS["b"], PUBLIC_KEYS, CLIENT_PUBLIC_KEYS)
    assert backup.handle(reply("c")) == []
    assert backup.handle_request(reply("c")) == []
    assert backup.waiting_for == {}


def test_a_client_signs_a_request_that_carries_its_operation_and_its_id():
    signed = client("c2").request({"op": "get", "key": "x"})
    assert signed.message == Request(operation={"op": "get", "key": "x"}, timestamp=1, client="c2")
    assert Verifier(CLIENT_PUBLIC_KEYS).verify(signed)
    assert Replica("b", KEYS["b"], PUBLIC_KEYS, CLIENT_PUBLIC_KEYS).valid_request(signed)


def test_every_request_of_a_client_has_a_later_timestamp_than_the_one_before():
    asker = client()
    assert [asker.request({"op": "get", "key": "x"}).message.timestamp for _ in range(5)] == [1, 2, 3, 4, 5]


def test_two_clients_count_their_timestamps_apart():
    first, second = client("c1"), client("c2")
    first.request(None)
    first.request(None)
    assert second.request(None).message.timestamp == 1


def test_a_client_cannot_be_made_with_the_key_of_no_one():
    with pytest.raises(ValueError):
        Client("c1", b"short", PUBLIC_KEYS)


def test_nothing_is_accepted_before_any_reply():
    assert client().accepted_result() is None
    assert asking().accepted_result() is None


def test_one_reply_is_not_enough_among_four_replicas():
    asker = asking()
    asker.handle_reply(reply("b"))
    assert asker.accepted_result() is None


def test_the_same_result_from_two_different_replicas_is_accepted_among_four():
    asker = asking()
    asker.handle_reply(reply("b"))
    asker.handle_reply(reply("d"))
    assert asker.accepted_result() == DONE


def test_handle_reply_returns_nothing():
    asker = asking()
    assert asker.handle_reply(reply("b")) is None
    assert asker.handle_reply(reply("d")) is None


def test_one_replica_that_repeats_itself_counts_once():
    asker = asking()
    for _ in range(5):
        asker.handle_reply(reply("b"))
    assert asker.accepted_result() is None


def test_two_replicas_that_disagree_prove_nothing():
    asker = asking()
    asker.handle_reply(reply("b"))
    asker.handle_reply(reply("c", LIE))
    assert asker.accepted_result() is None


@pytest.mark.parametrize("order", [("a", "b", "c"), ("b", "a", "c"), ("b", "c", "a")])
def test_the_result_of_one_liar_is_never_accepted_whenever_it_arrives(order):
    asker = asking()
    for sender in order:
        asker.handle_reply(reply(sender, LIE if sender == "a" else DONE))
        assert asker.accepted_result() in (None, DONE)
    assert asker.accepted_result() == DONE


def test_a_replica_that_changes_its_answer_counts_once_with_its_last_answer():
    asker = asking()
    asker.handle_reply(reply("b", LIE))
    asker.handle_reply(reply("b", DONE))
    assert asker.accepted_result() is None
    asker.handle_reply(reply("c", LIE))
    assert asker.accepted_result() is None
    asker.handle_reply(reply("c", DONE))
    assert asker.accepted_result() == DONE


def test_a_liar_cannot_vote_in_the_name_of_other_replicas():
    asker = asking()
    asker.handle_reply(reply("a", LIE))
    for victim in ("b", "c", "d"):
        asker.handle_reply(forged_reply(victim, "a"))
    assert asker.accepted_result() is None


def test_a_reply_signed_by_a_client_or_a_stranger_is_ignored():
    asker = asking()
    stranger = generate_private_key()
    asker.handle_reply(Signer("c2", CLIENT_KEYS["c2"]).sign(Reply(sender="c2", view=0, timestamp=1, client="c1", result=DONE)))
    asker.handle_reply(Signer("c1", CLIENT_KEYS["c1"]).sign(Reply(sender="c1", view=0, timestamp=1, client="c1", result=DONE)))
    asker.handle_reply(Signer("z", stranger).sign(Reply(sender="z", view=0, timestamp=1, client="c1", result=DONE)))
    asker.handle_reply(reply("b"))
    assert asker.accepted_result() is None


@pytest.mark.parametrize("thing", [None, "text", 5, DONE, Reply("b", 0, 1, "c1", DONE), SignedMessage(None, b""), SignedMessage(Reply("b", 0, 1, "c1", DONE), b"")])
def test_something_that_is_not_a_signed_reply_is_ignored_without_an_error(thing):
    asker = asking()
    asker.handle_reply(reply("b"))
    asker.handle_reply(thing)
    assert asker.accepted_result() is None


def test_a_signed_message_of_another_kind_is_not_a_reply():
    asker = asking()
    asker.handle_reply(prepare("b"))
    asker.handle_reply(prepare("c"))
    assert asker.accepted_result() is None


def test_a_reply_to_another_client_is_ignored():
    asker = asking()
    asker.handle_reply(reply("b", client_id="c2"))
    asker.handle_reply(reply("c", client_id="c2"))
    assert asker.accepted_result() is None


@pytest.mark.parametrize("timestamp", [0, 2, -1])
def test_a_reply_to_another_request_of_this_client_is_ignored(timestamp):
    asker = asking()
    asker.handle_reply(reply("b", timestamp=timestamp))
    asker.handle_reply(reply("c", timestamp=timestamp))
    assert asker.accepted_result() is None


def test_replies_from_different_views_still_match():
    asker = asking()
    asker.handle_reply(reply("b", view=0))
    asker.handle_reply(reply("c", view=3))
    assert asker.accepted_result() == DONE


def test_a_new_request_forgets_the_replies_to_the_one_before():
    asker = asking()
    asker.handle_reply(reply("b"))
    asker.handle_reply(reply("c"))
    asker.request({"op": "get", "key": "x"})
    assert asker.accepted_result() is None
    asker.handle_reply(reply("d", timestamp=1))
    asker.handle_reply(reply("a", timestamp=1))
    assert asker.accepted_result() is None
    asker.handle_reply(reply("d", {"ok": True, "value": 9}, timestamp=2))
    asker.handle_reply(reply("a", {"ok": True, "value": 9}, timestamp=2))
    assert asker.accepted_result() == {"ok": True, "value": 9}


def test_results_are_compared_by_everything_inside_them():
    deep = {"ok": True, "value": [1, {"deep": None}, 2.5]}
    asker = asking()
    asker.handle_reply(reply("b", deep))
    asker.handle_reply(reply("c", {"ok": True, "value": [1, {"deep": None}, 2.6]}))
    assert asker.accepted_result() is None
    asker.handle_reply(reply("d", {"value": [1, {"deep": None}, 2.5], "ok": True}))
    assert asker.accepted_result() == deep


@pytest.mark.parametrize("almost", [True, 1.0, "1"])
def test_a_result_that_only_looks_the_same_does_not_match(almost):
    asker = asking()
    asker.handle_reply(reply("b", {"ok": True, "value": almost}))
    asker.handle_reply(reply("c", {"ok": True, "value": 1}))
    assert asker.accepted_result() is None


def test_a_result_that_says_the_operation_failed_is_accepted_like_any_other():
    failed = {"ok": False, "error": "Invalid operation"}
    asker = asking()
    asker.handle_reply(reply("b", failed))
    asker.handle_reply(reply("c", failed))
    assert asker.accepted_result() == failed


def test_among_seven_replicas_two_liars_are_not_enough_and_three_replicas_are():
    asker = Client("c1", CLIENT_KEYS["c1"], SEVEN_PUBLIC_KEYS)
    asker.request({"op": "get", "key": "x"})

    def from_seven(sender, result):
        return Signer(sender, SEVEN_KEYS[sender]).sign(Reply(sender=sender, view=0, timestamp=1, client="c1", result=result))

    asker.handle_reply(from_seven("a", LIE))
    asker.handle_reply(from_seven("b", LIE))
    assert asker.accepted_result() is None
    asker.handle_reply(from_seven("c", DONE))
    asker.handle_reply(from_seven("d", DONE))
    assert asker.accepted_result() is None
    asker.handle_reply(from_seven("e", DONE))
    assert asker.accepted_result() == DONE


def test_among_six_replicas_one_liar_is_tolerated_and_two_replicas_are_enough():
    six = {replica_id: key for replica_id, key in SEVEN_PUBLIC_KEYS.items() if replica_id != "g"}
    asker = Client("c1", CLIENT_KEYS["c1"], six)
    asker.request({"op": "get", "key": "x"})
    for sender in ("a", "b"):
        assert asker.accepted_result() is None
        asker.handle_reply(Signer(sender, SEVEN_KEYS[sender]).sign(Reply(sender=sender, view=0, timestamp=1, client="c1", result=DONE)))
    assert asker.accepted_result() == DONE


def test_a_client_of_one_replica_accepts_its_single_reply():
    key = generate_private_key()
    asker = Client("c1", CLIENT_KEYS["c1"], {"a": public_key_of(key)})
    asker.request({"op": "get", "key": "x"})
    asker.handle_reply(Signer("a", key).sign(Reply(sender="a", view=0, timestamp=1, client="c1", result=DONE)))
    assert asker.accepted_result() == DONE


def test_a_client_may_be_told_the_timestamp_of_a_request():
    asker = client()
    signed = asker.request({"op": "get", "key": "x"}, 1_000)
    assert signed.message == Request(operation={"op": "get", "key": "x"}, timestamp=1_000, client="c1")
    assert Verifier(CLIENT_PUBLIC_KEYS).verify(signed)
    assert asker.timestamp == 1_000


def test_a_request_without_a_given_timestamp_follows_the_last_one():
    asker = client()
    asker.request({"op": "get", "key": "x"}, 1_000)
    assert asker.request({"op": "get", "key": "x"}).message.timestamp == 1_001
    assert asker.request({"op": "get", "key": "x"}, 5_000).message.timestamp == 5_000


@pytest.mark.parametrize("timestamp", [1_000, 999, 1, 0, -5])
def test_a_given_timestamp_that_is_not_later_than_the_last_one_is_refused_and_changes_nothing(timestamp):
    asker = client()
    asker.request({"op": "set", "key": "x", "value": 1}, 1_000)
    asker.handle_reply(reply("a", timestamp=1_000))
    asker.handle_reply(reply("b", timestamp=1_000))
    with pytest.raises(ValueError):
        asker.request({"op": "get", "key": "x"}, timestamp)
    assert asker.timestamp == 1_000
    assert asker.accepted_result() == DONE


def test_a_given_timestamp_forgets_the_replies_to_the_request_before():
    asker = client()
    asker.request({"op": "set", "key": "x", "value": 1}, 10)
    asker.handle_reply(reply("a", timestamp=10))
    asker.handle_reply(reply("b", timestamp=10))
    asker.request({"op": "get", "key": "x"}, 20)
    assert asker.accepted_result() is None
    asker.handle_reply(reply("a", timestamp=10))
    asker.handle_reply(reply("b", timestamp=10))
    assert asker.accepted_result() is None
    asker.handle_reply(reply("c", LIE, timestamp=20))
    asker.handle_reply(reply("d", LIE, timestamp=20))
    assert asker.accepted_result() == LIE
