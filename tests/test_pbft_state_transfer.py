"""A PBFT server keeps its state at each checkpoint, hands it to a replica that asks, and a server behind a stable checkpoint fetches that state and installs it only if it matches the digest a quorum signed."""

import copy
import json

import pytest

from graft.pbft.messages import Checkpoint, Data, Fetch
from graft.pbft.server import FETCH_INTERVAL, digest_of
from graft.serialization import json_bytes
from graft.signing import MESSAGE_TYPES, SignedMessage, Signer, Verifier
from tests.pbft_samples import CLIENT_KEYS, KEYS, PUBLIC_KEYS, checkpoint, sign, signed_request
from tests.test_pbft_server import BY_ANOTHER, ELSEWHERE, FIRST, SECOND, commit_all, committing, deliver, make_server, value_of

THIRD = signed_request({"op": "set", "key": "z", "value": 3}, 2, "c2")
FOURTH = signed_request({"op": "set", "key": "x", "value": 4}, 8, "c1")
HISTORY = [FIRST, ELSEWHERE, THIRD, FOURTH]


def small_server(replica_id="b", **options):
    return make_server(replica_id, log_size=4, checkpoint_interval=2, **options)


def donor(requests=HISTORY[:2], replica_id="c"):
    server = small_server(replica_id)
    commit_all(server, requests)
    server.transport.take_sent()
    return server


def proof(state, sequence_number=2, senders=("a", "c", "d")):
    return [checkpoint(sender, sequence_number, digest_of(state)) for sender in senders]


def behind(state, sequence_number=2, senders=("a", "c", "d"), **options):
    server = small_server(**options)
    deliver(server, proof(state, sequence_number, senders))
    assert server.replica.low_watermark == sequence_number
    return server


def data(sender, state, sequence_number=2):
    return sign(Data(sender=sender, sequence_number=sequence_number, state=state))


def fetch(sender, sequence_number=2):
    return sign(Fetch(sender=sender, sequence_number=sequence_number))


def fetches(server):
    return [(receiver, signed.message) for receiver, signed in server.transport.sent if isinstance(signed.message, Fetch)]


def data_sent(server):
    return [(receiver, signed) for receiver, signed in server.transport.sent if isinstance(signed.message, Data)]


def test_a_fetch_is_repeated_every_ten_steps_by_default():
    assert FETCH_INTERVAL == 10
    assert small_server().fetch_interval == 10


def test_fetch_and_data_are_signed_messages_of_a_replica():
    assert Fetch in MESSAGE_TYPES and Data in MESSAGE_TYPES
    verifier = Verifier(PUBLIC_KEYS)
    assert verifier.verify(fetch("b"))
    assert verifier.verify(data("c", {"store": {}, "latest_replies": {}}))
    forged = Signer("a", KEYS["d"]).sign(Data(sender="a", sequence_number=2, state={}))
    assert not verifier.verify(forged)


def test_the_digest_of_a_state_does_not_depend_on_the_order_of_its_keys_or_on_tuples():
    assert digest_of({"a": 1, "b": (2, [3])}) == digest_of({"b": [2, [3]], "a": 1})
    assert digest_of({"a": 1}) != digest_of({"a": True})
    assert len(digest_of({})) == 64


def test_a_server_keeps_its_state_at_every_checkpoint_it_takes():
    server = small_server()
    commit_all(server, HISTORY[:1])
    assert server.checkpoint_states == {}
    commit_all(server, HISTORY[1:2])
    assert set(server.checkpoint_states) == {2}
    assert server.checkpoint_states[2] == server.current_state()
    assert server.checkpoint_states[2]["store"]["data"] == {"x": 1, "y": 7}
    assert set(server.checkpoint_states[2]) == {"store", "latest_replies"}


def test_the_checkpoint_a_server_signs_carries_the_digest_of_the_state_it_keeps():
    server = small_server()
    commit_all(server, HISTORY[:2])
    signed = server.replica.checkpoints["b"]
    assert signed.message.sequence_number == 2
    assert signed.message.digest == digest_of(server.checkpoint_states[2]) == server.state_digest()


def test_a_kept_state_does_not_change_when_the_server_executes_more():
    server = small_server()
    commit_all(server, HISTORY[:2])
    kept = copy.deepcopy(server.checkpoint_states[2])
    commit_all(server, [signed_request({"op": "set", "key": "x", "value": [1, 2]}, 6, "c1")])
    server.store.data["x"].append(3)
    server.latest_replies["c2"] = (99, None)
    commit_all(server, [THIRD])
    assert server.checkpoint_states[2] == kept
    assert set(server.checkpoint_states) == {2, 4}


def test_the_current_state_is_a_copy():
    server = small_server()
    commit_all(server, HISTORY[:2])
    state = server.current_state()
    state["latest_replies"]["c1"] = (0, None)
    state["store"]["data"]["x"] = "changed"
    assert server.latest_replies["c1"][0] == 5
    assert value_of(server) == 1


def test_states_below_the_stable_checkpoint_are_forgotten_and_the_stable_one_is_kept():
    server = small_server()
    commit_all(server, HISTORY)
    assert set(server.checkpoint_states) == {2, 4}
    deliver(server, proof(server.checkpoint_states[2]))
    assert server.replica.low_watermark == 2
    assert set(server.checkpoint_states) == {2, 4}
    deliver(server, [checkpoint(sender, 4, digest_of(server.checkpoint_states[4])) for sender in ("a", "c")])
    assert server.replica.low_watermark == 4
    assert set(server.checkpoint_states) == {4}


def test_a_server_answers_a_fetch_with_the_state_it_kept_for_that_checkpoint():
    server = donor()
    deliver(server, [fetch("b")])
    (receiver, signed), = server.transport.sent
    assert receiver == "b"
    assert Verifier(PUBLIC_KEYS).verify(signed)
    assert signed.message == Data(sender="c", sequence_number=2, state=server.checkpoint_states[2])
    assert digest_of(signed.message.state) == server.replica.checkpoints["c"].message.digest


def test_a_fetch_is_answered_every_time_and_only_to_the_replica_that_asked():
    server = donor()
    deliver(server, [fetch("b"), fetch("d"), fetch("b")])
    assert [receiver for receiver, signed in data_sent(server)] == ["b", "d", "b"]
    assert len(server.transport.sent) == 3


def test_a_fetch_for_an_older_checkpoint_gets_the_older_state():
    server = donor(HISTORY)
    deliver(server, [fetch("b", 2)])
    (receiver, signed), = server.transport.sent
    assert signed.message.sequence_number == 2
    assert signed.message.state["store"]["data"] == {"x": 1, "y": 7}


@pytest.mark.parametrize("sequence_number", [0, 1, 3, 4, 200, -2])
def test_a_fetch_for_a_checkpoint_the_server_did_not_keep_is_ignored(sequence_number):
    server = donor()
    deliver(server, [fetch("b", sequence_number)])
    assert server.transport.sent == []


@pytest.mark.parametrize("sequence_number", [True, 1.0, "1", None, [1], {"n": 1}])
def test_a_fetch_whose_sequence_number_is_not_a_whole_number_is_ignored(sequence_number):
    server = make_server("c", log_size=4, checkpoint_interval=1)
    commit_all(server, HISTORY[:1])
    server.transport.take_sent()
    assert set(server.checkpoint_states) == {1}
    deliver(server, [fetch("b", sequence_number)])
    assert server.transport.sent == []


def test_a_fetch_that_its_sender_did_not_sign_is_ignored():
    server = donor()
    forged = Signer("b", KEYS["d"]).sign(Fetch(sender="b", sequence_number=2))
    by_a_client = Signer("c1", CLIENT_KEYS["c1"]).sign(Fetch(sender="c1", sequence_number=2))
    unsigned = SignedMessage(Fetch(sender="b", sequence_number=2), b"")
    deliver(server, [forged, by_a_client, unsigned, Fetch(sender="b", sequence_number=2)])
    assert server.transport.sent == []


def test_a_server_does_not_answer_its_own_fetch():
    server = donor()
    deliver(server, [fetch("c")])
    assert server.transport.sent == []


def test_a_server_that_is_not_behind_never_fetches():
    server = small_server(fetch_interval=1)
    commit_all(server, HISTORY)
    deliver(server, proof(server.checkpoint_states[2]))
    for _ in range(5):
        server.step()
    assert server.replica.low_watermark == 2
    assert fetches(server) == []
    assert server.fetches_sent == 0


def test_a_server_behind_a_stable_checkpoint_fetches_its_state_in_the_same_step():
    server = behind(donor().checkpoint_states[2])
    assert server.store.last_applied == 0
    assert server.needs_state()
    (receiver, signed), = server.transport.sent
    assert receiver == "a"
    assert Verifier(PUBLIC_KEYS).verify(signed)
    assert signed.message == Fetch(sender="b", sequence_number=2)


def test_a_fetch_goes_to_one_replica_that_signed_the_stable_checkpoint():
    server = behind(donor().checkpoint_states[2], senders=("b", "c", "d"))
    assert [receiver for receiver, message in fetches(server)] == ["c"]


def test_the_fetch_is_repeated_after_the_interval_to_the_next_signer_in_turn():
    server = behind(donor().checkpoint_states[2], fetch_interval=3)
    for _ in range(2):
        server.step()
    assert [receiver for receiver, message in fetches(server)] == ["a"]
    server.step()
    assert [receiver for receiver, message in fetches(server)] == ["a", "c"]
    for _ in range(9):
        server.step()
    assert [receiver for receiver, message in fetches(server)] == ["a", "c", "d", "a", "c"]
    assert all(message == Fetch(sender="b", sequence_number=2) for receiver, message in fetches(server))


def test_a_replica_that_did_not_sign_the_stable_checkpoint_is_never_asked():
    server = behind(donor().checkpoint_states[2], senders=("a", "b", "d"), fetch_interval=1)
    for _ in range(5):
        server.step()
    assert [receiver for receiver, message in fetches(server)] == ["a", "d", "a", "d", "a", "d"]


def test_a_server_that_falls_further_behind_fetches_the_newer_checkpoint():
    late = donor(HISTORY)
    server = behind(late.checkpoint_states[2], fetch_interval=5)
    deliver(server, proof(late.checkpoint_states[4], 4))
    assert server.replica.low_watermark == 4
    for _ in range(4):
        server.step()
    assert [message.sequence_number for receiver, message in fetches(server)] == [2, 4]


def test_a_server_installs_the_state_that_matches_the_stable_checkpoint():
    giver = donor()
    server = behind(giver.checkpoint_states[2])
    deliver(server, [data("a", giver.checkpoint_states[2])])
    assert not server.needs_state()
    assert server.store.last_applied == 2
    assert server.store.snapshot() == {"x": 1, "y": 7}
    assert server.latest_replies == giver.latest_replies
    assert server.state_digest() == giver.state_digest()


def test_the_data_may_come_from_any_replica_whoever_was_asked():
    giver = donor()
    server = behind(giver.checkpoint_states[2], senders=("a", "c", "d"))
    deliver(server, [data("d", giver.checkpoint_states[2])])
    assert server.store.last_applied == 2


def test_a_state_that_crossed_the_network_as_json_is_installed_in_the_same_form():
    giver = donor()
    server = behind(giver.checkpoint_states[2])
    deliver(server, [data("a", json.loads(json_bytes(giver.checkpoint_states[2])))])
    assert server.latest_replies == giver.latest_replies
    assert all(type(reply) is tuple for reply in server.latest_replies.values())
    assert server.checkpoint_states[2] == giver.checkpoint_states[2]


def test_the_installed_state_does_not_share_anything_with_the_message():
    giver = donor([signed_request({"op": "set", "key": "x", "value": [1, 2]}, 5, "c1"), ELSEWHERE])
    state = copy.deepcopy(giver.checkpoint_states[2])
    server = behind(state)
    deliver(server, [data("a", state)])
    state["store"]["data"]["x"].append(3)
    state["latest_replies"]["c1"][1]["value"].append(3)
    assert value_of(server) == [1, 2]
    assert server.latest_replies["c1"][1] == {"ok": True, "value": [1, 2]}


def test_after_installing_the_server_stops_fetching():
    giver = donor()
    server = behind(giver.checkpoint_states[2], fetch_interval=1)
    deliver(server, [data("a", giver.checkpoint_states[2])])
    server.transport.take_sent()
    for _ in range(5):
        server.step()
    assert fetches(server) == []


def test_after_installing_the_server_fetches_at_once_when_it_falls_behind_again():
    late = donor(HISTORY)
    server = behind(late.checkpoint_states[2], fetch_interval=50)
    server.step()
    deliver(server, [data("a", late.checkpoint_states[2])])
    server.transport.take_sent()
    deliver(server, proof(late.checkpoint_states[4], 4))
    assert [message.sequence_number for receiver, message in fetches(server)] == [4]


def test_after_installing_the_server_executes_what_committed_above_the_checkpoint():
    giver = donor()
    server = behind(giver.checkpoint_states[2])
    deliver(server, committing(THIRD, 3))
    assert server.replica.commit_index == 3
    assert server.store.last_applied == 0
    deliver(server, [data("a", giver.checkpoint_states[2])])
    assert server.store.last_applied == 3
    assert server.store.snapshot() == {"x": 1, "y": 7, "z": 3}
    commit_all(server, [FOURTH])
    assert value_of(server) == 4
    commit_all(giver, [THIRD, FOURTH])
    assert server.state_digest() == giver.state_digest()
    assert server.replica.checkpoints["b"].message == Checkpoint(sender="b", sequence_number=4, digest=giver.state_digest())


def test_after_installing_the_server_keeps_the_state_and_hands_it_on():
    giver = donor()
    server = behind(giver.checkpoint_states[2])
    deliver(server, [data("a", giver.checkpoint_states[2])])
    assert server.checkpoint_states == {2: giver.checkpoint_states[2]}
    server.transport.take_sent()
    deliver(server, [fetch("d")])
    (receiver, signed), = server.transport.sent
    assert receiver == "d"
    assert digest_of(signed.message.state) == digest_of(giver.checkpoint_states[2])


def test_after_installing_the_server_answers_a_request_executed_before_the_checkpoint():
    giver = donor()
    server = behind(giver.checkpoint_states[2])
    deliver(server, [data("a", giver.checkpoint_states[2])])
    future = server.submit(FIRST)
    server.step()
    reply = future.result(timeout=0).message
    assert (reply.sender, reply.timestamp, reply.client, reply.result) == ("b", 5, "c1", {"ok": True, "value": 1})


def test_after_installing_a_request_executed_before_the_checkpoint_is_not_executed_again():
    giver = donor([FIRST, SECOND])
    server = behind(giver.checkpoint_states[2])
    deliver(server, [data("a", giver.checkpoint_states[2])])
    commit_all(server, [FIRST])
    assert server.store.last_applied == 3
    assert value_of(server) == 2


def test_after_installing_the_replica_knows_the_timestamps_and_ignores_an_old_request():
    giver = donor([FIRST, SECOND])
    server = behind(giver.checkpoint_states[2])
    deliver(server, [data("a", giver.checkpoint_states[2])])
    assert server.replica.latest_timestamps == {"c1": 6}
    deliver(server, [FIRST, SECOND])
    assert server.replica.waiting_for == {}


def test_after_installing_the_replica_stops_waiting_for_a_request_the_state_covers():
    giver = donor([FIRST, BY_ANOTHER])
    server = behind(giver.checkpoint_states[2], timeout=30)
    newer = signed_request({"op": "get", "key": "x"}, 2, "c2")
    deliver(server, [FIRST, newer])
    assert set(server.replica.waiting_for) == {"c1", "c2"}
    for _ in range(20):
        server.step()
    deliver(server, [data("a", giver.checkpoint_states[2])])
    assert server.replica.waiting_for == {"c2": newer}
    assert server.replica.ticks_remaining == 29


def test_a_timestamp_the_replica_already_knows_is_not_lowered_by_the_state():
    giver = donor([FIRST, BY_ANOTHER])
    server = behind(giver.checkpoint_states[2])
    server.replica.latest_timestamps["c1"] = 9
    deliver(server, [data("a", giver.checkpoint_states[2])])
    assert server.replica.latest_timestamps == {"c1": 9, "c2": 1}


def falsified(state, change):
    state = copy.deepcopy(state)
    change(state)
    return state


CHANGES = {
    "a_value": lambda state: state["store"]["data"].update(x=2),
    "a_new_key": lambda state: state["store"]["data"].update(extra=1),
    "a_missing_key": lambda state: state["store"]["data"].pop("y"),
    "last_applied": lambda state: state["store"].update(last_applied=3),
    "a_timestamp": lambda state: state["latest_replies"].update(c1=(6, {"ok": True, "value": 1})),
    "a_result": lambda state: state["latest_replies"].update(c1=(5, {"ok": True, "value": 9})),
    "a_missing_client": lambda state: state["latest_replies"].pop("c2"),
    "one_for_true": lambda state: state["store"]["data"].update(x=True),
    "an_extra_part": lambda state: state.update(more=1),
}


@pytest.mark.parametrize("change", CHANGES)
def test_a_state_that_differs_from_the_stable_checkpoint_in_anything_is_refused(change):
    giver = donor()
    server = behind(giver.checkpoint_states[2])
    deliver(server, [data("a", falsified(giver.checkpoint_states[2], CHANGES[change]))])
    assert server.needs_state()
    assert server.store.last_applied == 0
    assert server.store.snapshot() == {}
    assert server.latest_replies == {}
    assert server.replica.latest_timestamps == {}
    assert server.checkpoint_states == {}


def test_after_a_false_state_the_true_state_is_still_installed():
    giver = donor()
    server = behind(giver.checkpoint_states[2])
    deliver(server, [data("a", falsified(giver.checkpoint_states[2], CHANGES["a_value"])), data("c", giver.checkpoint_states[2])])
    assert server.store.snapshot() == {"x": 1, "y": 7}


def test_the_state_of_another_checkpoint_is_refused_even_when_it_is_true():
    late = donor(HISTORY)
    server = behind(late.checkpoint_states[4], 4)
    deliver(server, [data("a", late.checkpoint_states[2], 2), data("a", late.checkpoint_states[2], 4), data("a", late.checkpoint_states[4], 2)])
    assert server.store.last_applied == 0
    deliver(server, [data("a", late.checkpoint_states[4], 4)])
    assert server.store.last_applied == 4


def test_data_that_its_sender_did_not_sign_is_refused():
    giver = donor()
    state = giver.checkpoint_states[2]
    server = behind(state)
    forged = Signer("a", KEYS["d"]).sign(Data(sender="a", sequence_number=2, state=state))
    by_a_client = Signer("c1", CLIENT_KEYS["c1"]).sign(Data(sender="c1", sequence_number=2, state=state))
    unsigned = SignedMessage(Data(sender="a", sequence_number=2, state=state), b"")
    deliver(server, [forged, by_a_client, unsigned, Data(sender="a", sequence_number=2, state=state)])
    assert server.store.last_applied == 0
    assert server.needs_state()


def test_a_server_that_is_not_behind_ignores_data():
    giver = donor()
    server = behind(giver.checkpoint_states[2])
    installs = []
    install = server.store.install_snapshot
    server.store.install_snapshot = lambda snapshot: installs.append(1) or install(snapshot)
    deliver(server, [data("a", giver.checkpoint_states[2])])
    deliver(server, committing(THIRD, 3))
    assert server.store.last_applied == 3
    deliver(server, [data("c", giver.checkpoint_states[2]), data("d", giver.checkpoint_states[2])])
    assert installs == [1]
    assert server.store.last_applied == 3
    assert server.store.snapshot() == {"x": 1, "y": 7, "z": 3}


def test_a_server_that_executed_everything_itself_ignores_data_for_its_own_checkpoint():
    server = donor()
    other = donor([FIRST, BY_ANOTHER], "d")
    deliver(server, [checkpoint("a", 2, server.state_digest()), checkpoint("d", 2, server.state_digest())])
    assert server.replica.low_watermark == 2
    deliver(server, [data("a", other.checkpoint_states[2]), data("a", server.checkpoint_states[2])])
    assert server.store.snapshot() == {"x": 1, "y": 7}
    assert server.transport.sent == []


def test_fetch_and_data_never_reach_the_replica_or_make_the_server_multicast():
    giver = donor()
    server = behind(giver.checkpoint_states[2])
    server.transport.take_sent()
    deliver(server, [fetch("d", 7), data("a", giver.checkpoint_states[2]), fetch("d", 2)])
    assert [(receiver, type(signed.message)) for receiver, signed in server.transport.sent] == [("d", Data)]


def test_a_pending_asker_is_answered_once_the_state_covers_its_request():
    giver = donor()
    server = behind(giver.checkpoint_states[2])
    future = server.submit(ELSEWHERE)
    older = server.submit(signed_request({"op": "get", "key": "x"}, 4, "c1"))
    server.step()
    assert not future.done() and not older.done()
    deliver(server, [data("a", giver.checkpoint_states[2])])
    assert future.result(timeout=0).message.result == {"ok": True, "value": 7}
    assert older.result(timeout=0) is None
