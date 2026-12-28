"""A traitor takes part in its protocol and lies: to clients, to the other replicas, or by ignoring one client."""

import random

import pytest

from graft.fault_injection.traitor import LIE, LIES
from graft.pbft.messages import Checkpoint, Commit, PrePrepare, Prepare, Reply
from graft.pbft.replica import Replica
from graft.raft.node import RaftNode, Settings
from graft.signing import Verifier, digest
from graft.store.in_memory import MemoryStore
from tests.fakes import FakePersistence
from tests.pbft_fakes import FakePbftPersistence
from tests.pbft_samples import CLIENT_PUBLIC_KEYS, KEYS, NOTHING, PUBLIC_KEYS, batch, checkpoint, commit, pre_prepare, prepare, signed_request
from tests.test_pbft_server import FIRST, NEVER, FakeTransport, committing, deliver, value_of

FIRST_CLIENT, ANOTHER_CLIENT = sorted(CLIENT_PUBLIC_KEYS)[:2]


def traitor(lie, replica_id="a"):
    replica = Replica(replica_id, KEYS[replica_id], PUBLIC_KEYS, CLIENT_PUBLIC_KEYS, view_change_timeout=NEVER, resend_interval=NEVER)
    return LIES["pbft"][lie](replica, FakeTransport(), MemoryStore(), FakePbftPersistence())


def raft_traitor(peers=("b", "c")):
    node = RaftNode(Settings(node_id="a", peers=list(peers), election_timeout=10, heartbeat_interval=3), rng=random.Random(0))
    return LIES["raft"]["answers"](node, FakeTransport(), MemoryStore(), FakePersistence())


def sent(server, kind):
    return {receiver: signed for receiver, signed in server.transport.sent if type(signed.message) is kind}


def test_the_lies_each_protocol_can_be_told():
    assert {protocol: set(lies) for protocol, lies in LIES.items()} == {"raft": {"answers"}, "pbft": {"answers", "stories", "ignores"}}


def test_a_raft_traitor_answers_reads_and_writes_at_once_with_the_lie():
    server = raft_traitor()
    assert server.read({"op": "get", "key": "x"}).result(timeout=0) == LIE
    assert server.submit({"op": "set", "key": "x", "value": 1}).result(timeout=0) == LIE


def test_a_raft_traitor_that_leads_still_stores_what_it_was_given():
    server = raft_traitor(peers=())
    for _ in range(25):
        server.step()
    server.submit({"op": "set", "key": "x", "value": 1})
    server.step()
    assert value_of(server) == 1


def test_a_pbft_traitor_signs_the_lie_as_an_answer_to_exactly_this_request():
    server = traitor("answers")
    reply = server.submit(FIRST).result(timeout=0)
    assert Verifier(PUBLIC_KEYS).verify(reply)
    assert reply.message == Reply("a", 0, FIRST.message.timestamp, FIRST.message.client, LIE)


def test_a_traitor_that_lies_to_clients_still_takes_part_in_the_protocol():
    primary, backup = traitor("answers"), traitor("answers", "b")
    primary.submit(FIRST)
    primary.step()
    assert set(sent(primary, PrePrepare)) == {"b", "c", "d"}
    deliver(backup, committing(FIRST, 1))
    assert value_of(backup) == 1


def test_a_primary_with_two_stories_proposes_different_requests_under_one_number():
    server = traitor("stories")
    server.submit(FIRST)
    server.step()
    proposals = sent(server, PrePrepare)
    assert set(proposals) == {"b", "c", "d"}
    assert {signed.message.sequence_number for signed in proposals.values()} == {1}
    assert {signed.message.digest for signed in proposals.values()} == {digest(batch(FIRST)), digest(())}
    for signed in proposals.values():
        assert Verifier(PUBLIC_KEYS).verify(signed)
        assert digest(signed.message.requests) == signed.message.digest


@pytest.mark.parametrize("message", [prepare("a", FIRST, 1), commit("a", FIRST, 1), checkpoint("a", 100)])
def test_every_kind_of_vote_has_two_stories(message):
    server = traitor("stories")
    server.multicast([message])
    server.send_outgoing()
    votes = sent(server, type(message.message))
    assert set(votes) == {"b", "c", "d"}
    assert len({signed.message.digest for signed in votes.values()}) == 2
    assert all(Verifier(PUBLIC_KEYS).verify(signed) for signed in votes.values())


def test_the_two_stories_take_turns_so_no_replica_is_always_told_the_truth():
    server = traitor("stories")
    server.multicast([prepare("a", FIRST, 1), prepare("a", FIRST, 2)])
    server.send_outgoing()
    truths = [(receiver, signed.message.sequence_number) for receiver, signed in server.transport.sent if signed.message.digest == digest(batch(FIRST))]
    assert {receiver for receiver, number in truths if number == 1}.isdisjoint(receiver for receiver, number in truths if number == 2)


def test_each_replica_hears_one_consistent_story_about_a_number():
    server = traitor("stories")
    server.multicast([pre_prepare(FIRST, 1), commit("a", FIRST, 1)])
    server.send_outgoing()
    proposals, commits = sent(server, PrePrepare), sent(server, Commit)
    assert all(proposals[receiver].message.digest == commits[receiver].message.digest for receiver in "bcd")


def test_messages_of_others_are_passed_on_unchanged():
    server = traitor("stories")
    server.multicast([checkpoint("c", 100), FIRST])
    server.send_outgoing()
    assert {signed for _, signed in server.transport.sent if type(signed.message) is Checkpoint} == {checkpoint("c", 100)}


@pytest.mark.parametrize("way", ["submitted", "relayed"])
def test_the_ignored_client_gets_no_proposal_and_others_do(way):
    server = traitor("ignores")
    ignored = signed_request({"op": "get", "key": "x"}, 1, FIRST_CLIENT)
    served = signed_request({"op": "get", "key": "x"}, 1, ANOTHER_CLIENT)

    if way == "submitted":
        assert not server.submit(ignored).done()
        server.submit(served)
        server.step()
    else:
        deliver(server, [ignored, served])

    proposed = [signed.message.requests for receiver, signed in server.transport.sent if receiver == "b" and type(signed.message) is PrePrepare]
    assert proposed == [(served,)]


def test_a_traitor_that_ignores_a_client_still_votes():
    server = traitor("ignores", "b")
    deliver(server, [pre_prepare(FIRST, 1)])
    assert set(sent(server, Prepare)) == {"a", "c", "d"}
