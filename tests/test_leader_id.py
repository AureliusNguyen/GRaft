"""Every node keeps track of who the current leader is, so that clients can be sent to it."""

import random

from graft.raft.messages import AppendEntries, AppendEntriesResponse, RequestVote, RequestVoteResponse
from graft.raft.node import RaftNode, Role, Settings
from tests.cluster import ELECTION_TIMEOUT, Cluster

TIMEOUT = 10
HEARTBEAT = 3


def make_node(node_id="a", peers=("b", "c")):
    return RaftNode(
        Settings(
            node_id=node_id,
            peers=list(peers),
            election_timeout=TIMEOUT,
            heartbeat_interval=HEARTBEAT,
        ),
        rng=random.Random(0),
    )


def start_election(node):
    term_before = node.current_term
    for _ in range(3 * TIMEOUT):
        if node.current_term == term_before:
            node.tick()
    assert node.current_term == term_before + 1


def win_election(node):
    for peer in node.peers:
        node.handle_request_vote_response(
            RequestVoteResponse(
                sender=peer, receiver=node.node_id, term=node.current_term, vote_granted=True
            )
        )
    assert node.role == Role.LEADER


def heartbeat(node, sender, term, prev_log_index=0, prev_log_term=0):
    [response] = node.handle_append_entries(
        AppendEntries(
            sender=sender,
            receiver=node.node_id,
            term=term,
            prev_log_index=prev_log_index,
            prev_log_term=prev_log_term,
            entries=(),
            leader_commit=0,
        )
    )
    return response


def vote_request(node, sender, term):
    return node.handle_request_vote(
        RequestVote(sender=sender, receiver=node.node_id, term=term, last_log_index=0, last_log_term=0)
    )


def test_a_new_node_knows_no_leader():
    assert make_node().leader_id is None


def test_a_heartbeat_tells_a_follower_who_leads():
    node = make_node()
    heartbeat(node, "b", term=1)
    assert node.leader_id == "b"


def test_a_follower_keeps_its_leader_between_heartbeats():
    node = make_node()
    heartbeat(node, "c", term=1)
    for _ in range(TIMEOUT - 1):
        node.tick()
    assert node.leader_id == "c"


def test_a_leader_of_a_newer_term_replaces_the_old_one():
    node = make_node()
    heartbeat(node, "b", term=1)
    heartbeat(node, "c", term=2)
    assert node.leader_id == "c"


def test_a_heartbeat_from_an_old_leader_changes_nothing():
    node = make_node()
    heartbeat(node, "c", term=5)
    response = heartbeat(node, "b", term=3)
    assert response.success is False
    assert node.leader_id == "c"


def test_the_sender_is_the_leader_even_when_its_entries_do_not_attach():
    node = make_node()
    response = heartbeat(node, "b", term=1, prev_log_index=4, prev_log_term=1)
    assert response.success is False
    assert node.leader_id == "b"


def test_a_node_that_starts_an_election_knows_no_leader():
    node = make_node()
    heartbeat(node, "b", term=1)
    start_election(node)
    assert node.leader_id is None


def test_a_node_that_wins_is_its_own_leader():
    node = make_node(node_id="n1", peers=("n2", "n3"))
    start_election(node)
    win_election(node)
    assert node.leader_id == "n1"


def test_a_node_with_no_peers_is_its_own_leader():
    node = make_node(peers=())
    start_election(node)
    assert node.role == Role.LEADER
    assert node.leader_id == "a"


def test_a_candidate_that_gives_up_learns_the_leader():
    node = make_node()
    start_election(node)
    heartbeat(node, "c", term=node.current_term)
    assert node.role == Role.FOLLOWER
    assert node.leader_id == "c"


def test_granting_a_vote_in_a_newer_term_forgets_the_old_leader():
    node = make_node()
    heartbeat(node, "b", term=1)
    vote_request(node, "c", term=2)
    assert node.voted_for == "c"
    assert node.leader_id is None


def test_a_vote_request_from_the_same_term_keeps_the_leader():
    node = make_node()
    heartbeat(node, "b", term=1)
    vote_request(node, "c", term=1)
    assert node.leader_id == "b"


def test_a_leader_that_steps_down_knows_no_leader():
    node = make_node()
    start_election(node)
    win_election(node)
    node.handle_append_entries_response(
        AppendEntriesResponse(sender="b", receiver="a", term=9, success=False, match_index=0)
    )
    assert node.role == Role.FOLLOWER
    assert node.leader_id is None


def test_a_leader_that_steps_down_for_a_new_leader_learns_it():
    node = make_node()
    start_election(node)
    win_election(node)
    heartbeat(node, "c", term=node.current_term + 1)
    assert node.leader_id == "c"


def test_a_vote_response_from_a_higher_term_forgets_the_leader():
    node = make_node()
    heartbeat(node, "b", term=1)
    node.handle_request_vote_response(
        RequestVoteResponse(sender="c", receiver="a", term=4, vote_granted=False)
    )
    assert node.leader_id is None


def test_every_node_in_a_settled_cluster_names_the_same_leader():
    for node_ids in (("a", "b", "c"), ("a", "b", "c", "d", "e"), ("a",)):
        for seed in range(40):
            cluster = Cluster(node_ids, seed)
            assert cluster.run_until(cluster.is_stable, 50 * ELECTION_TIMEOUT), f"seed {seed}"
            cluster.run(HEARTBEAT + 2)
            [leader] = cluster.leaders()
            assert {node.leader_id for node in cluster.running_nodes()} == {leader}, f"seed {seed}"


def test_followers_learn_the_new_leader_after_the_old_one_stops():
    for seed in range(40):
        cluster = Cluster(("a", "b", "c", "d", "e"), seed)
        assert cluster.run_until(cluster.is_stable, 50 * ELECTION_TIMEOUT), f"seed {seed}"
        [old_leader] = cluster.leaders()
        cluster.stop(old_leader)
        assert cluster.run_until(cluster.is_stable, 50 * ELECTION_TIMEOUT), f"seed {seed}"
        cluster.run(HEARTBEAT + 2)
        [new_leader] = cluster.leaders()
        assert new_leader != old_leader
        assert {node.leader_id for node in cluster.running_nodes()} == {new_leader}, f"seed {seed}"
