"""A cluster of real processes can be killed, paused and cut off node by node, and comes back."""

import time

import pytest

from graft.configuration import load_cluster
from graft.fault_injection.client import RecordingClient
from graft.fault_injection.cluster import LocalCluster, free_addresses
from graft.linearizability.history import History

WAIT = 20.0


def wait_until(condition, what):
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.05)
    pytest.fail(f"timed out waiting for {what}")


def write(cluster, value):
    client = RecordingClient("writer", cluster.client_addresses.values(), History(), operation_seconds=WAIT)
    assert client.invoke({"op": "set", "key": "x", "value": value}) == {"ok": True, "value": value}


def agree(cluster):
    statuses = [cluster.status(node_id) for node_id in cluster.node_ids]
    return None not in statuses and len({(s["term"], s["leader"], s["last_applied"]) for s in statuses}) == 1 and statuses[0]["leader"]


def others(cluster, node_id):
    return [other for other in cluster.node_ids if other != node_id]


@pytest.fixture(scope="module", params=["http", "grpc"])
def cluster(tmp_path_factory, request):
    started = LocalCluster(tmp_path_factory.mktemp("cluster"), transport=request.param)
    try:
        started.start()
        yield started
    finally:
        started.stop()


@pytest.fixture
def leader(cluster):
    wait_until(lambda: agree(cluster), "the nodes to agree")
    return cluster.wait_for_leader()


def test_every_node_runs_with_the_chosen_transport(cluster):
    assert all(cluster.transport in process.args for process in cluster.processes.values())


def test_the_leader_is_the_one_every_node_names(cluster, leader):
    assert {cluster.status(node_id)["leader"] for node_id in cluster.node_ids} == {leader}


def test_a_killed_leader_is_replaced_and_catches_up_after_its_restart(cluster, leader):
    process = cluster.processes[leader]
    cluster.kill(leader)
    assert process.poll() is not None
    assert cluster.status(leader) is None
    write(cluster, "while killed")
    assert cluster.leader() in others(cluster, leader)
    cluster.restart(leader)
    wait_until(lambda: agree(cluster), "the restarted node to catch up")


def test_a_paused_leader_is_replaced_and_catches_up_when_it_wakes(cluster, leader):
    process = cluster.processes[leader]
    cluster.pause(leader)
    write(cluster, "while paused")
    assert process.poll() is None
    assert cluster.status(leader) is None
    assert cluster.leader() in others(cluster, leader)
    cluster.resume(leader)
    wait_until(lambda: agree(cluster), "the paused node to catch up")
    assert cluster.processes[leader] is process


def test_a_cut_off_leader_still_answers_clients_but_is_replaced_by_the_others(cluster, leader):
    cluster.cut_off(leader)
    before = cluster.status(leader)
    wait_until(lambda: cluster.leader() not in (None, leader), "a new leader")
    write(cluster, "while cut off")
    status = cluster.status(leader)
    assert status["term"] == before["term"]
    assert status["last_applied"] == before["last_applied"]
    cluster.reconnect(leader)
    wait_until(lambda: agree(cluster), "the reconnected node to catch up")


def test_a_cut_off_leader_steps_down_and_refuses_requests_at_once(cluster, leader):
    cluster.cut_off(leader)
    wait_until(lambda: cluster.status(leader)["role"] != "leader", "the cut-off leader to step down")
    history = History()
    client = RecordingClient("c1", [cluster.client_addresses[leader]], history, attempt_seconds=10, operation_seconds=0.01)
    started = time.monotonic()
    assert client.invoke({"op": "get", "key": "x"}) is None
    assert client.invoke({"op": "set", "key": "x", "value": 1}) is None
    assert time.monotonic() - started < 2
    cluster.reconnect(leader)
    wait_until(lambda: agree(cluster), "the reconnected node to catch up")


def test_cutting_off_a_follower_leaves_the_leader_in_place(cluster, leader):
    follower = others(cluster, leader)[0]
    cluster.cut_off(follower)
    write(cluster, "without a follower")
    time.sleep(1.5)
    assert cluster.leader() == leader
    assert cluster.status(follower)["last_applied"] < cluster.status(leader)["last_applied"]
    cluster.reconnect(follower)
    wait_until(lambda: agree(cluster), "the follower to catch up")


def test_a_slow_network_delays_writes_until_the_delay_is_taken_away(cluster, leader):
    def seconds_to_write(value):
        started = time.monotonic()
        write(cluster, value)
        return time.monotonic() - started

    cluster.slow_down(0.1)
    assert all(link.delay_seconds == 0.1 for link in cluster.links.values())
    slow = seconds_to_write("slow")
    cluster.slow_down(0.0)
    wait_until(lambda: agree(cluster), "every node to catch up")
    assert slow > 0.2
    assert seconds_to_write("fast") < slow


def test_without_a_leader_the_wait_ends(tmp_path):
    cluster = LocalCluster(tmp_path)
    assert cluster.leader() is None
    with pytest.raises(TimeoutError):
        cluster.wait_for_leader(timeout_seconds=0.2)
    cluster.stop()


def test_stop_ends_every_process_even_a_paused_one(tmp_path):
    cluster = LocalCluster(tmp_path)
    cluster.start()
    cluster.pause("a")
    cluster.stop()
    assert all(process.poll() is not None for process in cluster.processes.values())


def test_every_client_asks_the_leader_first(cluster, leader):
    clients = cluster.clients(3)
    assert len({client.client_id for client in clients}) == 3
    for client in clients:
        assert client.addresses[0] == cluster.client_addresses[leader]
        assert sorted(client.addresses) == sorted(cluster.client_addresses.values())
        assert client.invoke({"op": "set", "key": "x", "value": client.client_id}) == {"ok": True, "value": client.client_id}


def test_the_nodes_are_in_sync_only_when_all_of_them_applied_the_same(cluster, leader):
    follower = others(cluster, leader)[0]
    assert cluster.wait_until_in_sync() == leader
    cluster.cut_off(follower)
    write(cluster, "without a follower")
    assert cluster.leader_in_sync() is None
    with pytest.raises(TimeoutError):
        cluster.wait_until_in_sync(timeout_seconds=0.2)
    cluster.reconnect(follower)
    assert cluster.wait_until_in_sync() in cluster.node_ids


def test_a_killed_node_is_not_in_sync(cluster, leader):
    follower = others(cluster, leader)[0]
    cluster.kill(follower)
    assert cluster.leader_in_sync() is None
    cluster.restart(follower)
    cluster.wait_until_in_sync()


def test_without_relays_the_nodes_talk_to_each_other_directly(tmp_path):
    direct, relayed = LocalCluster(tmp_path, relayed=False), LocalCluster(tmp_path)
    assert direct.links == {} and len(relayed.links) == 6
    for node_id in direct.node_ids:
        direct.write_cluster_file(node_id)
        assert load_cluster(direct.cluster_file(node_id)).peer_addresses == direct.peer_addresses
        relayed.write_cluster_file(node_id)
        seen = load_cluster(relayed.cluster_file(node_id)).peer_addresses
        assert {peer for peer in relayed.node_ids if seen[peer] == relayed.peer_addresses[peer]} == {node_id}
    for link in relayed.links.values():
        link.stop()


def test_ports_come_from_a_range_the_system_never_gives_to_outgoing_connections():
    addresses = free_addresses(50)
    assert len(set(addresses)) == 50
    assert all(20000 <= port < 32000 for _, port in addresses)
