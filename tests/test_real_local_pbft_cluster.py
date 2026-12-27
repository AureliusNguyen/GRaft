"""A cluster of real PBFT replicas can be killed, restarted and cut off, and names its primary once enough replicas agree."""

import pytest

from graft.configuration import load_cluster
from graft.fault_injection.pbft_cluster import LocalPbftCluster


@pytest.fixture(scope="module", params=[("http", True), ("grpc", False)], ids=["http-relayed", "grpc-direct"])
def cluster(tmp_path_factory, request):
    transport, relayed = request.param
    started = LocalPbftCluster(tmp_path_factory.mktemp("pbft"), transport=transport, relayed=relayed, client_count=3)
    try:
        started.start()
        started.wait_until_in_sync()
        yield started
    finally:
        started.stop()


def test_every_replica_and_client_has_a_key_of_its_own_in_every_cluster_file(cluster):
    for node_id in cluster.node_ids:
        described = load_cluster(cluster.cluster_file(node_id))
        assert described.protocol == "pbft"
        assert described.public_keys == cluster.public_keys
        assert set(described.client_public_keys) == {"client0", "client1", "client2"}
    assert len(set(cluster.public_keys.values())) == 4


def test_clients_write_and_read(cluster):
    writer, reader = cluster.clients(2)
    assert writer.invoke({"op": "set", "key": "x", "value": 5}) == {"ok": True, "value": 5}
    assert reader.invoke({"op": "get", "key": "x"}) == {"ok": True, "value": 5}


def test_a_client_made_again_is_still_answered(cluster):
    for value in (1, 2):
        [client] = cluster.clients(1)
        assert client.invoke({"op": "set", "key": "y", "value": value}) == {"ok": True, "value": value}


def test_a_killed_primary_is_replaced_and_catches_up_after_its_restart(cluster):
    primary = cluster.wait_until_in_sync()
    cluster.kill(primary)
    [client] = cluster.clients(1)
    assert client.invoke({"op": "set", "key": "x", "value": "without"}) == {"ok": True, "value": "without"}
    assert cluster.wait_for_leader() != primary
    assert cluster.leader_in_sync() is None
    cluster.restart(primary)
    assert cluster.wait_until_in_sync() != primary


def test_a_cut_off_primary_is_replaced(cluster):
    if not cluster.links:
        pytest.skip("only links can be cut")
    primary = cluster.wait_until_in_sync()
    cluster.cut_off(primary)
    [client] = cluster.clients(1)
    assert client.invoke({"op": "set", "key": "x", "value": "cut"}) == {"ok": True, "value": "cut"}
    assert cluster.wait_for_leader() != primary
    cluster.reconnect(primary)
    cluster.wait_until_in_sync()


@pytest.mark.parametrize(
    ("views", "expected"),
    [((0, 0, 0, 0), "a"), ((1, 1, 1, 0), "b"), ((1, 1, 1, None), "b"), ((0, 0, 1, 1), None), ((4, 4, 4, 0), "a"), ((0, 0, 4, 4), None), ((0, 0, None, None), None), ((1, 1, 0, None), None), ((None,) * 4, None)],
)
def test_the_primary_is_the_one_enough_replicas_name(tmp_path, monkeypatch, views, expected):
    cluster = LocalPbftCluster(tmp_path, relayed=False, client_count=1)
    seen = dict(zip("abcd", views))
    monkeypatch.setattr(cluster, "status", lambda node_id: None if seen[node_id] is None else {"view": seen[node_id], "primary": "abcd"[seen[node_id] % 4]})
    assert cluster.leader() == expected
