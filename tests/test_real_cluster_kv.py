"""Three separate processes serve a replicated key-value store over HTTP and keep its data when nodes are killed, all at once included."""

import http.client
import json
import shutil
import time

import pytest

from tests.test_real_processes import (
    NODE_IDS,
    NodeProcess,
    ports_in,
    write_cluster_file,
    create_all,
    run_script,
    is_stable,
    leaders,
    wait_for,
)

HOST = "127.0.0.1"


class KvCluster:
    def __init__(self, folder, transport=None):
        self.transport = transport
        self.cluster_file = write_cluster_file(folder)
        self.data_dir = folder / "data"
        create_all(self.cluster_file, self.data_dir)
        self.nodes = {
            node_id: NodeProcess(node_id, self.cluster_file, self.data_dir, transport) for node_id in NODE_IDS
        }

    def running(self):
        return [node for node in self.nodes.values() if node.process.poll() is None]

    def api_port(self, node_id):
        return ports_in(self.cluster_file)[node_id][1]

    def request(self, node_id, method, path, body=None):
        connection = http.client.HTTPConnection(HOST, self.api_port(node_id), timeout=10)
        connection.request(method, path, body=body)
        response = connection.getresponse()
        text = response.read().decode()
        connection.close()
        return response.status, json.loads(text), dict(response.getheaders())

    def put(self, node_id, key, value):
        return self.request(node_id, "PUT", f"/kv/{key}", json.dumps(value))

    def get(self, node_id, key):
        return self.request(node_id, "GET", f"/kv/{key}")

    def status(self, node_id):
        try:
            return self.request(node_id, "GET", "/status")[1]
        except OSError:
            return None

    def wait_until_stable(self):
        nodes = self.running()
        wait_for(lambda: is_stable(nodes), "a stable leader", nodes)
        [leader] = leaders(nodes)
        wait_for(
            lambda: all((self.status(node.node_id) or {}).get("leader") == leader.node_id for node in nodes),
            "every node to name the leader",
            nodes,
        )
        return leader.node_id

    def wait_until_applied(self, index):
        nodes = self.running()
        wait_for(
            lambda: all((self.status(node.node_id) or {}).get("last_applied", 0) >= index for node in nodes),
            f"every node to apply index {index}",
            nodes,
        )

    def wait_until_all_is_applied(self, leader):
        newest = self.status(leader)["last_index"]
        self.wait_until_applied(newest)
        return newest

    def kill_all(self):
        for node in self.nodes.values():
            node.kill()

    def start(self, node_id):
        self.nodes[node_id] = NodeProcess(node_id, self.cluster_file, self.data_dir, self.transport)

    def restart_all(self):
        self.kill_all()
        for node_id in NODE_IDS:
            self.start(node_id)

    def wait_for_status(self):
        nodes = self.running()
        wait_for(lambda: all(self.status(node.node_id) for node in nodes), "every node to answer /status", nodes)
        return {node.node_id: self.status(node.node_id) for node in nodes}

    def database_files(self, node_id):
        folder = self.data_dir / node_id
        return {path.name: path.stat().st_ino for path in folder.iterdir() if path.suffix == ".db"}


@pytest.fixture
def cluster(tmp_path):
    started = KvCluster(tmp_path)
    yield started
    started.kill_all()


def followers_of(leader):
    return [node_id for node_id in NODE_IDS if node_id != leader]


def test_a_value_written_to_the_leader_can_be_read_back(cluster):
    leader = cluster.wait_until_stable()
    assert cluster.put(leader, "x", "1")[:2] == (200, {"ok": True, "value": "1"})
    assert cluster.get(leader, "x")[:2] == (200, {"ok": True, "value": "1"})


def test_every_node_reports_its_state(cluster):
    leader = cluster.wait_until_stable()
    cluster.put(leader, "x", "1")
    newest = cluster.wait_until_all_is_applied(leader)
    assert newest >= 2
    for node_id in NODE_IDS:
        status = cluster.status(node_id)
        assert status["node_id"] == node_id
        assert status["leader"] == leader
        assert status["role"] == ("leader" if node_id == leader else "follower")
        assert status["last_index"] >= newest and status["commit_index"] >= newest


def test_a_follower_sends_the_client_to_the_leader(cluster):
    leader = cluster.wait_until_stable()
    follower = followers_of(leader)[0]
    status, body, headers = cluster.put(follower, "x", "1")
    assert status == 307
    assert body == {"ok": False, "error": "not_leader", "leader": leader}
    assert headers["Location"] == f"http://{HOST}:{cluster.api_port(leader)}/kv/x"
    assert cluster.get(leader, "x")[1] == {"ok": True, "value": None}


def test_a_write_reaches_the_store_of_every_node(cluster):
    leader = cluster.wait_until_stable()
    for number in range(5):
        assert cluster.put(leader, f"key{number}", number)[0] == 200
    newest = cluster.wait_until_all_is_applied(leader)
    assert newest >= 6
    for node_id in NODE_IDS:
        assert cluster.status(node_id)["last_applied"] >= newest


def test_data_survives_when_the_leader_is_killed(cluster):
    old_leader = cluster.wait_until_stable()
    assert cluster.put(old_leader, "x", "before")[0] == 200
    cluster.wait_until_all_is_applied(old_leader)

    cluster.nodes[old_leader].kill()
    new_leader = cluster.wait_until_stable()
    assert new_leader != old_leader
    assert cluster.get(new_leader, "x")[:2] == (200, {"ok": True, "value": "before"})
    assert cluster.put(new_leader, "y", "after")[0] == 200
    assert cluster.get(new_leader, "y")[1] == {"ok": True, "value": "after"}


def test_a_restarted_node_catches_up_with_the_data(cluster):
    old_leader = cluster.wait_until_stable()
    cluster.put(old_leader, "x", "1")
    cluster.nodes[old_leader].kill()
    new_leader = cluster.wait_until_stable()
    cluster.put(new_leader, "y", "2")
    newest = cluster.status(new_leader)["last_index"]

    cluster.start(old_leader)
    cluster.wait_until_stable()
    cluster.wait_until_applied(newest)
    status = cluster.status(old_leader)
    assert status["role"] == "follower"
    assert status["last_applied"] >= newest


def test_writes_keep_working_through_a_leader_change(cluster):
    leader = cluster.wait_until_stable()
    for number in range(3):
        assert cluster.put(leader, f"before{number}", number)[0] == 200
    cluster.nodes[leader].kill()
    leader = cluster.wait_until_stable()
    for number in range(3):
        assert cluster.put(leader, f"after{number}", number)[0] == 200
    for number in range(3):
        assert cluster.get(leader, f"before{number}")[1] == {"ok": True, "value": number}
        assert cluster.get(leader, f"after{number}")[1] == {"ok": True, "value": number}


def test_acknowledged_writes_survive_killing_every_node(cluster):
    leader = cluster.wait_until_stable()
    for number in range(4):
        assert cluster.put(leader, f"key{number}", number)[0] == 200
    cluster.wait_until_all_is_applied(leader)
    old_term = cluster.status(leader)["term"]

    cluster.restart_all()
    leader = cluster.wait_until_stable()
    assert cluster.status(leader)["term"] > old_term
    for number in range(4):
        assert cluster.get(leader, f"key{number}")[:2] == (200, {"ok": True, "value": number})


def test_every_node_still_holds_its_log_right_after_a_full_restart(cluster):
    leader = cluster.wait_until_stable()
    for number in range(5):
        assert cluster.put(leader, f"key{number}", number)[0] == 200
    newest = cluster.wait_until_all_is_applied(leader)
    assert newest >= 6
    terms = {node_id: cluster.status(node_id)["term"] for node_id in NODE_IDS}

    cluster.restart_all()
    for node_id, status in cluster.wait_for_status().items():
        assert status["last_index"] >= newest, f"{node_id} came back with {status['last_index']} entries"
        assert status["term"] >= terms[node_id]


def test_an_idle_cluster_serves_its_data_again_after_a_full_restart_without_any_request(cluster):
    leader = cluster.wait_until_stable()
    for number in range(5):
        assert cluster.put(leader, f"key{number}", number)[0] == 200
    newest = cluster.wait_until_all_is_applied(leader)

    cluster.restart_all()
    cluster.wait_for_status()
    cluster.wait_until_applied(newest)
    statuses = cluster.wait_for_status()
    assert all(status["commit_index"] >= newest for status in statuses.values())
    assert all(status["last_index"] > newest for status in statuses.values())


def test_writes_continue_after_a_full_restart(cluster):
    leader = cluster.wait_until_stable()
    assert cluster.put(leader, "before", "restart")[0] == 200
    cluster.wait_until_all_is_applied(leader)

    cluster.restart_all()
    leader = cluster.wait_until_stable()
    assert cluster.put(leader, "after", "restart")[:2] == (200, {"ok": True, "value": "restart"})
    assert cluster.get(leader, "before")[1] == {"ok": True, "value": "restart"}
    newest = cluster.status(leader)["last_index"]
    cluster.wait_until_applied(newest)
    assert all(cluster.status(node_id)["last_applied"] >= newest for node_id in NODE_IDS)


def test_data_survives_two_full_restarts_in_a_row(cluster):
    leader = cluster.wait_until_stable()
    assert cluster.put(leader, "x", "first")[0] == 200
    cluster.wait_until_all_is_applied(leader)
    cluster.restart_all()
    leader = cluster.wait_until_stable()
    assert cluster.put(leader, "y", "second")[0] == 200
    cluster.wait_until_all_is_applied(leader)
    cluster.restart_all()
    leader = cluster.wait_until_stable()
    assert cluster.get(leader, "x")[1] == {"ok": True, "value": "first"}
    assert cluster.get(leader, "y")[1] == {"ok": True, "value": "second"}


def test_a_restart_neither_deletes_nor_replaces_a_database_file(cluster):
    leader = cluster.wait_until_stable()
    assert cluster.put(leader, "x", "1")[0] == 200
    cluster.wait_until_all_is_applied(leader)
    cluster.kill_all()
    before = {node_id: cluster.database_files(node_id) for node_id in NODE_IDS}
    assert all("raft.db" in files for files in before.values())

    for node_id in NODE_IDS:
        cluster.start(node_id)
    cluster.wait_until_stable()
    assert {node_id: cluster.database_files(node_id) for node_id in NODE_IDS} == before


def test_a_node_that_lost_only_its_store_rebuilds_it(cluster):
    leader = cluster.wait_until_stable()
    for number in range(3):
        assert cluster.put(leader, f"key{number}", number)[0] == 200
    cluster.wait_until_all_is_applied(leader)
    victim = followers_of(leader)[0]
    cluster.nodes[victim].kill()
    (cluster.data_dir / victim / "store.db").unlink(missing_ok=True)
    assert cluster.put(leader, "later", "write")[0] == 200
    newest = cluster.status(leader)["last_index"]

    cluster.start(victim)
    cluster.wait_until_stable()
    cluster.wait_until_applied(newest)
    assert cluster.status(victim)["last_applied"] >= newest


def test_a_node_whose_folder_was_wiped_refuses_to_run_and_the_others_carry_on(cluster):
    leader = cluster.wait_until_stable()
    assert cluster.put(leader, "x", "1")[0] == 200
    cluster.wait_until_all_is_applied(leader)
    victim = followers_of(leader)[0]
    cluster.nodes[victim].kill()
    shutil.rmtree(cluster.data_dir / victim)

    result = run_script("run", victim, cluster.cluster_file, cluster.data_dir)
    assert result.returncode != 0
    assert not (cluster.data_dir / victim).exists()
    assert cluster.put(leader, "y", "2")[:2] == (200, {"ok": True, "value": "2"})
    assert cluster.get(leader, "x")[1] == {"ok": True, "value": "1"}


def test_a_cluster_moved_to_new_addresses_keeps_its_data(cluster):
    leader = cluster.wait_until_stable()
    assert cluster.put(leader, "x", "kept")[0] == 200
    cluster.wait_until_all_is_applied(leader)
    old_ports = ports_in(cluster.cluster_file)
    cluster.kill_all()

    write_cluster_file(cluster.cluster_file.parent)
    assert set(ports_in(cluster.cluster_file)[node_id] for node_id in NODE_IDS).isdisjoint(old_ports.values())
    for node_id in NODE_IDS:
        cluster.start(node_id)
    leader = cluster.wait_until_stable()
    assert cluster.get(leader, "x")[:2] == (200, {"ok": True, "value": "kept"})
    assert cluster.put(leader, "y", "new")[0] == 200


def test_a_cluster_whose_nodes_talk_over_grpc_serves_data_and_survives_a_full_restart(tmp_path):
    cluster = KvCluster(tmp_path, transport="grpc")
    try:
        leader = cluster.wait_until_stable()
        assert cluster.put(leader, "x", "over grpc")[:2] == (200, {"ok": True, "value": "over grpc"})
        assert cluster.get(leader, "x")[:2] == (200, {"ok": True, "value": "over grpc"})
        cluster.wait_until_all_is_applied(leader)

        cluster.nodes[leader].kill()
        new_leader = cluster.wait_until_stable()
        assert new_leader != leader
        assert cluster.get(new_leader, "x")[1] == {"ok": True, "value": "over grpc"}

        cluster.restart_all()
        leader = cluster.wait_until_stable()
        assert cluster.get(leader, "x")[1] == {"ok": True, "value": "over grpc"}
    finally:
        cluster.kill_all()
