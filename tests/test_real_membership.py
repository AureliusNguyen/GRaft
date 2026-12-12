"""Four separate processes start as a cluster of three, take the fourth in over HTTP, lose a founding node, and keep their members across a restart."""

import http.client
import json
import shutil

import pytest

from tests.test_real_processes import NodeProcess, create_all, free_ports, wait_for

HOST = "127.0.0.1"
FOUNDING = ("a", "b", "c")
ALL = ("a", "b", "c", "d")


class GrowingCluster:
    def __init__(self, folder):
        ports = free_ports(2 * len(ALL))
        self.api_ports = {}
        nodes = {}
        for position, node_id in enumerate(ALL):
            nodes[node_id] = {"peer": f"{HOST}:{ports[2 * position]}", "client": f"{HOST}:{ports[2 * position + 1]}"}
            self.api_ports[node_id] = ports[2 * position + 1]
        nodes["d"]["joining"] = True
        self.cluster_file = folder / "cluster.json"
        self.cluster_file.write_text(json.dumps({"nodes": nodes}))
        self.data_dir = folder / "data"
        create_all(self.cluster_file, self.data_dir, ALL)
        self.nodes = {}
        for node_id in ALL:
            self.start(node_id)

    def start(self, node_id):
        self.nodes[node_id] = NodeProcess(node_id, self.cluster_file, self.data_dir)

    def running(self):
        return [node for node in self.nodes.values() if node.process.poll() is None]

    def kill(self, node_id):
        self.nodes[node_id].kill()

    def kill_all(self):
        for node in self.nodes.values():
            node.kill()

    def request(self, node_id, method, path, body=None):
        connection = http.client.HTTPConnection(HOST, self.api_ports[node_id], timeout=10)
        connection.request(method, path, body=body)
        response = connection.getresponse()
        text = response.read().decode()
        connection.close()
        return response.status, json.loads(text), dict(response.getheaders())

    def status(self, node_id):
        try:
            return self.request(node_id, "GET", "/status")[1]
        except OSError:
            return None

    def statuses(self):
        return {node.node_id: self.status(node.node_id) or {} for node in self.running()}

    def leader(self):
        leaders = [node_id for node_id, status in self.statuses().items() if status.get("role") == "leader"]
        return leaders[0] if len(leaders) == 1 else None

    def wait_for_leader(self):
        wait_for(lambda: self.leader() is not None, "one leader", self.running())
        return self.leader()

    def ask_the_leader(self, method, path, body=None):
        answer = {}

        def asked():
            leader = self.leader()
            if leader is None:
                return False
            answer["result"] = self.request(leader, method, path, body)
            return answer["result"][0] == 200

        wait_for(asked, f"{method} {path} to succeed", self.running())
        return answer["result"][1]

    def wait_for_members(self, members, node_ids):
        wait_for(
            lambda: all(sorted(self.statuses().get(node_id, {}).get("members", [])) == sorted(members) for node_id in node_ids),
            f"{node_ids} to name {members} as members",
            self.running(),
        )

    def wait_for_value(self, key, value, node_ids):
        def everyone_has_it():
            statuses = self.statuses()
            newest = max((status.get("last_index", 0) for status in statuses.values()), default=0)
            return all(statuses.get(node_id, {}).get("last_applied", -1) >= newest for node_id in node_ids)

        wait_for(everyone_has_it, f"{node_ids} to apply everything", self.running())
        assert self.ask_the_leader("GET", f"/kv/{key}")["value"] == value


@pytest.fixture
def cluster(tmp_path):
    started = GrowingCluster(tmp_path)
    yield started
    started.kill_all()
    shutil.rmtree(tmp_path, ignore_errors=True)


def test_a_fourth_process_joins_over_http_and_the_cluster_survives_losing_a_founding_node(cluster):
    leader = cluster.wait_for_leader()
    assert leader in FOUNDING
    cluster.wait_for_members(FOUNDING, FOUNDING)
    assert cluster.status("d")["role"] == "follower"
    cluster.ask_the_leader("PUT", "/kv/x", json.dumps("before"))

    answer = cluster.ask_the_leader("PUT", "/members/d")
    assert sorted(answer["members"]) == list(ALL)
    cluster.wait_for_members(ALL, ALL)
    cluster.wait_for_value("x", "before", ALL)

    lost = next(node_id for node_id in FOUNDING if node_id != cluster.wait_for_leader())
    cluster.kill(lost)
    rest = [node_id for node_id in ALL if node_id != lost]
    cluster.ask_the_leader("PUT", "/kv/x", json.dumps("three of four"))
    cluster.wait_for_value("x", "three of four", rest)

    answer = cluster.ask_the_leader("DELETE", f"/members/{lost}")
    assert sorted(answer["members"]) == sorted(rest)
    cluster.wait_for_members(rest, rest)

    cluster.kill_all()
    for node_id in rest:
        cluster.start(node_id)
    cluster.wait_for_leader()
    cluster.wait_for_members(rest, rest)
    cluster.ask_the_leader("PUT", "/kv/y", json.dumps("after the restart"))
    cluster.wait_for_value("x", "three of four", rest)
    cluster.wait_for_value("y", "after the restart", rest)


def test_a_node_that_is_already_a_member_can_be_added_again_without_harm(cluster):
    cluster.wait_for_leader()
    answer = cluster.ask_the_leader("PUT", "/members/b")
    assert sorted(answer["members"]) == list(FOUNDING)
    leader = cluster.wait_for_leader()
    status, body, _ = cluster.request(leader, "PUT", "/members/zzz")
    assert status == 409 and body["error"] == "configuration_refused"
