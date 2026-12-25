"""Four separate processes run as PBFT replicas with keys of their own, execute signed requests of a client over HTTP, and replace a primary that is killed."""

import http.client
import json
import re
import stat
import threading
import time
from pathlib import Path

import pytest

from graft.pbft.client.client import Client
from graft.pbft.client.http_client import HttpClient
from graft.pbft.client.timestamp_file import TimestampFile
from graft.signing import SignedMessage, generate_private_key, public_key_of
from graft.transport.http_json.serde import deserialize, serialize
from tests.test_real_processes import NodeProcess, files_under, free_ports, is_listening, run_script, wait_for

HOST = "127.0.0.1"
REPLICA_IDS = ("a", "b", "c", "d")
CLIENT_KEYS = {client_id: generate_private_key() for client_id in ("c1", "c2", "c3", "c4")}
PUBLIC_KEY_LINE = re.compile(r"^public_key: ([0-9a-f]{64})$", re.MULTILINE)
VIEW_LINE = re.compile(r"^replica_id: (\w+), view: (\d+)$")
BUSY_SECONDS = 15.0
SET_X = {"op": "set", "key": "x", "value": [1, {"deep": None}]}


def write_pbft_file(folder, public_keys=None, clients=CLIENT_KEYS, ports=None, client_public_keys=None):
    ports = ports or free_ports(2 * len(REPLICA_IDS))
    nodes = {}
    for position, replica_id in enumerate(REPLICA_IDS):
        nodes[replica_id] = {"peer": f"{HOST}:{ports[2 * position]}", "client": f"{HOST}:{ports[2 * position + 1]}"}
        if public_keys and replica_id in public_keys:
            nodes[replica_id]["public_key"] = public_keys[replica_id]
    path = Path(folder) / "cluster.json"
    client_public_keys = client_public_keys or {client_id: public_key_of(key).hex() for client_id, key in clients.items()}
    path.write_text(json.dumps({"protocol": "pbft", "nodes": nodes, "clients": client_public_keys}))
    return path, ports


def create_replica(replica_id, cluster_file, data_dir):
    result = run_script("create", replica_id, cluster_file, data_dir)
    assert result.returncode == 0, f"create {replica_id} failed: {result.stdout}{result.stderr}"
    [public_key] = PUBLIC_KEY_LINE.findall(result.stdout)
    return public_key


def output_of(result):
    return result.stdout + result.stderr


def views(node):
    matches = (VIEW_LINE.match(line) for line in list(node.lines))
    return [int(match.group(2)) for match in matches if match and match.group(1) == node.node_id]


class PbftProcesses:
    def __init__(self, folder, transport=None, client_public_keys=None):
        self.data_dir = folder / "data"
        self.cluster_file, ports = write_pbft_file(folder, client_public_keys=client_public_keys)
        public_keys = {replica_id: create_replica(replica_id, self.cluster_file, self.data_dir) for replica_id in REPLICA_IDS}
        write_pbft_file(folder, public_keys, ports=ports, client_public_keys=client_public_keys)
        self.public_keys = {replica_id: bytes.fromhex(key) for replica_id, key in public_keys.items()}
        self.client_ports = {replica_id: ports[2 * position + 1] for position, replica_id in enumerate(REPLICA_IDS)}
        self.peer_ports = {replica_id: ports[2 * position] for position, replica_id in enumerate(REPLICA_IDS)}
        self.nodes = {replica_id: NodeProcess(replica_id, self.cluster_file, self.data_dir, transport) for replica_id in REPLICA_IDS}

    def running(self):
        return [node for node in self.nodes.values() if node.process.poll() is None]

    def kill_all(self):
        for node in self.nodes.values():
            node.kill()

    def request(self, replica_id, method, path, body=None, timeout=10):
        connection = http.client.HTTPConnection(HOST, self.client_ports[replica_id], timeout=timeout)
        connection.request(method, path, body=body)
        response = connection.getresponse()
        text = response.read().decode()
        connection.close()
        return response.status, text

    def post(self, replica_id, signed):
        return self.request(replica_id, "POST", "/request", serialize(signed))

    def status(self, replica_id):
        try:
            return json.loads(self.request(replica_id, "GET", "/status", timeout=2)[1])
        except OSError:
            return None

    def statuses(self, part):
        return {node.node_id: (self.status(node.node_id) or {}).get(part) for node in self.running()}

    def wait_until_serving(self):
        ports = list(self.client_ports.values()) + list(self.peer_ports.values())
        wait_for(lambda: all(is_listening(port) for port in ports), "every replica to listen", self.running())

    def client_addresses(self):
        return {replica_id: (HOST, port) for replica_id, port in self.client_ports.items()}

    def client(self, client_id="c1"):
        return Client(client_id, CLIENT_KEYS[client_id], self.public_keys)

    def deliver(self, client, signed):
        answers = {}

        def ask(replica_id):
            try:
                answers[replica_id] = self.post(replica_id, signed)
            except OSError:
                answers[replica_id] = (None, "")

        threads = [threading.Thread(target=ask, args=(node.node_id,)) for node in self.running()]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for status, text in answers.values():
            if status == 200:
                client.handle_reply(deserialize(text))
        return answers

    def invoke(self, client, operation, wait=30.0):
        signed = client.request(operation)
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            answers = self.deliver(client, signed)
            if client.accepted_result() is not None:
                return client.accepted_result()
            time.sleep(0.2)
        output = "\n".join(f"--- {node.node_id} ---\n" + "\n".join(node.lines[-15:]) for node in self.nodes.values())
        pytest.fail(f"no result was accepted for {operation}, last answers {answers}\n{output}")


@pytest.fixture
def started(tmp_path):
    running = []

    def start(transport=None):
        processes = PbftProcesses(tmp_path, transport)
        running.append(processes)
        processes.wait_until_serving()
        return processes

    yield start
    for processes in running:
        processes.kill_all()


@pytest.fixture
def replicas(started):
    return started()


@pytest.fixture
def pbft_file(tmp_path_factory):
    return write_pbft_file(tmp_path_factory.mktemp("config"))[0]


def test_create_makes_a_private_key_prints_the_public_key_and_exits(tmp_path, pbft_file):
    result = run_script("create", "b", pbft_file, tmp_path)
    assert result.returncode == 0
    assert files_under(tmp_path) == ["b", "b/pbft.db", "b/private_key"]
    text = (tmp_path / "b" / "private_key").read_text()
    assert re.fullmatch("[0-9a-f]{64}", text)
    assert PUBLIC_KEY_LINE.findall(result.stdout) == [public_key_of(bytes.fromhex(text)).hex()]
    assert text not in output_of(result)


def test_the_private_key_can_be_read_by_its_owner_only(tmp_path, pbft_file):
    create_replica("a", pbft_file, tmp_path)
    assert stat.S_IMODE((tmp_path / "a" / "private_key").stat().st_mode) == 0o600


def test_every_replica_gets_a_key_of_its_own(tmp_path, pbft_file):
    keys = [create_replica(replica_id, pbft_file, tmp_path) for replica_id in REPLICA_IDS]
    assert len(set(keys)) == 4
    assert len({(tmp_path / replica_id / "private_key").read_text() for replica_id in REPLICA_IDS}) == 4


def test_create_refuses_a_replica_that_already_has_a_key_and_leaves_the_key_alone(tmp_path, pbft_file):
    create_replica("a", pbft_file, tmp_path)
    before = (tmp_path / "a" / "private_key").read_text()
    result = run_script("create", "a", pbft_file, tmp_path)
    assert result.returncode != 0
    assert "public_key" not in output_of(result)
    assert (tmp_path / "a" / "private_key").read_text() == before


def test_create_in_a_raft_cluster_still_makes_a_saved_state_and_no_key(tmp_path):
    pbft_file, ports = write_pbft_file(tmp_path)
    content = json.loads(pbft_file.read_text())
    content["protocol"] = "raft"
    pbft_file.write_text(json.dumps(content))
    data_dir = tmp_path / "data"
    result = run_script("create", "a", pbft_file, data_dir)
    assert result.returncode == 0
    assert files_under(data_dir) == ["a", "a/raft.db"]
    assert "public_key" not in output_of(result)


def test_run_refuses_a_replica_that_was_never_created_and_creates_nothing(tmp_path, pbft_file):
    result = run_script("run", "a", pbft_file, tmp_path)
    assert result.returncode != 0
    assert "create" in output_of(result) and "Traceback" not in output_of(result)
    assert files_under(tmp_path) == []


def created(folder, leave_out=(), replace=None):
    pbft_file, ports = write_pbft_file(folder)
    data_dir = folder / "data"
    public_keys = {replica_id: create_replica(replica_id, pbft_file, data_dir) for replica_id in REPLICA_IDS}
    public_keys.update(replace or {})
    for replica_id in leave_out:
        del public_keys[replica_id]
    write_pbft_file(folder, public_keys, ports=ports)
    return pbft_file, data_dir


@pytest.mark.parametrize("missing", ["a", "c"])
def test_run_refuses_a_cluster_file_that_lacks_the_public_key_of_a_replica_and_names_it(tmp_path, missing):
    pbft_file, data_dir = created(tmp_path, leave_out=(missing,))
    result = run_script("run", "a", pbft_file, data_dir)
    assert result.returncode != 0
    assert "public_key" in output_of(result) and repr(missing) in output_of(result)
    assert "Traceback" not in output_of(result)


def test_run_refuses_a_replica_whose_private_key_does_not_belong_to_its_public_key_in_the_file(tmp_path):
    pbft_file, data_dir = created(tmp_path, replace={"b": public_key_of(generate_private_key()).hex()})
    result = run_script("run", "b", pbft_file, data_dir)
    assert result.returncode != 0
    assert "Traceback" not in output_of(result)
    assert "key" in output_of(result)


@pytest.mark.parametrize("content", ["", "not a key", "0a" * 31, "0a" * 33, "zz" * 32])
def test_run_refuses_a_private_key_file_that_is_damaged(tmp_path, content):
    pbft_file, data_dir = created(tmp_path)
    (data_dir / "a" / "private_key").write_text(content)
    result = run_script("run", "a", pbft_file, data_dir)
    assert result.returncode != 0
    assert "Traceback" not in output_of(result)
    assert (data_dir / "a" / "private_key").read_text() == content


def test_every_replica_first_reports_view_zero_and_listens_on_both_of_its_ports(replicas):
    nodes = replicas.running()
    wait_for(lambda: all(views(node) for node in nodes), "every replica to report", nodes)
    assert len(nodes) == 4
    assert all(views(node)[0] == 0 for node in nodes)
    assert replicas.statuses("primary") == {"a": "a", "b": "a", "c": "a", "d": "a"}
    assert replicas.statuses("replica_id") == {"a": "a", "b": "b", "c": "c", "d": "d"}


def test_the_private_key_never_shows_in_the_output_of_a_running_replica(replicas):
    replicas.invoke(replicas.client(), SET_X)
    for node in replicas.running():
        private_key = (replicas.data_dir / node.node_id / "private_key").read_text()
        assert private_key not in "\n".join(node.lines)


@pytest.mark.parametrize("transport", [None, "http", "grpc"])
def test_four_processes_execute_the_request_of_a_client_and_two_of_them_vouch_for_the_result(started, transport):
    replicas = started(transport)
    client = replicas.client()
    assert replicas.invoke(client, SET_X) == {"ok": True, "value": [1, {"deep": None}]}
    assert replicas.invoke(client, {"op": "get", "key": "x"}) == {"ok": True, "value": [1, {"deep": None}]}
    nodes = replicas.running()
    wait_for(lambda: replicas.statuses("last_applied") == {"a": 2, "b": 2, "c": 2, "d": 2}, "every replica to execute both requests", nodes)
    assert replicas.statuses("view") == {"a": 0, "b": 0, "c": 0, "d": 0}


def test_every_replica_answers_with_a_reply_it_signed_itself(replicas):
    client = replicas.client()
    signed = client.request(SET_X)
    answers = replicas.deliver(client, signed)
    assert {replica_id: status for replica_id, (status, _) in answers.items()} == {"a": 200, "b": 200, "c": 200, "d": 200}
    for replica_id, (_, text) in answers.items():
        reply = deserialize(text)
        assert isinstance(reply, SignedMessage) and reply.message.sender == replica_id
        assert (reply.message.client, reply.message.timestamp, reply.message.view) == ("c1", 1, 0)
    assert client.results.keys() == {"a", "b", "c", "d"}


def test_a_request_sent_again_gets_the_same_reply_and_is_executed_once(replicas):
    client = replicas.client()
    signed = client.request(SET_X)
    first = replicas.deliver(client, signed)
    second = replicas.deliver(client, signed)
    assert {replica_id: status for replica_id, (status, _) in second.items()} == {"a": 200, "b": 200, "c": 200, "d": 200}
    assert second == first
    assert replicas.statuses("last_applied") == {"a": 1, "b": 1, "c": 1, "d": 1}


def test_two_clients_are_served_side_by_side(replicas):
    first, second = replicas.client("c1"), replicas.client("c2")
    assert replicas.invoke(first, {"op": "set", "key": "x", "value": 1}) == {"ok": True, "value": 1}
    assert replicas.invoke(second, {"op": "set", "key": "y", "value": 2}) == {"ok": True, "value": 2}
    assert replicas.invoke(first, {"op": "get", "key": "y"}) == {"ok": True, "value": 2}
    assert replicas.invoke(second, {"op": "get", "key": "x"}) == {"ok": True, "value": 1}


def test_a_request_of_a_client_the_cluster_file_does_not_name_is_refused_by_every_replica(replicas):
    stranger = Client("c1", generate_private_key(), replicas.public_keys)
    answers = replicas.deliver(stranger, stranger.request(SET_X))
    assert {replica_id: status for replica_id, (status, _) in answers.items()} == {"a": 403, "b": 403, "c": 403, "d": 403}
    assert replicas.statuses("last_applied") == {"a": 0, "b": 0, "c": 0, "d": 0}


def test_a_body_that_is_not_a_signed_request_is_refused(replicas):
    assert replicas.request("b", "POST", "/request", "set x")[0] == 400
    assert replicas.request("b", "PUT", "/kv/x", "1")[0] == 404


@pytest.mark.parametrize("transport", ["http", "grpc"])
def test_killing_the_primary_makes_the_others_change_the_view_and_go_on(started, transport):
    replicas = started(transport)
    client = replicas.client()
    assert replicas.invoke(client, SET_X) == {"ok": True, "value": [1, {"deep": None}]}
    replicas.nodes["a"].kill()
    survivors = replicas.running()
    assert [node.node_id for node in survivors] == ["b", "c", "d"]
    assert replicas.invoke(client, {"op": "set", "key": "y", "value": "after"}) == {"ok": True, "value": "after"}
    assert replicas.invoke(client, {"op": "get", "key": "x"}) == {"ok": True, "value": [1, {"deep": None}]}
    wait_for(lambda: replicas.statuses("last_applied") == {"b": 3, "c": 3, "d": 3}, "the three that are left to execute everything", survivors)
    view = replicas.status("b")["view"]
    assert view >= 1 and REPLICA_IDS[view % 4] != "a"
    assert replicas.statuses("view") == {"b": view, "c": view, "d": view}
    assert replicas.statuses("primary") == {replica_id: REPLICA_IDS[view % 4] for replica_id in "bcd"}
    wait_for(lambda: all(views(node)[-1] == view for node in survivors), "the three that are left to report the new view", survivors)
    assert all(views(node)[0] == 0 and views(node) == sorted(set(views(node))) for node in survivors)


def test_killing_a_backup_does_not_stop_the_others(replicas):
    client = replicas.client()
    replicas.nodes["c"].kill()
    assert replicas.invoke(client, SET_X) == {"ok": True, "value": [1, {"deep": None}]}
    assert replicas.statuses("view") == {"a": 0, "b": 0, "d": 0}


def test_a_pbft_cluster_does_not_touch_the_default_data_directory(replicas):
    default = Path(__file__).parent.parent / "data"
    before = sorted(str(path) for path in default.rglob("*")) if default.exists() else None
    replicas.invoke(replicas.client(), SET_X)
    after = sorted(str(path) for path in default.rglob("*")) if default.exists() else None
    assert after == before
    assert sorted(path.name for path in replicas.data_dir.iterdir()) == ["a", "b", "c", "d"]


def test_run_refuses_a_replica_that_lost_its_saved_state_and_makes_no_new_one(tmp_path):
    pbft_file, data_dir = created(tmp_path)
    (data_dir / "a" / "pbft.db").unlink()
    result = run_script("run", "a", pbft_file, data_dir)
    assert result.returncode != 0
    assert "saved state" in output_of(result) and "Traceback" not in output_of(result)
    assert files_under(data_dir / "a") == ["private_key"]


def test_run_refuses_a_replica_whose_saved_state_is_damaged(tmp_path):
    pbft_file, data_dir = created(tmp_path)
    (data_dir / "a" / "pbft.db").write_bytes(b"not a database" * 100)
    result = run_script("run", "a", pbft_file, data_dir)
    assert result.returncode != 0
    assert "damaged" in output_of(result) and "Traceback" not in output_of(result)


def restart(replicas, replica_id, transport=None):
    replicas.nodes[replica_id] = NodeProcess(replica_id, replicas.cluster_file, replicas.data_dir, transport)


@pytest.mark.parametrize("transport", ["http", "grpc"])
def test_a_cluster_whose_processes_are_all_killed_comes_back_with_its_data(started, transport):
    replicas = started(transport)
    client = replicas.client()
    replicas.invoke(client, SET_X)
    replicas.kill_all()
    for replica_id in REPLICA_IDS:
        restart(replicas, replica_id, transport)
    replicas.wait_until_serving()
    assert replicas.invoke(client, {"op": "get", "key": "x"}) == {"ok": True, "value": SET_X["value"]}


def test_a_killed_backup_comes_back_and_is_needed_when_another_one_dies(replicas):
    client = replicas.client()
    replicas.invoke(client, SET_X)
    wait_for(lambda: replicas.statuses("last_applied") == dict.fromkeys(REPLICA_IDS, 1), "every replica to execute", replicas.running())
    replicas.nodes["c"].kill()
    restart(replicas, "c")
    replicas.wait_until_serving()
    wait_for(lambda: replicas.status("c")["last_applied"] == 1, "c to execute again what it had saved", replicas.running())
    replicas.nodes["d"].kill()
    assert replicas.invoke(client, {"op": "get", "key": "x"}) == {"ok": True, "value": SET_X["value"]}


def test_a_busy_cluster_keeps_its_pace(started):
    replicas = started()
    finished = []
    stop = time.monotonic() + BUSY_SECONDS

    def keep_asking(client_id):
        client = HttpClient(replicas.client(client_id), replicas.client_addresses(), TimestampFile(replicas.data_dir / f"{client_id}.timestamp"))
        number = 0
        while time.monotonic() < stop:
            number += 1
            client.invoke({"op": "set", "key": client_id, "value": number})
            finished.append(time.monotonic())

    threads = [threading.Thread(target=keep_asking, args=(client_id,), daemon=True) for client_id in CLIENT_KEYS]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(BUSY_SECONDS + 40)
    late = [moment for moment in finished if stop - BUSY_SECONDS / 3 <= moment <= stop]
    assert len(finished) >= 60, f"only {len(finished)} requests finished"
    assert len(late) >= 15, f"only {len(late)} requests finished in the last {BUSY_SECONDS / 3:.0f} seconds"
    assert set(replicas.statuses("view").values()) == {0}
