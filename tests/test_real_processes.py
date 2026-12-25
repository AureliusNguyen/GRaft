"""Three separate processes are created once, elect a leader, replace it when it is killed, and take it back as a follower."""

import json
import random
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent
SCRIPT = REPO / "run_node.py"
NODE_IDS = ("a", "b", "c")
STATE_LINE = re.compile(r"^node_id: (\w+), role: (follower|candidate|leader), term: (\d+)$")
WAIT = 20.0
PORTS_NOT_GIVEN_TO_CONNECTIONS = range(20000, 32000)


def can_bind(port):
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


def free_ports(count):
    ports = []
    for port in random.sample(PORTS_NOT_GIVEN_TO_CONNECTIONS, len(PORTS_NOT_GIVEN_TO_CONNECTIONS)):
        if can_bind(port):
            ports.append(port)
        if len(ports) == count:
            return ports
    pytest.fail(f"fewer than {count} ports are free")


def write_cluster_file(folder, node_ids=NODE_IDS, listen=None):
    ports = free_ports(2 * len(node_ids))
    nodes = {}
    for position, node_id in enumerate(node_ids):
        nodes[node_id] = {
            "peer": f"127.0.0.1:{ports[2 * position]}",
            "client": f"127.0.0.1:{ports[2 * position + 1]}",
        }
        if listen is not None:
            nodes[node_id]["listen"] = listen
    path = Path(folder) / "cluster.json"
    path.write_text(json.dumps({"nodes": nodes}))
    return path


def ports_in(cluster_file):
    nodes = json.loads(Path(cluster_file).read_text())["nodes"]
    return {
        node_id: (int(node["peer"].rsplit(":", 1)[1]), int(node["client"].rsplit(":", 1)[1]))
        for node_id, node in nodes.items()
    }


class NodeProcess:
    def __init__(self, node_id, cluster_file, data_dir, transport=None):
        self.node_id = node_id
        self.lines = []
        self.process = subprocess.Popen(
            [sys.executable, str(SCRIPT), "run", node_id, str(cluster_file), str(data_dir)] + ([transport] if transport else []),
            cwd=REPO,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        threading.Thread(target=self.collect_output, daemon=True).start()

    def collect_output(self):
        for line in self.process.stdout:
            self.lines.append(line.rstrip("\n"))

    def states(self):
        matches = (STATE_LINE.match(line) for line in list(self.lines))
        return [(m.group(2), int(m.group(3))) for m in matches if m and m.group(1) == self.node_id]

    def state(self):
        reported = self.states()
        return reported[-1] if reported else None

    def kill(self):
        self.process.kill()
        self.process.wait()


def run_script(*arguments):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *[str(argument) for argument in arguments]],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=WAIT,
    )


def create_node(node_id, cluster_file, data_dir):
    result = run_script("create", node_id, cluster_file, data_dir)
    assert result.returncode == 0, f"create {node_id} failed: {result.stdout}{result.stderr}"


def create_all(cluster_file, data_dir, node_ids=NODE_IDS):
    for node_id in node_ids:
        create_node(node_id, cluster_file, data_dir)


def files_under(folder):
    return sorted(str(path.relative_to(folder)) for path in folder.rglob("*"))


def wait_for(condition, what, nodes):
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        if condition():
            return
        if any(node.process.poll() is not None for node in nodes):
            what = f"{what}, but a node process exited"
            time.sleep(0.2)
            break
        time.sleep(0.05)
    output = "\n".join(f"--- {node.node_id} ---\n" + "\n".join(node.lines[-15:]) for node in nodes)
    pytest.fail(f"timed out waiting for {what}\n{output}")


def leaders(nodes):
    return [node for node in nodes if node.state() and node.state()[0] == "leader"]


def is_stable(nodes):
    states = [node.state() for node in nodes]
    if None in states:
        return False
    roles = sorted(role for role, _ in states)
    terms = {term for _, term in states}
    return roles == ["follower"] * (len(nodes) - 1) + ["leader"] and len(terms) == 1


@pytest.fixture
def cluster_file(tmp_path_factory):
    return write_cluster_file(tmp_path_factory.mktemp("config"))


@pytest.fixture
def cluster(tmp_path, cluster_file):
    create_all(cluster_file, tmp_path)
    nodes = {node_id: NodeProcess(node_id, cluster_file, tmp_path) for node_id in NODE_IDS}
    nodes["cluster_file"] = cluster_file
    nodes["data_dir"] = tmp_path
    yield nodes
    for node in nodes.values():
        if isinstance(node, NodeProcess):
            node.kill()


def running(cluster):
    return [node for node in cluster.values() if isinstance(node, NodeProcess)]


def test_every_node_first_reports_itself_as_a_follower_in_term_zero(cluster):
    nodes = running(cluster)
    wait_for(lambda: all(node.states() for node in nodes), "every node to report", nodes)
    for node in nodes:
        assert node.states()[0] == ("follower", 0)


def is_listening(port):
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def test_every_node_listens_on_both_ports_the_cluster_file_gives_it(cluster):
    nodes = running(cluster)
    ports = [port for pair in ports_in(cluster["cluster_file"]).values() for port in pair]
    assert len(set(ports)) == 6
    wait_for(lambda: all(is_listening(port) for port in ports), f"ports {ports} to open", nodes)


def test_three_processes_elect_exactly_one_leader(cluster):
    nodes = running(cluster)
    wait_for(lambda: is_stable(nodes), "a stable leader", nodes)
    time.sleep(1.0)
    assert is_stable(nodes), "the cluster did not stay stable"


def test_a_node_reports_each_step_of_becoming_leader(cluster):
    nodes = running(cluster)
    wait_for(lambda: is_stable(nodes), "a stable leader", nodes)
    [leader] = leaders(nodes)
    roles = [role for role, _ in leader.states()]
    assert roles[0] == "follower"
    assert "candidate" in roles
    assert roles[-1] == "leader"
    assert roles.index("candidate") < len(roles) - 1 - roles[::-1].index("leader")
    terms = [term for _, term in leader.states()]
    assert terms == sorted(terms)


def test_killing_the_leader_makes_the_others_elect_a_new_one(cluster):
    nodes = running(cluster)
    wait_for(lambda: is_stable(nodes), "a stable leader", nodes)
    [old_leader] = leaders(nodes)
    old_term = old_leader.state()[1]

    old_leader.kill()
    survivors = [node for node in nodes if node is not old_leader]
    wait_for(lambda: is_stable(survivors), "a new leader after the kill", survivors)
    [new_leader] = leaders(survivors)
    assert new_leader.state()[1] > old_term


def test_a_restarted_node_rejoins_as_a_follower(cluster):
    nodes = running(cluster)
    wait_for(lambda: is_stable(nodes), "a stable leader", nodes)
    [old_leader] = leaders(nodes)
    old_term = old_leader.state()[1]
    old_leader.kill()
    survivors = [node for node in nodes if node is not old_leader]
    wait_for(lambda: is_stable(survivors), "a new leader after the kill", survivors)
    [new_leader] = leaders(survivors)
    new_term = new_leader.state()[1]

    restarted = NodeProcess(old_leader.node_id, cluster["cluster_file"], cluster["data_dir"])
    cluster[old_leader.node_id] = restarted
    everyone = survivors + [restarted]
    wait_for(lambda: is_stable(everyone), "the restarted node to rejoin", everyone)
    assert restarted.states()[0] == ("follower", old_term)
    assert restarted.state() == ("follower", new_term)
    assert leaders(everyone) == [new_leader]


def test_an_unknown_node_id_exits_with_an_error(tmp_path, cluster_file):
    assert run_script("run", "zzz", cluster_file, tmp_path).returncode != 0
    assert run_script("create", "zzz", cluster_file, tmp_path).returncode != 0
    assert files_under(tmp_path) == []


def test_an_unknown_command_exits_with_an_error(tmp_path, cluster_file):
    assert run_script("destroy", "a", cluster_file, tmp_path).returncode != 0
    assert run_script("a", cluster_file, tmp_path).returncode != 0
    assert files_under(tmp_path) == []


def test_create_makes_the_state_of_one_node_and_then_exits(tmp_path, cluster_file):
    result = run_script("create", "b", cluster_file, tmp_path)
    assert result.returncode == 0
    assert [path.name for path in tmp_path.iterdir()] == ["b"]
    assert (tmp_path / "b" / "raft.db").is_file()


def test_create_refuses_a_node_that_already_has_state(tmp_path, cluster_file):
    create_node("a", cluster_file, tmp_path)
    before = (tmp_path / "a" / "raft.db").read_bytes()
    result = run_script("create", "a", cluster_file, tmp_path)
    assert result.returncode != 0
    assert (tmp_path / "a" / "raft.db").read_bytes() == before


def test_create_refuses_a_folder_that_holds_leftovers(tmp_path, cluster_file):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "store.db").write_bytes(b"old data")
    result = run_script("create", "a", cluster_file, tmp_path)
    assert result.returncode != 0
    assert files_under(tmp_path) == ["a", "a/store.db"]
    assert (tmp_path / "a" / "store.db").read_bytes() == b"old data"


def test_create_accepts_a_folder_that_exists_but_is_empty(tmp_path, cluster_file):
    (tmp_path / "c").mkdir()
    create_node("c", cluster_file, tmp_path)
    assert (tmp_path / "c" / "raft.db").is_file()


def test_run_refuses_a_node_that_was_never_created_and_creates_nothing(tmp_path, cluster_file):
    result = run_script("run", "a", cluster_file, tmp_path)
    assert result.returncode != 0
    assert "create" in (result.stdout + result.stderr)
    assert files_under(tmp_path) == []


def test_run_refuses_a_node_whose_folder_lost_its_state(tmp_path, cluster_file):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "store.db").write_bytes(b"old data")
    result = run_script("run", "a", cluster_file, tmp_path)
    assert result.returncode != 0
    assert files_under(tmp_path) == ["a", "a/store.db"]


def test_each_node_keeps_its_files_in_its_own_folder_under_the_given_data_directory(cluster):
    nodes = running(cluster)
    wait_for(lambda: is_stable(nodes), "a stable leader", nodes)
    folders = sorted(path.name for path in cluster["data_dir"].iterdir())
    assert folders == sorted(NODE_IDS)


def test_a_cluster_does_not_touch_the_default_data_directory(cluster):
    nodes = running(cluster)
    default = REPO / "data"
    before = sorted(str(path) for path in default.rglob("*")) if default.exists() else None
    wait_for(lambda: is_stable(nodes), "a stable leader", nodes)
    after = sorted(str(path) for path in default.rglob("*")) if default.exists() else None
    assert after == before


def test_a_node_that_the_cluster_file_does_not_name_is_refused(tmp_path, cluster_file):
    for command in ("create", "run"):
        result = run_script(command, "d", cluster_file, tmp_path)
        assert result.returncode != 0
    assert files_under(tmp_path) == []


def test_a_missing_cluster_file_is_an_error_that_names_the_file(tmp_path):
    for command in ("create", "run"):
        result = run_script(command, "a", tmp_path / "nowhere.json", tmp_path / "data")
        assert result.returncode != 0
        assert "nowhere.json" in (result.stdout + result.stderr)
        assert "Traceback" not in (result.stdout + result.stderr)
    assert files_under(tmp_path) == []


def test_a_broken_cluster_file_is_an_error_without_a_traceback(tmp_path):
    broken = tmp_path / "cluster.json"
    broken.write_text('{"nodes": {"a": {"peer": "127.0.0.1:notaport", "client": "127.0.0.1:1"}}}')
    for command in ("create", "run"):
        result = run_script(command, "a", broken, tmp_path / "data")
        assert result.returncode != 0
        assert "Traceback" not in (result.stdout + result.stderr)
    assert not (tmp_path / "data").exists()


def test_the_default_cluster_file_describes_three_local_nodes():
    nodes = json.loads((REPO / "cluster.json").read_text())["nodes"]
    assert list(nodes) == ["a", "b", "c"]
    assert ports_in(REPO / "cluster.json") == {"a": (9000, 9100), "b": (9001, 9101), "c": (9002, 9102)}


def test_a_cluster_of_five_nodes_is_built_from_its_file_alone(tmp_path):
    five = ("n1", "n2", "n3", "n4", "n5")
    cluster_file = write_cluster_file(tmp_path, five)
    data_dir = tmp_path / "data"
    create_all(cluster_file, data_dir, five)
    nodes = [NodeProcess(node_id, cluster_file, data_dir) for node_id in five]
    try:
        wait_for(lambda: is_stable(nodes), "a stable leader among five nodes", nodes)
        [leader] = leaders(nodes)
        leader.kill()
        survivors = [node for node in nodes if node is not leader]
        wait_for(lambda: is_stable(survivors), "a new leader among the four that are left", survivors)
    finally:
        for node in nodes:
            node.kill()


def test_nodes_that_listen_on_every_interface_still_form_a_cluster(tmp_path):
    cluster_file = write_cluster_file(tmp_path, listen="0.0.0.0")
    data_dir = tmp_path / "data"
    create_all(cluster_file, data_dir)
    nodes = [NodeProcess(node_id, cluster_file, data_dir) for node_id in NODE_IDS]
    try:
        wait_for(lambda: is_stable(nodes), "a stable leader", nodes)
    finally:
        for node in nodes:
            node.kill()


def test_an_unknown_transport_is_an_error_that_names_the_known_ones(tmp_path, cluster_file):
    create_node("a", cluster_file, tmp_path)
    result = run_script("run", "a", cluster_file, tmp_path, "carrier-pigeon")
    assert result.returncode != 0
    output = result.stdout + result.stderr
    assert "http" in output and "grpc" in output
    assert "Traceback" not in output


def test_run_refuses_a_node_whose_saved_state_is_damaged_in_one_clear_sentence(tmp_path):
    cluster_file = write_cluster_file(tmp_path)
    data_dir = tmp_path / "data"
    create_node("a", cluster_file, data_dir)
    (data_dir / "a" / "raft.db").write_bytes(b"not a database" * 100)
    result = run_script("run", "a", cluster_file, data_dir)
    assert result.returncode != 0
    assert "damaged" in result.stderr and "Traceback" not in result.stderr
