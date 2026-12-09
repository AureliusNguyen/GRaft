"""Three separate processes are created once, elect a leader, replace it when it is killed, and take it back as a follower."""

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
API_PORT_OFFSET = 100


def free_base_port():
    offsets = [index + shift for shift in (0, API_PORT_OFFSET) for index in range(len(NODE_IDS))]
    for base in range(20000, 60000, 211):
        try:
            for offset in offsets:
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", base + offset))
        except OSError:
            continue
        return base
    pytest.fail("no free block of ports")


class NodeProcess:
    def __init__(self, node_id, base_port, data_dir):
        self.node_id = node_id
        self.lines = []
        self.process = subprocess.Popen(
            [sys.executable, str(SCRIPT), "run", node_id, str(base_port), str(data_dir)],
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


def create_node(node_id, data_dir):
    result = run_script("create", node_id, data_dir)
    assert result.returncode == 0, f"create {node_id} failed: {result.stdout}{result.stderr}"


def create_all(data_dir):
    for node_id in NODE_IDS:
        create_node(node_id, data_dir)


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
def cluster(tmp_path):
    base_port = free_base_port()
    create_all(tmp_path)
    nodes = {node_id: NodeProcess(node_id, base_port, tmp_path) for node_id in NODE_IDS}
    nodes["base_port"] = base_port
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


def test_nodes_listen_on_the_three_ports_starting_at_the_base_port(cluster):
    nodes = running(cluster)
    ports = [cluster["base_port"] + offset for offset in range(len(NODE_IDS))]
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

    restarted = NodeProcess(old_leader.node_id, cluster["base_port"], cluster["data_dir"])
    cluster[old_leader.node_id] = restarted
    everyone = survivors + [restarted]
    wait_for(lambda: is_stable(everyone), "the restarted node to rejoin", everyone)
    assert restarted.states()[0] == ("follower", old_term)
    assert restarted.state() == ("follower", new_term)
    assert leaders(everyone) == [new_leader]


def test_an_unknown_node_id_exits_with_an_error(tmp_path):
    assert run_script("run", "zzz", free_base_port(), tmp_path).returncode != 0
    assert run_script("create", "zzz", tmp_path).returncode != 0
    assert files_under(tmp_path) == []


def test_an_unknown_command_exits_with_an_error(tmp_path):
    assert run_script("destroy", "a", tmp_path).returncode != 0
    assert run_script("a", free_base_port(), tmp_path).returncode != 0
    assert files_under(tmp_path) == []


def test_create_makes_the_state_of_one_node_and_then_exits(tmp_path):
    result = run_script("create", "b", tmp_path)
    assert result.returncode == 0
    assert [path.name for path in tmp_path.iterdir()] == ["b"]
    assert (tmp_path / "b" / "raft.db").is_file()


def test_create_refuses_a_node_that_already_has_state(tmp_path):
    create_node("a", tmp_path)
    before = (tmp_path / "a" / "raft.db").read_bytes()
    result = run_script("create", "a", tmp_path)
    assert result.returncode != 0
    assert (tmp_path / "a" / "raft.db").read_bytes() == before


def test_create_refuses_a_folder_that_holds_leftovers(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "store.db").write_bytes(b"old data")
    result = run_script("create", "a", tmp_path)
    assert result.returncode != 0
    assert files_under(tmp_path) == ["a", "a/store.db"]
    assert (tmp_path / "a" / "store.db").read_bytes() == b"old data"


def test_create_accepts_a_folder_that_exists_but_is_empty(tmp_path):
    (tmp_path / "c").mkdir()
    create_node("c", tmp_path)
    assert (tmp_path / "c" / "raft.db").is_file()


def test_run_refuses_a_node_that_was_never_created_and_creates_nothing(tmp_path):
    result = run_script("run", "a", free_base_port(), tmp_path)
    assert result.returncode != 0
    assert "create" in (result.stdout + result.stderr)
    assert files_under(tmp_path) == []


def test_run_refuses_a_node_whose_folder_lost_its_state(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "store.db").write_bytes(b"old data")
    result = run_script("run", "a", free_base_port(), tmp_path)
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
