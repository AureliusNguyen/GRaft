"""The client command makes a key for a client, and then sets, gets and deletes values on four real PBFT replicas, one process per command."""

import json
import re
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from graft.signing import public_key_of
from tests.test_real_pbft import PUBLIC_KEY_LINE, PbftProcesses, output_of

REPO = Path(__file__).parent.parent
SCRIPT = REPO / "run_client.py"


def run_client(folder, *arguments):
    return subprocess.run([sys.executable, str(SCRIPT), *arguments], cwd=folder, capture_output=True, text=True, timeout=90)


def create_client(folder, client_id):
    result = run_client(folder, client_id, "create")
    assert result.returncode == 0, output_of(result)
    [public_key] = PUBLIC_KEY_LINE.findall(result.stdout)
    return public_key


def answer(folder, *arguments):
    result = run_client(folder, *arguments)
    assert result.returncode == 0, output_of(result)
    return json.loads(result.stdout)


def timestamp_of(folder, client_id="c1"):
    return int((folder / "data" / client_id / "timestamp").read_text())


def refused_cleanly(result):
    return result.returncode != 0 and "Traceback" not in output_of(result) and result.stdout == ""


@pytest.fixture
def served(tmp_path):
    client_public_keys = {client_id: create_client(tmp_path, client_id) for client_id in ("c1", "c2")}
    replicas = PbftProcesses(tmp_path, client_public_keys=client_public_keys)
    replicas.wait_until_serving()
    yield tmp_path, replicas
    replicas.kill_all()


def test_create_makes_a_private_key_for_the_client_and_prints_its_public_key(tmp_path):
    result = run_client(tmp_path, "c1", "create")
    assert result.returncode == 0
    assert sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*")) == ["data", "data/c1", "data/c1/private_key"]
    text = (tmp_path / "data" / "c1" / "private_key").read_text()
    assert re.fullmatch("[0-9a-f]{64}", text)
    assert PUBLIC_KEY_LINE.findall(result.stdout) == [public_key_of(bytes.fromhex(text)).hex()]
    assert text not in output_of(result)
    assert stat.S_IMODE((tmp_path / "data" / "c1" / "private_key").stat().st_mode) == 0o600


def test_create_needs_no_cluster_file_and_gives_every_client_its_own_key(tmp_path):
    assert not (tmp_path / "cluster.json").exists()
    assert create_client(tmp_path, "c1") != create_client(tmp_path, "c2")


def test_create_refuses_a_client_that_already_has_a_key_and_leaves_the_key_alone(tmp_path):
    create_client(tmp_path, "c1")
    before = (tmp_path / "data" / "c1" / "private_key").read_text()
    result = run_client(tmp_path, "c1", "create")
    assert refused_cleanly(result)
    assert (tmp_path / "data" / "c1" / "private_key").read_text() == before


@pytest.mark.parametrize(
    "arguments",
    [(), ("c1",), ("c1", "destroy", "x"), ("c1", "put", "x", "1"), ("set", "c1", "x", "1"), ("c1", "set"), ("c1", "set", "x"), ("c1", "set", "x", "1", "2"), ("c1", "get"), ("c1", "get", "x", "1"), ("c1", "delete"), ("c1", "delete", "x", "y")],
)
def test_a_command_that_makes_no_sense_is_refused_before_anything_is_sent(served, arguments):
    folder, replicas = served
    assert refused_cleanly(run_client(folder, *arguments))
    assert not (folder / "data" / "c1" / "timestamp").exists()
    assert replicas.statuses("last_applied") == {"a": 0, "b": 0, "c": 0, "d": 0}


@pytest.mark.parametrize("value", ["hello", "{", "[1,", "", "'x'"])
def test_a_value_that_is_not_json_is_refused_before_anything_is_sent(served, value):
    folder, replicas = served
    assert refused_cleanly(run_client(folder, "c1", "set", "x", value))
    assert not (folder / "data" / "c1" / "timestamp").exists()


def test_set_get_and_delete_each_print_the_result_the_replicas_vouch_for(served):
    folder, replicas = served
    assert answer(folder, "c1", "set", "x", '[1, {"deep": null}, "text", 2.5, true]') == {"ok": True, "value": [1, {"deep": None}, "text", 2.5, True]}
    assert answer(folder, "c1", "get", "x") == {"ok": True, "value": [1, {"deep": None}, "text", 2.5, True]}
    assert answer(folder, "c2", "get", "x") == {"ok": True, "value": [1, {"deep": None}, "text", 2.5, True]}
    assert answer(folder, "c1", "delete", "x")["ok"] is True
    assert answer(folder, "c2", "get", "x") == {"ok": True, "value": None}
    assert answer(folder, "c2", "get", "never set") == {"ok": True, "value": None}


def test_the_result_is_printed_as_one_line_of_json_and_nothing_else(served):
    folder, replicas = served
    result = run_client(folder, "c1", "set", "x", '"a b"')
    assert result.returncode == 0
    assert result.stdout == '{"ok": true, "value": "a b"}\n'


def test_every_command_is_a_new_process_and_still_gets_a_later_timestamp(served):
    folder, replicas = served
    before = time.time_ns()
    timestamps = []
    for number in range(4):
        assert answer(folder, "c1", "set", "x", str(number)) == {"ok": True, "value": number}
        timestamps.append(timestamp_of(folder))
    assert timestamps == sorted(set(timestamps))
    assert before <= timestamps[0] and timestamps[-1] <= time.time_ns()
    assert set(path.name for path in (folder / "data" / "c1").iterdir()) - {"timestamp.lock"} == {"private_key", "timestamp"}
    assert not (folder / "data" / "c2" / "timestamp").exists()


def test_a_client_whose_clock_went_back_is_still_answered(served):
    folder, replicas = served
    assert answer(folder, "c1", "set", "x", "1") == {"ok": True, "value": 1}
    ahead = time.time_ns() + 3600 * 10**9
    (folder / "data" / "c1" / "timestamp").write_text(str(ahead))
    assert answer(folder, "c1", "set", "x", "2") == {"ok": True, "value": 2}
    assert timestamp_of(folder) == ahead + 1
    assert answer(folder, "c1", "get", "x") == {"ok": True, "value": 2}
    assert timestamp_of(folder) == ahead + 2


def test_a_damaged_timestamp_file_is_an_error_and_nothing_is_sent(served):
    folder, replicas = served
    (folder / "data" / "c1" / "timestamp").write_text("soon")
    assert refused_cleanly(run_client(folder, "c1", "set", "x", "1"))
    assert (folder / "data" / "c1" / "timestamp").read_text() == "soon"
    assert replicas.statuses("last_applied") == {"a": 0, "b": 0, "c": 0, "d": 0}


def test_a_client_that_was_never_created_is_told_to_create_first(served):
    folder, replicas = served
    result = run_client(folder, "c3", "get", "x")
    assert refused_cleanly(result) and "create" in output_of(result)
    assert not (folder / "data" / "c3").exists()


def test_a_client_the_cluster_file_does_not_name_is_refused_before_anything_is_sent(served):
    folder, replicas = served
    create_client(folder, "c3")
    assert refused_cleanly(run_client(folder, "c3", "set", "x", "1"))
    assert not (folder / "data" / "c3" / "timestamp").exists()


def test_a_client_whose_private_key_is_not_the_one_in_the_cluster_file_is_refused(served):
    folder, replicas = served
    (folder / "data" / "c1" / "private_key").unlink()
    create_client(folder, "c1")
    assert refused_cleanly(run_client(folder, "c1", "set", "x", "1"))
    assert not (folder / "data" / "c1" / "timestamp").exists()


@pytest.mark.parametrize("content", ["", "not a key", "0a" * 31, "zz" * 32])
def test_a_damaged_private_key_of_a_client_is_an_error(served, content):
    folder, replicas = served
    (folder / "data" / "c1" / "private_key").write_text(content)
    assert refused_cleanly(run_client(folder, "c1", "get", "x"))


def test_a_missing_or_broken_cluster_file_is_an_error_that_names_the_file(tmp_path):
    create_client(tmp_path, "c1")
    result = run_client(tmp_path, "c1", "get", "x")
    assert refused_cleanly(result) and "cluster.json" in output_of(result)
    (tmp_path / "cluster.json").write_text("{")
    result = run_client(tmp_path, "c1", "get", "x")
    assert refused_cleanly(result) and "cluster.json" in output_of(result)


def test_a_cluster_file_that_is_not_a_full_pbft_cluster_is_refused(served):
    folder, replicas = served
    content = json.loads((folder / "cluster.json").read_text())
    as_raft = {**content, "protocol": "raft"}
    (folder / "cluster.json").write_text(json.dumps(as_raft))
    assert refused_cleanly(run_client(folder, "c1", "get", "x"))
    without_a_key = json.loads(json.dumps(content))
    del without_a_key["nodes"]["c"]["public_key"]
    (folder / "cluster.json").write_text(json.dumps(without_a_key))
    assert refused_cleanly(run_client(folder, "c1", "get", "x"))
    assert not (folder / "data" / "c1" / "timestamp").exists()
    (folder / "cluster.json").write_text(json.dumps(content))
    assert answer(folder, "c1", "get", "x") == {"ok": True, "value": None}


def test_the_private_key_of_a_client_never_shows_in_its_output(served):
    folder, replicas = served
    result = run_client(folder, "c1", "set", "x", "1")
    assert (folder / "data" / "c1" / "private_key").read_text() not in output_of(result)


def test_the_client_goes_on_when_the_primary_is_killed(served):
    folder, replicas = served
    assert answer(folder, "c1", "set", "x", '"before"') == {"ok": True, "value": "before"}
    replicas.nodes["a"].kill()
    assert answer(folder, "c1", "set", "y", '"after"') == {"ok": True, "value": "after"}
    assert answer(folder, "c2", "get", "x") == {"ok": True, "value": "before"}
    assert answer(folder, "c2", "get", "y") == {"ok": True, "value": "after"}
    assert replicas.status("b")["view"] >= 1


def test_the_client_goes_on_when_a_backup_is_killed(served):
    folder, replicas = served
    replicas.nodes["d"].kill()
    assert answer(folder, "c1", "set", "x", "1") == {"ok": True, "value": 1}
    assert answer(folder, "c1", "get", "x") == {"ok": True, "value": 1}
