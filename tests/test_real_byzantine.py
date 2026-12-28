"""A real node that lies fools the clients of Raft but not those of PBFT, until there are more liars than PBFT allows."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import run_byzantine
from graft.fault_injection.traitor import LIE
from graft.linearizability.history import History

REPO = Path(__file__).parent.parent


def run_program(program, *arguments):
    return subprocess.run([sys.executable, program, *arguments], cwd=REPO, capture_output=True, text=True, timeout=90)


def outcome_of(*arguments):
    result = run_program("run_byzantine.py", *arguments)
    assert result.returncode == 0, result.stdout + result.stderr
    [found] = re.findall(r"^(\w+) with (\d) of (\d) nodes lying \((\w+)\): (\d+) of (\d+) answers made up, (\d) of 6 clients served, (.+)$", result.stdout, re.M)
    return found


def test_one_liar_fools_the_clients_of_raft():
    protocol, liars, nodes, lie, made_up, answers, served, verdict = outcome_of("raft", "answers")
    assert (protocol, liars, nodes, lie, served, verdict) == ("raft", "1", "3", "answers", "6", "not linearizable")
    assert int(made_up) > 20


@pytest.mark.parametrize("lie", ["answers", "stories", "ignores"])
def test_no_lie_of_one_replica_fools_a_client_of_pbft(lie):
    protocol, liars, nodes, told, made_up, answers, served, verdict = outcome_of("pbft", lie)
    assert (protocol, liars, nodes, told) == ("pbft", "1", "4", lie)
    assert (made_up, served, verdict) == ("0", "6", "linearizable")
    assert int(answers) > 20


def test_two_liars_are_more_than_four_replicas_survive():
    protocol, liars, nodes, lie, made_up, answers, served, verdict = outcome_of("pbft", "answers", "2")
    assert (liars, nodes, verdict) == ("2", "4", "not linearizable")
    assert int(made_up) > 0


@pytest.mark.parametrize("arguments", [("paxos", "answers"), ("raft", "stories"), ("pbft",), ("pbft", "answers", "0"), ("pbft", "answers", "5"), ("pbft", "answers", "many")])
def test_a_bad_command_is_refused_with_one_line(arguments):
    result = run_program("run_byzantine.py", *arguments)
    assert result.returncode == 1
    assert result.stderr.startswith("use: run_byzantine.py") and result.stderr.count("\n") == 1


@pytest.mark.parametrize("arguments", [(), ("tells jokes", "a", "cluster.json", "data", "http")])
def test_a_traitor_without_a_known_lie_is_refused_with_one_line(arguments):
    result = run_program("run_traitor.py", *arguments)
    assert result.returncode == 1
    assert result.stderr.startswith("use: run_traitor.py") and result.stderr.count("\n") == 1


def recorded(*results):
    history = History()
    for command, result in results:
        operation_id = history.invoke("c1", command)
        if result is not None:
            history.complete(operation_id, result)
    return history.operations()


def test_only_values_nobody_wrote_to_that_key_count_as_made_up():
    write, read, elsewhere = {"op": "set", "key": "x", "value": 1}, {"op": "get", "key": "x"}, {"op": "get", "key": "y"}
    one, nothing = {"ok": True, "value": 1}, {"ok": True, "value": None}
    operations = recorded((write, one), (read, one), (read, nothing), (read, None), (read, LIE), (elsewhere, one), ({**write, "key": "y", "value": 2}, {"ok": True, "value": 2}))
    assert run_byzantine.count_made_up(operations) == 2


def test_without_arguments_every_case_is_run_and_saved(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_byzantine, "RESULTS_FILE", tmp_path / "results" / "byzantine.json")
    monkeypatch.setattr(run_byzantine, "run", lambda protocol, lie, liars: {"protocol": protocol, "lie": lie, "liars": liars})
    run_byzantine.main()
    saved = json.loads((tmp_path / "results" / "byzantine.json").read_text())
    assert [(case["protocol"], case["lie"], case["liars"]) for case in saved] == [
        ("raft", "answers", 1), ("pbft", "answers", 1), ("pbft", "stories", 1), ("pbft", "ignores", 1), ("pbft", "answers", 2)
    ]
