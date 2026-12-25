"""The fault program breaks a real cluster under load and judges what the clients saw."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

import run_faults
from graft.linearizability.checker import Verdict
from graft.fault_injection.workload import Workload

REPO = Path(__file__).parent.parent


def run_program(*arguments):
    return subprocess.run(
        [sys.executable, "run_faults.py", *arguments], cwd=REPO, capture_output=True, text=True, timeout=90
    )


@pytest.mark.parametrize("fault", ["none", "kill", "pause", "cut"])
def test_a_real_cluster_stays_linearizable(fault):
    result = run_program(fault, "1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert re.search(rf"^round 1: {fault}, leader [abc]$", result.stdout, re.M)
    assert "round 2" not in result.stdout
    assert int(re.search(r"^operations: (\d+), without an answer: \d+$", result.stdout, re.M)[1]) > 50
    assert len(re.findall(r"^key \w+: linearizable$", result.stdout, re.M)) == 3
    silence = float(re.search(r"^longest time without any answer: ([\d.]+) s$", result.stdout, re.M)[1])
    assert silence < 8


@pytest.mark.parametrize("arguments", [(), ("explode",), ("kill", "0"), ("kill", "many")])
def test_a_bad_command_is_refused_with_one_line(arguments):
    result = run_program(*arguments)
    assert result.returncode == 1
    assert result.stderr.startswith("use: run_faults.py") and result.stderr.count("\n") == 1


def recorded(*results):
    workload = Workload([("127.0.0.1", 1)])
    workload.answered_at = [0.0, 1.5, 2.0]
    for command, result in results:
        operation_id = workload.history.invoke("c1", command)
        if result is not None:
            workload.history.complete(operation_id, {"ok": True, "value": result})
    return workload


def test_the_report_accepts_a_correct_record(capsys):
    write = {"op": "set", "key": "x", "value": 1}
    assert run_faults.report(recorded((write, 1), (write, None))) is True
    assert capsys.readouterr().out.splitlines() == [
        "operations: 2, without an answer: 1",
        "longest time without any answer: 1.50 s",
        "key x: linearizable",
    ]


def test_the_report_names_the_key_with_a_wrong_answer(capsys):
    read, other = {"op": "get", "key": "x"}, {"op": "set", "key": "y", "value": 1}
    assert run_faults.report(recorded((read, "never written"), (other, 1))) is False
    assert capsys.readouterr().out.splitlines()[2:] == ["key x: not linearizable", "key y: linearizable"]


def test_an_undecided_key_is_not_a_pass(monkeypatch):
    monkeypatch.setattr(run_faults, "check", lambda operations: {"x": Verdict.INCONCLUSIVE})
    assert run_faults.report(recorded()) is False


def test_a_wrong_answer_ends_the_program_with_a_failure(monkeypatch):
    broken = recorded(({"op": "get", "key": "x"}, "never written"))
    monkeypatch.setattr(run_faults, "run", lambda fault, rounds: broken)
    with pytest.raises(SystemExit) as ended:
        run_faults.main("cut", "1")
    assert ended.value.code not in (None, 0)
