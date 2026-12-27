"""The benchmark program runs a real cluster under load and prints one table with its speed, its waits and its failovers."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import run_benchmark

REPO = Path(__file__).parent.parent
ROW = re.compile(r"^(write|read) +(\d+) +(\d+\.\d) +(\d+) +(\d+) +(\d+)$", re.M)


@pytest.mark.parametrize(("protocol", "nodes", "transport"), [("raft", 3, "http"), ("raft", 3, "grpc"), ("pbft", 4, "http")])
def test_the_program_prints_a_row_for_every_load_and_saves_what_it_measured(monkeypatch, capsys, tmp_path, protocol, nodes, transport):
    monkeypatch.setattr(run_benchmark, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(run_benchmark, "CLIENT_COUNTS", (1, 4))
    for name, value in {"SECONDS": 1, "STEADY_CLIENTS": 4, "STEADY_SECONDS": 2, "KILL_AFTER": 2, "FAILOVER_SECONDS": 7}.items():
        monkeypatch.setattr(run_benchmark, name, value)
    monkeypatch.setattr(run_benchmark, "FAILOVERS", 2)
    clusters = []
    make = run_benchmark.CLUSTERS[protocol]
    monkeypatch.setitem(run_benchmark.CLUSTERS, protocol, lambda *args, **settings: clusters.append(make(*args, **settings)) or clusters[-1])
    run_benchmark.main(protocol, transport)
    output = capsys.readouterr().out
    assert output.startswith(f"{protocol}, {nodes} nodes, {transport}\n")
    rows = ROW.findall(output)
    assert [(name, count) for name, count, *_ in rows] == [("write", "1"), ("write", "4"), ("read", "1"), ("read", "4")]
    assert all(float(speed) > 0 and int(median) <= int(p99) and failed == "0" for _, _, speed, median, p99, failed in rows)
    [(median, slowest, times)] = re.findall(r"^failover: median (\d+\.\d\d) s, slowest (\d+\.\d\d) s, (\d+) times$", output, re.M)
    assert 0.1 < float(median) <= float(slowest) and times == "2"
    saved = json.loads((tmp_path / "results" / f"{protocol}_{transport}.json").read_text())
    assert (saved["protocol"], saved["nodes"], saved["transport"]) == (protocol, nodes, transport)
    assert [(row["operation"], str(row["clients"]), f"{row['per_second']:.1f}") for row in saved["load"]] == [row[:3] for row in rows]
    assert len(saved["steady"]) == 2 and sum(saved["steady"]) > 0
    failover = saved["failover"]
    assert len(failover["seconds"]) == 2 and failover["killed_after"] == 2
    answers = failover["answers_in_each_second"]
    assert len(answers) == 7 and sum(answers[:2]) > 0 and sum(answers[3:]) > 0
    assert len(clusters) == len(rows) + 3
    for cluster in clusters:
        assert (len(cluster.node_ids), cluster.transport, cluster.links) == (nodes, transport, {})
        assert all(process.poll() is not None for process in cluster.processes.values())


@pytest.mark.parametrize("arguments", [(), ("paxos",), ("raft", "pigeon")])
def test_wrong_words_are_refused_with_one_line(arguments):
    result = subprocess.run([sys.executable, "run_benchmark.py", *arguments], cwd=REPO, capture_output=True, text=True, timeout=30)
    assert result.returncode == 1
    assert result.stderr == "use: run_benchmark.py raft|pbft [http|grpc]\n"


def test_a_load_nobody_answered_is_printed_without_waits():
    assert run_benchmark.milliseconds(None) == "-"
    assert run_benchmark.milliseconds(12.6) == "13"
