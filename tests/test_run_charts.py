"""The chart program draws every graph from saved results alone."""

import json

import pytest

pytest.importorskip("matplotlib")

import run_charts


def results(protocol):
    return {
        "protocol": protocol,
        "load": [{"operation": name, "clients": count, "per_second": 5.0 * count} for name in ("write", "read") for count in (1, 8)],
        "steady": [30, 0, 31, 29],
        "failover": {"seconds": [1.0, 3.0, 2.0], "killed_after": 2, "answers_in_each_second": [9, 9, 0, 1, 9]},
    }


@pytest.mark.filterwarnings("ignore:Unable to import Axes3D")
def test_every_graph_is_drawn_and_says_what_was_measured(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_charts, "RESULTS_DIR", tmp_path)
    slow = {"load": [{"operation": "write", "clients": count, "per_second": 2.0 * count} for count in (1, 8)]}
    race = {
        system: {"load": [{"operation": "read", "clients": 64, "per_second": 1.0}, {"operation": "write", "clients": 64, "per_second": speed}], "failover_seconds": [9.0, seconds, 0.1]}
        for system, speed, seconds in (("graft", 1234.0, 0.8), ("etcd", 5678.0, 1.2), ("zookeeper", 8765.0, 1.1))
    }
    lies = [
        {"protocol": protocol, "nodes": nodes, "lie": lie, "liars": liars, "answers": 200, "made_up": made_up}
        for protocol, nodes, lie, liars, made_up in (("raft", 3, "answers", 1, 146), ("pbft", 4, "answers", 1, 0), ("pbft", 4, "stories", 1, 99), ("pbft", 4, "answers", 2, 200))
    ]
    for name, saved in {"raft_http": results("raft"), "pbft_http": results("pbft"), "pbft_http_before_status_messages": {"steady": [7, 3, 0, 0]}, "raft_http_before_speedup": slow, "race": race, "byzantine": lies}.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(saved))
    words = {}
    save = run_charts.save

    def read_and_save(figure, name):
        texts = figure.texts + [text for axes in figure.axes for text in [*axes.texts, *axes.get_xticklabels()]]
        words[name] = {text.get_text() for text in texts}
        save(figure, name)

    monkeypatch.setattr(run_charts, "save", read_and_save)
    run_charts.main()
    assert all((tmp_path / f"{name}.png").read_bytes().startswith(b"\x89PNG") for name in ("steady", "failover", "speed", "speedup", "race", "byzantine"))
    assert {"22 writes/s on average", "nothing after 2 seconds"} <= words["steady"]
    assert "writes again after 2.0 s" in words["failover"]
    assert {"5", "40", "Raft", "PBFT"} <= words["speed"]
    assert {"2.5 times more writes, same laptop", "Before", "After", "2", "16", "5", "40"} <= words["speedup"]
    assert {"GRaft", "etcd", "ZooKeeper", "1,234", "5,678", "8,765", "0.8 s", "1.2 s", "1.1 s"} <= words["race"]
    assert {"73%", "0%", "100%", "Raft\n1 of 3 nodes lying", "PBFT\n1 of 4 nodes lying", "PBFT\n2 of 4 nodes lying"} <= words["byzantine"]
