"""The race puts the same load on GRaft, etcd and ZooKeeper, kills their leaders and saves what it measured."""

import hashlib
import io
import json
import shutil
import tarfile

import pytest

import run_race


@pytest.fixture(scope="module")
def loader():
    if shutil.which("go") is None:
        pytest.skip("Go is not installed")
    return run_race.build_loader()


def needs(system):
    if system in run_race.DOWNLOADS and not (run_race.TOOLS_DIR / run_race.DOWNLOADS[system].program).exists():
        pytest.skip(f"{system} was not downloaded, run_race.py does that")


@pytest.mark.parametrize("system", ["graft", "etcd", "zookeeper"])
def test_a_system_is_measured_under_load_and_after_its_leader_was_killed(monkeypatch, capsys, loader, system):
    needs(system)
    for name, value in {"CLIENT_COUNTS": (1, 4), "SECONDS": 1, "WARM_UP_SECONDS": 1, "FAILOVERS": 2}.items():
        monkeypatch.setattr(run_race, name, value)
    clusters = []
    make = run_race.CLUSTERS[system]
    monkeypatch.setitem(run_race.CLUSTERS, system, lambda folder: clusters.append(make(folder)) or clusters[-1])
    result = run_race.race(loader, system)
    assert [(row["operation"], row["clients"]) for row in result["load"]] == [("write", 1), ("write", 4), ("read", 1), ("read", 4)]
    for row in result["load"]:
        assert row["per_second"] > 0 and row["failed"] == 0 and 0 < row["median_ms"] <= row["p99_ms"]
    assert len(result["failover_seconds"]) == 2 and all(0 < seconds < 10 for seconds in result["failover_seconds"])
    assert capsys.readouterr().out.count(system) == 5
    [cluster] = clusters
    assert len(cluster.node_ids) == 3 and all(process.poll() is not None for process in cluster.processes.values())


@pytest.mark.parametrize("system", ["graft", "etcd", "zookeeper"])
def test_a_killed_leader_is_replaced_by_another_node(system):
    needs(system)
    with run_race.running_cluster(system) as cluster:
        leader = cluster.wait_until_in_sync()
        assert [cluster.status(node_id)["role"] for node_id in cluster.node_ids].count("leader") == 1
        cluster.kill(leader)
        assert cluster.status(leader) is None
        assert cluster.wait_for_leader() != leader
        cluster.restart(leader)
        assert cluster.wait_until_in_sync() in cluster.node_ids


def test_the_loader_writes_to_the_cluster_and_reports_every_request(loader):
    with run_race.running_cluster("graft") as cluster:
        leader = cluster.leader()
        before = cluster.status(leader)["last_applied"]
        samples = run_race.run_loader(loader, "graft", "write", 3, 1, [cluster.client_addresses[leader]])
        assert cluster.status(leader)["last_applied"] - before == len(samples) + 3
    assert all(sample.answered and 0 <= sample.started_at < 1 and sample.started_at < sample.ended_at for sample in samples)


@pytest.mark.parametrize("arguments", [[], ["paxos", "write", "1", "1", "9", "x:1"], ["graft", "eat", "1", "1", "9", "x:1"], ["graft", "write", "0", "1", "9", "x:1"], ["graft", "write", "1", "1", "soon", "x:1"], ["graft", "write", "1", "1", "9"]])
def test_the_loader_refuses_wrong_words(loader, arguments):
    result = run_race.subprocess.run([loader, *arguments], capture_output=True, text=True, timeout=10)
    assert result.returncode == 1 and result.stdout == "" and result.stderr.count("\n") == 1


def archive_with(name, content):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        info = tarfile.TarInfo(name)
        info.size = len(content)
        archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def test_a_download_is_unpacked_once_and_only_if_it_is_the_right_file(monkeypatch, tmp_path):
    monkeypatch.setattr(run_race, "TOOLS_DIR", tmp_path / "tools")
    data = archive_with("thing/run", b"hello")
    asked = []
    monkeypatch.setattr(run_race.urllib.request, "urlopen", lambda url: asked.append(url) or io.BytesIO(data))
    with pytest.raises(ValueError, match="is not the file it should be"):
        run_race.install(run_race.Download("somewhere", "0" * 64, "thing/run"))
    assert not (tmp_path / "tools" / "thing").exists()
    right = run_race.Download("somewhere", hashlib.sha256(data).hexdigest(), "thing/run")
    assert run_race.install(right).read_bytes() == b"hello"
    assert run_race.install(right).read_bytes() == b"hello"
    assert asked == ["somewhere"] * 2


def test_the_results_of_all_three_are_saved(monkeypatch, tmp_path):
    monkeypatch.setattr(run_race, "RESULTS_FILE", tmp_path / "results" / "race.json")
    monkeypatch.setattr(run_race, "build_loader", lambda: "loader")
    monkeypatch.setattr(run_race, "race", lambda loader, system: {"load": [], "failover_seconds": [len(system)]})
    run_race.main()
    saved = json.loads((tmp_path / "results" / "race.json").read_text())
    assert {system: result["failover_seconds"] for system, result in saved.items()} == {"graft": [5], "etcd": [4], "zookeeper": [9]}
