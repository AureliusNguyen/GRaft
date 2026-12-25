"""The storm program slows a real cluster down while clients retry, and a retry costs no extra log entry."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent


def run_program(*arguments):
    return subprocess.run(
        [sys.executable, "run_storm.py", *arguments], cwd=REPO, capture_output=True, text=True, timeout=90
    )


def test_retries_in_a_slow_network_do_not_fill_the_log():
    result = run_program()
    assert result.returncode == 0, result.stdout + result.stderr
    lines = re.findall(r"^(.+): (\d+) answers/s, (\d+) writes finished, (\d+) log entries added$", result.stdout, re.M)
    assert [name for name, *_ in lines] == ["normal", "slow network", "normal again"]
    [before, slow, after] = [tuple(map(int, numbers)) for _, *numbers in lines]
    assert slow[0] < before[0] / 2
    assert after[0] > before[0] / 2
    assert slow[2] <= slow[1] + 40


@pytest.mark.parametrize("clients", ["0", "-1", "many"])
def test_a_bad_number_of_clients_is_refused_with_one_line(clients):
    result = run_program(clients)
    assert result.returncode == 1
    assert result.stderr == "use: run_storm.py [clients]\n"
