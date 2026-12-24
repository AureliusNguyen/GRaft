"""A timestamp file gives a client timestamps that always grow, also after the client restarts or its clock goes back."""

import subprocess
import sys
import threading
from pathlib import Path

import pytest

from graft.pbft.client.timestamp_file import TimestampFile

REPO = Path(__file__).parent.parent


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


def test_the_first_timestamp_is_the_time_of_the_clock(tmp_path):
    assert TimestampFile(tmp_path / "timestamp", Clock(1_000)).next_timestamp() == 1_000


def test_a_later_time_of_the_clock_is_the_next_timestamp(tmp_path):
    clock = Clock(1_000)
    timestamps = TimestampFile(tmp_path / "timestamp", clock)
    timestamps.next_timestamp()
    clock.now = 1_500
    assert timestamps.next_timestamp() == 1_500
    clock.now = 1_501
    assert timestamps.next_timestamp() == 1_501


def test_a_clock_that_stands_still_gives_timestamps_that_grow_by_one(tmp_path):
    timestamps = TimestampFile(tmp_path / "timestamp", Clock(1_000))
    assert [timestamps.next_timestamp() for _ in range(4)] == [1_000, 1_001, 1_002, 1_003]


def test_a_clock_that_goes_back_does_not_take_the_timestamps_back(tmp_path):
    clock = Clock(1_000)
    timestamps = TimestampFile(tmp_path / "timestamp", clock)
    timestamps.next_timestamp()
    clock.now = 10
    assert timestamps.next_timestamp() == 1_001
    assert timestamps.next_timestamp() == 1_002
    clock.now = 1_002
    assert timestamps.next_timestamp() == 1_003
    clock.now = 1_004
    assert timestamps.next_timestamp() == 1_004


def test_the_last_timestamp_is_in_the_file_as_plain_digits_before_it_is_handed_out(tmp_path):
    path = tmp_path / "timestamp"
    clock = Clock(1_000)
    timestamps = TimestampFile(path, clock)
    assert not path.exists()
    assert timestamps.next_timestamp() == 1_000
    assert path.read_text() == "1000"
    timestamps.next_timestamp()
    assert path.read_text() == "1001"


def test_a_client_that_restarts_goes_on_after_its_last_timestamp(tmp_path):
    path = tmp_path / "timestamp"
    assert TimestampFile(path, Clock(1_000)).next_timestamp() == 1_000
    assert TimestampFile(path, Clock(1_000)).next_timestamp() == 1_001
    assert TimestampFile(path, Clock(3)).next_timestamp() == 1_002
    assert TimestampFile(str(path), Clock(2_000)).next_timestamp() == 2_000
    assert TimestampFile(path, Clock(0)).next_timestamp() == 2_001


def test_two_objects_on_one_file_never_give_the_same_timestamp_in_turn(tmp_path):
    path = tmp_path / "timestamp"
    first, second = TimestampFile(path, Clock(50)), TimestampFile(path, Clock(50))
    assert [first.next_timestamp(), second.next_timestamp(), first.next_timestamp(), second.next_timestamp()] == [50, 51, 52, 53]


def test_the_file_is_read_again_for_every_timestamp(tmp_path):
    path = tmp_path / "timestamp"
    timestamps = TimestampFile(path, Clock(5))
    timestamps.next_timestamp()
    path.write_text("700")
    assert timestamps.next_timestamp() == 701


def test_timestamps_are_whole_numbers_and_may_be_as_large_as_a_clock_in_nanoseconds(tmp_path):
    path = tmp_path / "timestamp"
    timestamp = TimestampFile(path, Clock(1_800_000_000_000_000_000)).next_timestamp()
    assert type(timestamp) is int and timestamp == 1_800_000_000_000_000_000
    assert TimestampFile(path, Clock(7)).next_timestamp() == 1_800_000_000_000_000_001


def test_the_real_clock_is_used_when_none_is_given(tmp_path):
    import time

    before = time.time_ns()
    timestamp = TimestampFile(tmp_path / "timestamp").next_timestamp()
    assert before <= timestamp <= time.time_ns()
    assert timestamp < 2**63


def test_nothing_but_the_timestamp_file_is_left_in_its_folder(tmp_path):
    timestamps = TimestampFile(tmp_path / "timestamp", Clock(1))
    for _ in range(3):
        timestamps.next_timestamp()
    assert [path.name for path in tmp_path.iterdir()] == ["timestamp"]


@pytest.mark.parametrize("content", ["", "soon", "12.5", "-3", "1e3", "12 13", " 12", "12\n", "0x10"])
def test_a_file_that_does_not_hold_a_timestamp_is_refused_and_left_alone(tmp_path, content):
    path = tmp_path / "timestamp"
    path.write_text(content)
    with pytest.raises(ValueError):
        TimestampFile(path, Clock(1_000)).next_timestamp()
    assert path.read_text() == content
    assert [each.name for each in tmp_path.iterdir()] == ["timestamp"]


def test_a_folder_that_is_missing_is_an_error_and_not_a_fresh_start(tmp_path):
    with pytest.raises(OSError):
        TimestampFile(tmp_path / "nowhere" / "timestamp", Clock(1)).next_timestamp()
    assert list(tmp_path.iterdir()) == []


def test_a_timestamp_that_cannot_be_saved_is_not_handed_out(tmp_path):
    folder = tmp_path / "client"
    folder.mkdir()
    timestamps = TimestampFile(folder / "timestamp", Clock(1_000))
    timestamps.next_timestamp()
    folder.chmod(0o500)
    try:
        with pytest.raises(OSError):
            timestamps.next_timestamp()
    finally:
        folder.chmod(0o700)
    assert (folder / "timestamp").read_text() == "1000"


HOLD_THE_LOCK = """
import sys
import time
from graft.pbft.client.timestamp_file import TimestampFile

with TimestampFile(sys.argv[1]).locked():
    print("locked", flush=True)
    time.sleep(60)
"""


def test_only_one_at_a_time_holds_the_lock(tmp_path):
    order = []

    def second():
        with TimestampFile(tmp_path / "timestamp").locked():
            order.append("second")

    with TimestampFile(tmp_path / "timestamp").locked():
        thread = threading.Thread(target=second)
        thread.start()
        thread.join(timeout=0.3)
        order.append("first")
    thread.join(timeout=5)
    assert order == ["first", "second"]


def test_the_lock_is_given_back_after_an_error(tmp_path):
    with pytest.raises(RuntimeError):
        with TimestampFile(tmp_path / "timestamp").locked():
            raise RuntimeError
    with TimestampFile(tmp_path / "timestamp").locked():
        pass


def test_two_clients_do_not_wait_for_each_other(tmp_path):
    with TimestampFile(tmp_path / "one").locked(), TimestampFile(tmp_path / "two").locked():
        pass


def test_timestamps_can_be_taken_while_the_lock_is_held(tmp_path):
    timestamps = TimestampFile(tmp_path / "timestamp", clock=lambda: 5)
    with timestamps.locked():
        assert [timestamps.next_timestamp(), timestamps.next_timestamp()] == [5, 6]


def test_a_program_that_is_killed_loses_the_lock(tmp_path):
    path = tmp_path / "timestamp"
    holder = subprocess.Popen([sys.executable, "-c", HOLD_THE_LOCK, str(path)], cwd=REPO, stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline() == "locked\n"
    taken = threading.Event()

    def wait_for_it():
        with TimestampFile(path).locked():
            taken.set()

    threading.Thread(target=wait_for_it, daemon=True).start()
    assert not taken.wait(timeout=0.3)
    holder.kill()
    holder.wait()
    assert taken.wait(timeout=5)
