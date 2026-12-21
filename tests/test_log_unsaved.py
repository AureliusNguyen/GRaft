"""The log remembers the first entry that changed since it was last saved, so only the changed tail needs writing."""

import random

import pytest

from graft.raft.log import Log, LogEntry


def make_log(*terms):
    log = Log()
    for position, term in enumerate(terms, start=1):
        log.append(LogEntry(term, f"cmd{position}"))
    return log


def saved_log(*terms):
    log = make_log(*terms)
    log.mark_saved()
    return log


def test_a_new_log_has_nothing_to_save():
    assert Log().unsaved_from is None


def test_the_first_append_is_unsaved():
    log = Log()
    log.append(LogEntry(1, "a"))
    assert log.unsaved_from == 1


def test_several_appends_are_unsaved_from_the_first_of_them():
    log = make_log(1, 1, 2)
    assert log.unsaved_from == 1


def test_marking_saved_clears_it():
    log = make_log(1, 1, 2)
    assert log.mark_saved() is None
    assert log.unsaved_from is None


def test_marking_saved_changes_no_entries():
    log = make_log(1, 1, 2)
    before = log.entries_from(1)
    log.mark_saved()
    assert log.entries_from(1) == before
    assert log.last_index == 3


def test_an_append_after_saving_is_unsaved_from_its_own_index():
    log = saved_log(1, 1, 2)
    log.append(LogEntry(2, "new"))
    assert log.unsaved_from == 4


def test_more_appends_keep_the_earliest_unsaved_index():
    log = saved_log(1, 1, 2)
    for command in ("new4", "new5", "new6"):
        log.append(LogEntry(3, command))
    assert log.unsaved_from == 4


def test_cutting_saved_entries_makes_the_log_unsaved_from_the_cut():
    log = saved_log(1, 1, 2, 2)
    log.truncate_from(3)
    assert log.unsaved_from == 3


def test_cutting_everything_is_unsaved_from_one():
    log = saved_log(1, 1, 2)
    log.truncate_from(1)
    assert log.unsaved_from == 1
    assert log.last_index == 0


def test_cutting_only_the_last_entry_is_unsaved_from_it():
    log = saved_log(1, 1, 2)
    log.truncate_from(3)
    assert log.unsaved_from == 3


def test_cutting_past_the_end_changes_nothing():
    log = saved_log(1, 1, 2)
    log.truncate_from(4)
    log.truncate_from(9)
    assert log.unsaved_from is None


def test_cutting_past_the_end_keeps_an_earlier_unsaved_index():
    log = saved_log(1, 1)
    log.append(LogEntry(2, "new"))
    log.truncate_from(7)
    assert log.unsaved_from == 3


def test_cutting_then_appending_stays_unsaved_from_the_cut():
    log = saved_log(1, 1, 2, 2)
    log.truncate_from(2)
    log.append(LogEntry(3, "replacement"))
    log.append(LogEntry(3, "another"))
    assert log.unsaved_from == 2


def test_appending_then_cutting_earlier_moves_the_unsaved_index_back():
    log = saved_log(1, 1, 2)
    log.append(LogEntry(2, "new"))
    log.truncate_from(2)
    assert log.unsaved_from == 2


def test_cutting_later_than_the_unsaved_index_does_not_move_it_forward():
    log = saved_log(1, 1)
    for command in ("new3", "new4", "new5"):
        log.append(LogEntry(2, command))
    log.truncate_from(5)
    assert log.unsaved_from == 3


def test_a_refused_append_marks_nothing():
    log = saved_log(1, 3)
    with pytest.raises(ValueError):
        log.append(LogEntry(2, "stale"))
    assert log.unsaved_from is None


def test_a_refused_cut_marks_nothing():
    log = saved_log(1, 3)
    with pytest.raises(ValueError):
        log.truncate_from(0)
    assert log.unsaved_from is None


def test_reading_marks_nothing():
    log = saved_log(1, 1, 2)
    log.term_at(2)
    log.entry_at(3)
    log.entries_from(1)
    log.matches(2, 1)
    assert log.last_index == 3 and log.last_term == 2
    assert log.unsaved_from is None


def test_saving_twice_in_a_row_is_harmless():
    log = make_log(1, 1)
    log.mark_saved()
    log.mark_saved()
    assert log.unsaved_from is None
    log.append(LogEntry(1, "new"))
    assert log.unsaved_from == 3


def test_two_logs_track_their_unsaved_entries_separately():
    first, second = saved_log(1, 1), saved_log(1, 1)
    first.append(LogEntry(2, "new"))
    assert first.unsaved_from == 3
    assert second.unsaved_from is None


def save(log, disk):
    if log.unsaved_from is not None:
        del disk[log.unsaved_from - 1 :]
        disk.extend(log.entries_from(log.unsaved_from))
        log.mark_saved()


def test_a_copy_kept_up_to_date_from_the_unsaved_index_always_equals_the_log():
    for seed in range(300):
        rng = random.Random(seed)
        log, disk, history = Log(), [], []
        try:
            for _ in range(60):
                choice = rng.random()
                if choice < 0.5:
                    term = log.last_term + rng.randint(0, 1)
                    history.append(f"append(term={term})")
                    log.append(LogEntry(term, f"cmd{len(history)}"))
                elif choice < 0.75:
                    index = rng.randint(1, log.last_index + 2)
                    history.append(f"truncate_from({index})")
                    log.truncate_from(index)
                else:
                    history.append("save")
                    save(log, disk)
                    assert disk == log.entries_from(1)
                    assert log.unsaved_from is None
                if log.unsaved_from is not None:
                    assert 1 <= log.unsaved_from <= log.last_index + 1
                    assert disk[: log.unsaved_from - 1] == log.entries_from(1)[: log.unsaved_from - 1]
            save(log, disk)
            assert disk == log.entries_from(1)
        except AssertionError as error:
            raise AssertionError(f"seed {seed} failed after: {', '.join(history)}") from error
