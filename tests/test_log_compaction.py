"""A log can drop the entries a snapshot covers and still answer every question about the entries after them."""

import random

import pytest

from graft.raft.log import Log, LogEntry


def make_log(*terms):
    log = Log()
    for position, term in enumerate(terms, start=1):
        log.append(LogEntry(term, f"cmd{position}"))
    log.mark_saved()
    return log


def entry(position, term):
    return LogEntry(term, f"cmd{position}")


def test_a_new_log_has_no_snapshot_behind_it():
    log = Log()
    assert (log.snapshot_index, log.snapshot_term) == (0, 0)


def test_appending_does_not_move_the_snapshot_point():
    log = make_log(1, 1, 2)
    assert (log.snapshot_index, log.snapshot_term) == (0, 0)


def test_compacting_remembers_the_index_and_term_of_the_last_entry_it_dropped():
    log = make_log(1, 1, 2, 3, 3)
    assert log.compact(3) is None
    assert (log.snapshot_index, log.snapshot_term) == (3, 2)


def test_compacting_keeps_the_last_index_and_last_term():
    log = make_log(1, 1, 2, 3, 3)
    log.compact(3)
    assert (log.last_index, log.last_term) == (5, 3)


def test_the_entries_after_the_snapshot_keep_their_indexes():
    log = make_log(1, 1, 2, 3, 3)
    log.compact(3)
    assert log.entry_at(4) == entry(4, 3)
    assert log.entry_at(5) == entry(5, 3)
    assert log.entries_from(4) == [entry(4, 3), entry(5, 3)]
    assert log.entries_from(5) == [entry(5, 3)]
    assert log.entries_from(6) == []
    assert (log.term_at(4), log.term_at(5)) == (3, 3)


def test_the_term_of_the_snapshot_point_entry_is_still_known():
    log = make_log(1, 1, 2, 3, 3)
    log.compact(3)
    assert log.term_at(3) == 2


@pytest.mark.parametrize("index", [0, 1, 2])
def test_the_term_of_an_entry_before_the_snapshot_point_is_gone(index):
    log = make_log(1, 1, 2, 3, 3)
    log.compact(3)
    with pytest.raises(IndexError):
        log.term_at(index)


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_an_entry_the_snapshot_covers_cannot_be_read(index):
    log = make_log(1, 1, 2, 3, 3)
    log.compact(3)
    with pytest.raises(IndexError):
        log.entry_at(index)
    with pytest.raises(IndexError):
        log.entries_from(index)


def test_reading_past_the_end_is_still_an_error_after_compacting():
    log = make_log(1, 1, 2, 3, 3)
    log.compact(3)
    with pytest.raises(IndexError):
        log.term_at(6)
    with pytest.raises(IndexError):
        log.entry_at(6)
    with pytest.raises(IndexError):
        log.entries_from(7)


def test_a_log_compacted_to_its_end_holds_no_entries_but_knows_where_it_is():
    log = make_log(1, 2, 2)
    log.compact(3)
    assert (log.last_index, log.last_term) == (3, 2)
    assert (log.snapshot_index, log.snapshot_term) == (3, 2)
    assert log.entries_from(4) == []
    assert log.term_at(3) == 2


def test_appending_continues_after_the_snapshot():
    log = make_log(1, 2, 2)
    log.compact(3)
    assert log.append(LogEntry(2, "next")) == 4
    assert log.append(LogEntry(5, "later")) == 5
    assert log.entries_from(4) == [LogEntry(2, "next"), LogEntry(5, "later")]
    assert log.unsaved_from == 4


def test_an_entry_older_than_the_snapshot_term_is_refused_after_compacting_everything():
    log = make_log(1, 4, 4)
    log.compact(3)
    with pytest.raises(ValueError):
        log.append(LogEntry(3, "stale"))
    assert log.last_index == 3


def test_compacting_twice_moves_the_snapshot_point_forward():
    log = make_log(1, 1, 2, 3, 3, 4)
    log.compact(2)
    log.compact(5)
    assert (log.snapshot_index, log.snapshot_term) == (5, 3)
    assert log.entries_from(6) == [entry(6, 4)]


def test_compacting_to_the_current_snapshot_point_changes_nothing():
    log = make_log(1, 1, 2, 3)
    log.compact(2)
    log.compact(2)
    assert (log.snapshot_index, log.snapshot_term) == (2, 1)
    assert log.entries_from(3) == [entry(3, 2), entry(4, 3)]
    Log().compact(0)


@pytest.mark.parametrize("index", [1, 0, -1])
def test_the_snapshot_point_cannot_move_back(index):
    log = make_log(1, 1, 2, 3)
    log.compact(2)
    with pytest.raises(ValueError):
        log.compact(index)
    assert log.snapshot_index == 2


@pytest.mark.parametrize("index", [5, 6, 100])
def test_entries_that_do_not_exist_cannot_be_compacted(index):
    log = make_log(1, 1, 2, 3)
    with pytest.raises(ValueError):
        log.compact(index)
    assert log.snapshot_index == 0
    assert log.entries_from(1) == [entry(1, 1), entry(2, 1), entry(3, 2), entry(4, 3)]


def test_entries_that_are_not_saved_yet_cannot_be_compacted():
    log = make_log(1, 1)
    log.append(LogEntry(2, "unsaved"))
    assert log.unsaved_from == 3
    with pytest.raises(ValueError):
        log.compact(3)
    assert log.snapshot_index == 0
    log.compact(2)
    assert log.snapshot_index == 2
    assert log.unsaved_from == 3


def test_compacting_saved_entries_leaves_nothing_to_save():
    log = make_log(1, 1, 2)
    log.compact(2)
    assert log.unsaved_from is None


def test_cutting_after_the_snapshot_point_works_as_before():
    log = make_log(1, 1, 2, 3, 3)
    log.compact(2)
    log.truncate_from(4)
    assert log.last_index == 3
    assert log.entries_from(3) == [entry(3, 2)]
    assert log.unsaved_from == 4
    log.truncate_from(3)
    assert (log.last_index, log.last_term) == (2, 1)


@pytest.mark.parametrize("index", [2, 1, 0])
def test_entries_the_snapshot_covers_cannot_be_cut(index):
    log = make_log(1, 1, 2, 3)
    log.compact(2)
    with pytest.raises(ValueError):
        log.truncate_from(index)
    assert log.last_index == 4


def test_matching_works_on_the_entries_after_the_snapshot():
    log = make_log(1, 1, 2, 3)
    log.compact(2)
    assert log.matches(3, 2) is True
    assert log.matches(4, 3) is True
    assert log.matches(4, 2) is False
    assert log.matches(5, 3) is False


def test_the_snapshot_point_matches_only_with_its_own_term():
    log = make_log(1, 1, 2, 3)
    log.compact(2)
    assert log.matches(2, 1) is True
    assert log.matches(2, 2) is False


def test_everything_before_the_snapshot_point_counts_as_matching():
    log = make_log(1, 1, 2, 3)
    log.compact(3)
    assert log.matches(1, 1) is True
    assert log.matches(2, 99) is True
    assert log.matches(0, 0) is True
    assert log.matches(-1, 0) is False


def test_installing_a_snapshot_ahead_of_the_log_replaces_the_whole_log():
    log = make_log(1, 1, 2)
    assert log.install_snapshot(10, 4) is None
    assert (log.snapshot_index, log.snapshot_term) == (10, 4)
    assert (log.last_index, log.last_term) == (10, 4)
    assert log.entries_from(11) == []


def test_installing_a_snapshot_on_an_empty_log_sets_the_starting_point():
    log = Log()
    log.install_snapshot(7, 3)
    assert (log.last_index, log.last_term) == (7, 3)
    assert log.append(LogEntry(3, "next")) == 8


def test_installing_a_snapshot_the_log_agrees_with_keeps_the_entries_after_it():
    log = make_log(1, 1, 2, 3, 3)
    log.install_snapshot(3, 2)
    assert (log.snapshot_index, log.snapshot_term) == (3, 2)
    assert log.entries_from(4) == [entry(4, 3), entry(5, 3)]
    assert log.unsaved_from is None


def test_installing_a_snapshot_the_log_disagrees_with_drops_every_entry():
    log = make_log(1, 1, 2, 3, 3)
    log.install_snapshot(3, 9)
    assert (log.snapshot_index, log.snapshot_term) == (3, 9)
    assert (log.last_index, log.last_term) == (3, 9)
    assert log.entries_from(4) == []


def test_after_a_snapshot_replaced_entries_the_saved_copy_must_be_cut_right_after_it():
    log = make_log(1, 1, 2, 3, 3)
    log.install_snapshot(3, 9)
    assert log.unsaved_from == 4
    other = make_log(1, 1)
    other.install_snapshot(10, 4)
    assert other.unsaved_from == 11


def test_a_snapshot_that_replaces_unsaved_entries_leaves_only_the_cut_to_save():
    log = make_log(1, 1)
    log.append(LogEntry(2, "unsaved"))
    log.install_snapshot(8, 5)
    assert log.unsaved_from == 9
    assert log.last_index == 8


def test_installing_a_snapshot_older_than_the_current_one_is_refused():
    log = make_log(1, 1, 2, 3)
    log.compact(3)
    with pytest.raises(ValueError):
        log.install_snapshot(2, 1)
    assert (log.snapshot_index, log.snapshot_term) == (3, 2)
    assert log.entries_from(4) == [entry(4, 3)]


def test_two_logs_keep_their_snapshot_points_apart():
    first, second = make_log(1, 1, 2), make_log(1, 1, 2)
    first.compact(2)
    assert second.snapshot_index == 0
    assert second.entries_from(1) == [entry(1, 1), entry(2, 1), entry(3, 2)]


def test_a_compacted_log_always_agrees_with_a_plain_list_that_remembers_everything():
    for seed in range(300):
        rng = random.Random(seed)
        log, model, base, history = Log(), [], 0, []
        try:
            for _ in range(60):
                choice = rng.random()
                last_term = model[-1].term if model else 0
                if choice < 0.5:
                    new = LogEntry(last_term + rng.randint(0, 1), f"cmd{len(history)}")
                    history.append(f"append(term={new.term})")
                    model.append(new)
                    assert log.append(new) == len(model)
                elif choice < 0.65 and len(model) > base:
                    index = rng.randint(base + 1, len(model) + 1)
                    history.append(f"truncate_from({index})")
                    del model[index - 1 :]
                    log.truncate_from(index)
                elif choice < 0.85 and len(model) > base:
                    log.mark_saved()
                    index = rng.randint(base, len(model))
                    history.append(f"compact({index})")
                    log.compact(index)
                    base = index
                else:
                    history.append("mark_saved")
                    log.mark_saved()
                assert log.last_index == len(model)
                assert log.last_term == last_term_of(model)
                assert log.snapshot_index == base
                assert log.snapshot_term == (model[base - 1].term if base else 0)
                assert log.entries_from(base + 1) == model[base:]
                for index in range(base + 1, len(model) + 1):
                    assert log.entry_at(index) == model[index - 1]
                    assert log.term_at(index) == model[index - 1].term
                    assert log.matches(index, model[index - 1].term)
                if base:
                    with pytest.raises(IndexError):
                        log.entry_at(base)
        except Exception as error:
            raise AssertionError(f"seed {seed} failed after: {', '.join(history)}: {error!r}") from error


def last_term_of(model):
    return model[-1].term if model else 0
