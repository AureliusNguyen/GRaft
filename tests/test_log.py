"""The log stores entries by 1-based index and supports append, lookup, suffix reads and truncation."""

import random

import pytest

from graft.raft.log import Log, LogEntry


def entries_with_terms(*terms):
    return [LogEntry(term, f"cmd{position}") for position, term in enumerate(terms, start=1)]


def make_log(*terms):
    log = Log()
    for entry in entries_with_terms(*terms):
        log.append(entry)
    return log


def test_entry_exposes_term_and_command():
    entry = LogEntry(3, "set x 1")
    assert entry.term == 3
    assert entry.command == "set x 1"


def test_entries_compare_by_value():
    assert LogEntry(1, "a") == LogEntry(1, "a")
    assert LogEntry(1, "a") != LogEntry(2, "a")
    assert LogEntry(1, "a") != LogEntry(1, "b")


def test_entry_is_immutable():
    entry = LogEntry(1, "a")
    with pytest.raises(AttributeError):
        entry.term = 2
    with pytest.raises(AttributeError):
        entry.command = "b"


def test_empty_log_has_last_index_zero():
    assert Log().last_index == 0


def test_empty_log_has_last_term_zero():
    assert Log().last_term == 0


def test_term_before_the_log_is_zero():
    assert Log().term_at(0) == 0
    assert make_log(1, 2).term_at(0) == 0


def test_empty_log_has_no_entries_from_one():
    assert Log().entries_from(1) == []


def test_two_logs_do_not_share_entries():
    first = Log()
    second = Log()
    first.append(LogEntry(1, "a"))
    assert second.last_index == 0


def test_append_returns_one_based_indexes():
    log = Log()
    assert log.append(LogEntry(1, "a")) == 1
    assert log.append(LogEntry(1, "b")) == 2
    assert log.append(LogEntry(2, "c")) == 3


def test_append_updates_last_index_and_last_term():
    log = Log()
    log.append(LogEntry(1, "a"))
    assert (log.last_index, log.last_term) == (1, 1)
    log.append(LogEntry(4, "b"))
    assert (log.last_index, log.last_term) == (2, 4)


def test_append_accepts_same_term_as_last():
    log = make_log(2)
    assert log.append(LogEntry(2, "again")) == 2
    assert log.last_term == 2


def test_append_rejects_term_lower_than_last():
    log = make_log(1, 3)
    with pytest.raises(ValueError):
        log.append(LogEntry(2, "stale"))


def test_rejected_append_leaves_log_unchanged():
    log = make_log(1, 3)
    with pytest.raises(ValueError):
        log.append(LogEntry(2, "stale"))
    assert log.last_index == 2
    assert log.last_term == 3
    assert log.entries_from(1) == entries_with_terms(1, 3)


def test_term_at_first_middle_last():
    log = make_log(1, 2, 5)
    assert [log.term_at(index) for index in (1, 2, 3)] == [1, 2, 5]


def test_entry_at_first_middle_last():
    log = make_log(1, 2, 5)
    expected = entries_with_terms(1, 2, 5)
    assert [log.entry_at(index) for index in (1, 2, 3)] == expected


@pytest.mark.parametrize("index", [4, 5, 100])
def test_term_at_past_the_end_raises(index):
    with pytest.raises(IndexError):
        make_log(1, 2, 5).term_at(index)


@pytest.mark.parametrize("index", [-1, -2, -3, -100])
def test_term_at_negative_index_raises(index):
    with pytest.raises(IndexError):
        make_log(1, 2, 5).term_at(index)


def test_term_at_one_on_empty_log_raises():
    with pytest.raises(IndexError):
        Log().term_at(1)


@pytest.mark.parametrize("index", [0, -1, -2, -3, 4, 100])
def test_entry_at_out_of_range_raises(index):
    with pytest.raises(IndexError):
        make_log(1, 2, 5).entry_at(index)


@pytest.mark.parametrize("index", [0, 1, -1])
def test_entry_at_on_empty_log_raises(index):
    with pytest.raises(IndexError):
        Log().entry_at(index)


def test_entries_from_one_returns_everything():
    assert make_log(1, 2, 5).entries_from(1) == entries_with_terms(1, 2, 5)


def test_entries_from_middle_returns_suffix():
    assert make_log(1, 2, 5).entries_from(2) == entries_with_terms(1, 2, 5)[1:]


def test_entries_from_last_returns_one_entry():
    assert make_log(1, 2, 5).entries_from(3) == entries_with_terms(1, 2, 5)[2:]


def test_entries_from_just_past_the_end_is_empty():
    assert make_log(1, 2, 5).entries_from(4) == []


@pytest.mark.parametrize("index", [0, -1, -3, 5, 100])
def test_entries_from_out_of_range_raises(index):
    with pytest.raises(IndexError):
        make_log(1, 2, 5).entries_from(index)


@pytest.mark.parametrize("index", [0, 2])
def test_entries_from_out_of_range_on_empty_log_raises(index):
    with pytest.raises(IndexError):
        Log().entries_from(index)


@pytest.mark.parametrize("index", [1, 2, 4])
def test_changing_the_returned_list_does_not_change_the_log(index):
    log = make_log(1, 2, 5)
    returned = log.entries_from(index)
    returned.append(LogEntry(9, "intruder"))
    returned.clear()
    assert log.last_index == 3
    assert log.entries_from(1) == entries_with_terms(1, 2, 5)


def test_returned_list_does_not_follow_later_appends():
    log = make_log(1, 2)
    returned = log.entries_from(1)
    log.append(LogEntry(3, "later"))
    assert returned == entries_with_terms(1, 2)


def test_truncate_from_middle_removes_that_entry_and_all_after():
    log = make_log(1, 2, 5, 5)
    log.truncate_from(3)
    assert log.last_index == 2
    assert log.last_term == 2
    assert log.entries_from(1) == entries_with_terms(1, 2)


def test_truncate_from_last_removes_only_the_last_entry():
    log = make_log(1, 2, 5)
    log.truncate_from(3)
    assert log.entries_from(1) == entries_with_terms(1, 2)


def test_truncate_from_one_empties_the_log():
    log = make_log(1, 2, 5)
    log.truncate_from(1)
    assert log.last_index == 0
    assert log.last_term == 0
    assert log.entries_from(1) == []


@pytest.mark.parametrize("index", [4, 5, 100])
def test_truncate_past_the_end_changes_nothing(index):
    log = make_log(1, 2, 5)
    log.truncate_from(index)
    assert log.entries_from(1) == entries_with_terms(1, 2, 5)


def test_truncate_on_empty_log_changes_nothing():
    log = Log()
    log.truncate_from(1)
    assert log.last_index == 0


@pytest.mark.parametrize("index", [0, -1, -3])
def test_truncate_below_one_raises_and_changes_nothing(index):
    log = make_log(1, 2, 5)
    with pytest.raises(ValueError):
        log.truncate_from(index)
    assert log.entries_from(1) == entries_with_terms(1, 2, 5)


def test_removed_entries_are_no_longer_readable():
    log = make_log(1, 2, 5)
    log.truncate_from(2)
    with pytest.raises(IndexError):
        log.term_at(2)
    with pytest.raises(IndexError):
        log.entry_at(3)


def test_append_after_truncate_reuses_the_freed_index():
    log = make_log(1, 2, 5)
    log.truncate_from(2)
    assert log.append(LogEntry(3, "replacement")) == 2
    assert log.entry_at(2) == LogEntry(3, "replacement")
    assert log.last_term == 3


def test_append_after_truncate_is_checked_against_the_new_last_term():
    log = make_log(1, 2, 5)
    log.truncate_from(3)
    assert log.append(LogEntry(3, "lower than removed tail")) == 3
    log.truncate_from(2)
    with pytest.raises(ValueError):
        log.append(LogEntry(0, "lower than new last term"))


def test_append_after_emptying_accepts_any_term():
    log = make_log(4, 7)
    log.truncate_from(1)
    assert log.append(LogEntry(1, "fresh start")) == 1


def assert_log_equals_model(log, model):
    size = len(model)
    assert log.last_index == size
    assert log.last_term == (model[-1].term if model else 0)
    assert log.term_at(0) == 0
    for index in range(1, size + 1):
        assert log.term_at(index) == model[index - 1].term
        assert log.entry_at(index) == model[index - 1]
        assert log.entries_from(index) == model[index - 1:]
    assert log.entries_from(size + 1) == []
    for index in (-1, size + 1):
        with pytest.raises(IndexError):
            log.term_at(index)
    for index in (0, size + 1):
        with pytest.raises(IndexError):
            log.entry_at(index)
    for index in (0, size + 2):
        with pytest.raises(IndexError):
            log.entries_from(index)


def apply_random_operation(rng, log, model, history):
    last_term = model[-1].term if model else 0
    choice = rng.random()
    if choice < 0.55:
        entry = LogEntry(last_term + rng.randint(0, 2), f"op{len(history)}")
        history.append(f"append(term={entry.term})")
        assert log.append(entry) == len(model) + 1
        model.append(entry)
    elif choice < 0.70 and last_term > 0:
        entry = LogEntry(rng.randint(0, last_term - 1), "stale")
        history.append(f"append(term={entry.term}) expecting ValueError")
        with pytest.raises(ValueError):
            log.append(entry)
    else:
        index = rng.randint(1, len(model) + 2)
        history.append(f"truncate_from({index})")
        log.truncate_from(index)
        del model[index - 1:]


def test_random_operations_match_a_plain_list():
    for seed in range(200):
        rng = random.Random(seed)
        log, model, history = Log(), [], []
        try:
            for _ in range(40):
                apply_random_operation(rng, log, model, history)
                assert_log_equals_model(log, model)
        except BaseException as error:
            raise AssertionError(f"seed {seed} failed after: {', '.join(history)}") from error
