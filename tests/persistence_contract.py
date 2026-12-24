"""What every persistence must do: keep a node's term, vote and log entries, and refuse a save that would break them."""

import random

import pytest

from graft.raft.log import Log, LogEntry
from graft.raft.persistence.base import Persistence, SavedState


def entries(*terms, start=1):
    return tuple(
        LogEntry(term, {"op": "set", "key": f"k{position}", "value": position})
        for position, term in enumerate(terms, start=start)
    )


def persistence_with(new_persistence, current_term, voted_for, *terms):
    persistence = new_persistence()
    persistence.save(current_term, voted_for, 1, entries(*terms))
    return persistence


def test_it_is_a_persistence(new_persistence):
    assert isinstance(new_persistence(), Persistence)


def test_a_new_persistence_holds_term_zero_no_vote_and_no_entries(new_persistence):
    assert new_persistence().load() == SavedState(0, None, ())


def test_loading_gives_a_saved_state_with_its_three_parts(new_persistence):
    state = persistence_with(new_persistence, 2, "b", 1, 2).load()
    assert isinstance(state, SavedState)
    assert state.current_term == 2
    assert state.voted_for == "b"
    assert state.entries == entries(1, 2)


def test_a_saved_state_compares_by_value_and_cannot_be_changed():
    assert SavedState(1, "a", ()) == SavedState(1, "a", ())
    assert SavedState(1, "a", ()) != SavedState(2, "a", ())
    with pytest.raises(AttributeError):
        SavedState(1, "a", ()).current_term = 5


def test_loaded_entries_are_a_tuple(new_persistence):
    persistence = new_persistence()
    assert isinstance(persistence.load().entries, tuple)
    persistence.save(1, None, 1, list(entries(1, 1)))
    assert isinstance(persistence.load().entries, tuple)
    assert persistence.load().entries == entries(1, 1)


def test_saving_returns_nothing(new_persistence):
    assert new_persistence().save(1, "a") is None


def test_the_term_and_vote_are_saved(new_persistence):
    persistence = new_persistence()
    persistence.save(3, "c")
    assert persistence.load() == SavedState(3, "c", ())


def test_a_term_without_a_vote_is_saved(new_persistence):
    persistence = new_persistence()
    persistence.save(4, None)
    assert persistence.load() == SavedState(4, None, ())


def test_saving_only_the_term_and_vote_keeps_the_entries(new_persistence):
    persistence = persistence_with(new_persistence, 1, None, 1, 1)
    persistence.save(2, "b")
    assert persistence.load() == SavedState(2, "b", entries(1, 1))
    persistence.save(3, None, None)
    assert persistence.load() == SavedState(3, None, entries(1, 1))
    persistence.save(4, None, None, ())
    assert persistence.load() == SavedState(4, None, entries(1, 1))


def test_the_first_entries_are_saved_from_index_one(new_persistence):
    persistence = new_persistence()
    persistence.save(1, "a", 1, entries(1, 1, 1))
    assert persistence.load() == SavedState(1, "a", entries(1, 1, 1))


def test_new_entries_are_added_after_the_saved_ones(new_persistence):
    persistence = persistence_with(new_persistence, 1, "a", 1, 1)
    persistence.save(1, "a", 3, entries(1, start=3))
    persistence.save(2, None, 4, entries(2, 2, start=4))
    assert persistence.load() == SavedState(2, None, entries(1, 1, 1, 2, 2))


def test_saving_from_an_earlier_index_replaces_everything_from_there(new_persistence):
    persistence = persistence_with(new_persistence, 2, None, 1, 1, 2, 2)
    replacement = (LogEntry(3, "x"), LogEntry(3, "y"), LogEntry(3, "z"))
    persistence.save(3, None, 2, replacement)
    assert persistence.load() == SavedState(3, None, entries(1) + replacement)


def test_a_shorter_replacement_leaves_no_old_entries_behind(new_persistence):
    persistence = persistence_with(new_persistence, 2, None, 1, 1, 2, 2, 2)
    persistence.save(3, None, 2, (LogEntry(3, "only"),))
    assert persistence.load().entries == entries(1) + (LogEntry(3, "only"),)


def test_saving_from_an_index_with_no_entries_only_cuts(new_persistence):
    persistence = persistence_with(new_persistence, 2, None, 1, 1, 2, 2)
    persistence.save(2, None, 3, ())
    assert persistence.load().entries == entries(1, 1)
    persistence.save(2, None, 3)
    assert persistence.load().entries == entries(1, 1)


def test_cutting_from_index_one_empties_the_entries(new_persistence):
    persistence = persistence_with(new_persistence, 2, "b", 1, 1, 2)
    persistence.save(2, "b", 1, ())
    assert persistence.load() == SavedState(2, "b", ())


def test_saving_from_the_last_index_replaces_only_the_last_entry(new_persistence):
    persistence = persistence_with(new_persistence, 2, None, 1, 1, 2)
    persistence.save(3, None, 3, (LogEntry(3, "new"),))
    assert persistence.load().entries == entries(1, 1) + (LogEntry(3, "new"),)


@pytest.mark.parametrize("unsaved_from", [4, 5, 50])
def test_a_save_that_would_leave_a_gap_is_refused_and_changes_nothing(new_persistence, unsaved_from):
    persistence = persistence_with(new_persistence, 1, "a", 1, 1)
    with pytest.raises(ValueError):
        persistence.save(7, "c", unsaved_from, (LogEntry(7, "x"),))
    assert persistence.load() == SavedState(1, "a", entries(1, 1))


def test_a_gap_is_refused_on_an_empty_persistence(new_persistence):
    persistence = new_persistence()
    with pytest.raises(ValueError):
        persistence.save(1, None, 2, (LogEntry(1, "x"),))
    assert persistence.load() == SavedState(0, None, ())


def test_a_gap_is_refused_even_with_no_entries_to_write(new_persistence):
    persistence = persistence_with(new_persistence, 1, None, 1, 1)
    with pytest.raises(ValueError):
        persistence.save(1, None, 4, ())
    assert persistence.load().entries == entries(1, 1)


@pytest.mark.parametrize("unsaved_from", [0, -1, -3])
def test_an_index_below_one_is_refused_and_changes_nothing(new_persistence, unsaved_from):
    persistence = persistence_with(new_persistence, 1, "a", 1, 1, 1)
    with pytest.raises(ValueError):
        persistence.save(2, None, unsaved_from, (LogEntry(2, "x"),))
    assert persistence.load() == SavedState(1, "a", entries(1, 1, 1))


def test_entries_without_an_index_are_refused_and_change_nothing(new_persistence):
    persistence = persistence_with(new_persistence, 1, "a", 1, 1)
    with pytest.raises(ValueError):
        persistence.save(2, None, None, (LogEntry(2, "x"),))
    assert persistence.load() == SavedState(1, "a", entries(1, 1))


def test_a_lower_term_is_refused_and_changes_nothing(new_persistence):
    persistence = persistence_with(new_persistence, 5, "a", 1, 1)
    with pytest.raises(ValueError):
        persistence.save(4, "b", 3, (LogEntry(4, "x"),))
    with pytest.raises(ValueError):
        persistence.save(0, None)
    assert persistence.load() == SavedState(5, "a", entries(1, 1))


def test_the_same_term_and_vote_can_be_saved_again(new_persistence):
    persistence = new_persistence()
    persistence.save(3, "b")
    persistence.save(3, "b")
    persistence.save(3, "b", 1, entries(3))
    assert persistence.load() == SavedState(3, "b", entries(3))


def test_a_vote_can_be_added_to_a_term_that_had_none(new_persistence):
    persistence = new_persistence()
    persistence.save(3, None)
    persistence.save(3, "b")
    assert persistence.load() == SavedState(3, "b", ())


def test_a_different_vote_in_the_same_term_is_refused_and_changes_nothing(new_persistence):
    persistence = persistence_with(new_persistence, 3, "b", 1, 1)
    with pytest.raises(ValueError):
        persistence.save(3, "c", 3, (LogEntry(3, "x"),))
    assert persistence.load() == SavedState(3, "b", entries(1, 1))


def test_taking_back_a_vote_in_the_same_term_is_refused(new_persistence):
    persistence = persistence_with(new_persistence, 3, "b", 1, 1)
    with pytest.raises(ValueError):
        persistence.save(3, None, 1, ())
    assert persistence.load() == SavedState(3, "b", entries(1, 1))


def test_a_higher_term_may_carry_any_vote(new_persistence):
    persistence = new_persistence()
    persistence.save(3, "b")
    persistence.save(4, "c")
    assert persistence.load() == SavedState(4, "c", ())
    persistence.save(5, None)
    assert persistence.load() == SavedState(5, None, ())
    persistence.save(9, "b")
    assert persistence.load() == SavedState(9, "b", ())


def test_a_refused_save_does_not_block_the_next_good_one(new_persistence):
    persistence = persistence_with(new_persistence, 2, "a", 1, 1)
    with pytest.raises(ValueError):
        persistence.save(2, "a", 9, (LogEntry(2, "x"),))
    persistence.save(2, "a", 3, (LogEntry(2, "x"),))
    assert persistence.load() == SavedState(2, "a", entries(1, 1) + (LogEntry(2, "x"),))


def test_loading_changes_nothing(new_persistence):
    persistence = persistence_with(new_persistence, 2, "a", 1, 2)
    first = persistence.load()
    assert persistence.load() == first
    persistence.save(2, "a", 3, entries(2, start=3))
    assert persistence.load() == SavedState(2, "a", entries(1, 2, 2))


def test_two_persistences_do_not_share_anything(new_persistence):
    first, second = new_persistence(), new_persistence()
    first.save(3, "a", 1, entries(1, 3))
    assert second.load() == SavedState(0, None, ())
    second.save(1, "c", 1, entries(1))
    assert first.load() == SavedState(3, "a", entries(1, 3))


def test_changing_the_list_that_was_saved_does_not_change_what_is_stored(new_persistence):
    persistence = new_persistence()
    given = list(entries(1, 1))
    persistence.save(1, None, 1, given)
    given.append(LogEntry(1, "sneaked in"))
    given[0] = LogEntry(1, "swapped")
    assert persistence.load().entries == entries(1, 1)


def test_changing_a_command_after_saving_does_not_change_what_is_stored(new_persistence):
    persistence = new_persistence()
    command = {"op": "set", "key": "x", "value": [1, 2]}
    persistence.save(1, None, 1, (LogEntry(1, command),))
    command["key"] = "changed"
    command["value"].append(3)
    assert persistence.load().entries == (LogEntry(1, {"op": "set", "key": "x", "value": [1, 2]}),)


def test_changing_a_loaded_command_does_not_change_what_is_stored(new_persistence):
    persistence = new_persistence()
    persistence.save(1, None, 1, (LogEntry(1, {"op": "set", "key": "x", "value": [1, 2]}),))
    loaded = persistence.load().entries[0].command
    loaded["key"] = "changed"
    loaded["value"].append(3)
    assert persistence.load().entries == (LogEntry(1, {"op": "set", "key": "x", "value": [1, 2]}),)


@pytest.mark.parametrize(
    "command",
    [
        None,
        "text",
        "",
        7,
        2.5,
        True,
        [1, "two", None],
        {},
        {"op": "delete", "key": "x"},
        {"op": "set", "key": "nested", "value": {"list": [1, {"deep": None}], "flag": False}},
        {"op": "set", "key": "quote's \"and\" \\ slash", "value": "line\nbreak"},
    ],
)
def test_any_json_command_comes_back_exactly_as_saved(new_persistence, command):
    persistence = new_persistence()
    persistence.save(1, None, 1, (LogEntry(1, command),))
    [loaded] = persistence.load().entries
    assert loaded == LogEntry(1, command)
    assert type(loaded.command) is type(command)


def test_many_entries_keep_their_order(new_persistence):
    persistence = new_persistence()
    many = tuple(LogEntry(1 + position // 10, f"cmd{position}") for position in range(1, 121))
    persistence.save(13, None, 1, many[:50])
    persistence.save(13, None, 51, many[50:])
    assert persistence.load().entries == many


def test_a_log_saved_from_its_unsaved_index_can_always_be_loaded_back(new_persistence, random_runs):
    nodes = ["a", "b", "c"]
    for seed in range(random_runs):
        rng = random.Random(seed)
        persistence = new_persistence()
        log, current_term, voted_for, history = Log(), 0, None, []
        try:
            for _ in range(40):
                choice = rng.random()
                if choice < 0.35:
                    term = max(current_term, log.last_term)
                    current_term = term
                    history.append(f"append(term={term})")
                    log.append(LogEntry(term, {"op": "set", "key": "k", "value": len(history)}))
                elif choice < 0.5:
                    index = rng.randint(1, log.last_index + 2)
                    history.append(f"truncate_from({index})")
                    log.truncate_from(index)
                elif choice < 0.65:
                    current_term += rng.randint(1, 2)
                    voted_for = rng.choice(nodes + [None])
                    history.append(f"new term {current_term}, vote {voted_for}")
                elif choice < 0.75 and voted_for is None:
                    voted_for = rng.choice(nodes)
                    history.append(f"vote {voted_for}")
                else:
                    history.append("save")
                    unsaved_from = log.unsaved_from
                    if unsaved_from is None:
                        persistence.save(current_term, voted_for)
                    else:
                        persistence.save(current_term, voted_for, unsaved_from, log.entries_from(unsaved_from))
                    log.mark_saved()
                    expected = SavedState(current_term, voted_for, tuple(log.entries_from(1)))
                    assert persistence.load() == expected
        except (AssertionError, ValueError) as error:
            raise AssertionError(f"seed {seed} failed after: {', '.join(history)}") from error


SNAPSHOT = {"last_applied": 3, "data": {"x": [1, {"deep": None}], "y": "text"}, "requests": {"r1": [2, {"ok": True}]}}


def test_a_saved_state_has_no_snapshot_unless_one_is_given():
    state = SavedState(0, None, ())
    assert (state.snapshot_index, state.snapshot_term, state.snapshot) == (0, 0, None)
    assert state == SavedState(0, None, (), 0, 0, None)
    assert SavedState(1, "a", (), 5, 2, {"x": 1}) != SavedState(1, "a", (), 5, 2, {"x": 2})


def test_a_new_persistence_holds_no_snapshot(new_persistence):
    state = new_persistence().load()
    assert (state.snapshot_index, state.snapshot_term, state.snapshot) == (0, 0, None)


def test_a_snapshot_is_saved_with_its_index_and_term(new_persistence):
    persistence = persistence_with(new_persistence, 2, "b", 1, 1, 2, 2)
    assert persistence.save_snapshot(3, 2, SNAPSHOT) is None
    state = persistence.load()
    assert (state.snapshot_index, state.snapshot_term) == (3, 2)
    assert state.snapshot == SNAPSHOT


def test_saving_a_snapshot_drops_the_entries_it_covers_and_keeps_the_rest(new_persistence):
    persistence = persistence_with(new_persistence, 2, "b", 1, 1, 2, 2, 2)
    persistence.save_snapshot(3, 2, SNAPSHOT)
    assert persistence.load().entries == entries(1, 1, 2, 2, 2)[3:]


def test_saving_a_snapshot_leaves_the_term_and_vote_alone(new_persistence):
    persistence = persistence_with(new_persistence, 7, "c", 1, 1, 2)
    persistence.save_snapshot(2, 1, SNAPSHOT)
    state = persistence.load()
    assert (state.current_term, state.voted_for) == (7, "c")


def test_a_snapshot_of_the_whole_log_leaves_no_entries(new_persistence):
    persistence = persistence_with(new_persistence, 2, None, 1, 1, 2)
    persistence.save_snapshot(3, 2, SNAPSHOT)
    assert persistence.load() == SavedState(2, None, (), 3, 2, SNAPSHOT)


def test_a_snapshot_from_far_ahead_replaces_every_saved_entry(new_persistence):
    persistence = persistence_with(new_persistence, 2, None, 1, 1, 2)
    persistence.save_snapshot(50, 9, SNAPSHOT)
    assert persistence.load() == SavedState(2, None, (), 50, 9, SNAPSHOT)


def test_a_snapshot_can_be_saved_on_a_persistence_that_holds_nothing(new_persistence):
    persistence = new_persistence()
    persistence.save_snapshot(4, 2, SNAPSHOT)
    assert persistence.load() == SavedState(0, None, (), 4, 2, SNAPSHOT)


def test_entries_are_saved_after_a_snapshot_at_the_indexes_that_follow_it(new_persistence):
    persistence = persistence_with(new_persistence, 2, None, 1, 1, 2)
    persistence.save_snapshot(3, 2, SNAPSHOT)
    persistence.save(3, None, 4, entries(3, 3, start=4))
    assert persistence.load().entries == entries(3, 3, start=4)
    persistence.save(3, None, 6, entries(3, start=6))
    assert persistence.load().entries == entries(3, 3, start=4) + entries(3, start=6)
    persistence.save(4, None, 5, entries(4, start=5))
    assert persistence.load().entries == entries(3, start=4) + entries(4, start=5)


def test_entries_kept_after_a_snapshot_can_be_extended_and_replaced(new_persistence):
    persistence = persistence_with(new_persistence, 2, None, 1, 1, 2, 2, 2)
    persistence.save_snapshot(3, 2, SNAPSHOT)
    persistence.save(2, None, 6, entries(2, start=6))
    assert persistence.load().entries == entries(1, 1, 2, 2, 2)[3:] + entries(2, start=6)
    persistence.save(3, None, 5, (LogEntry(3, "replaced"),))
    assert persistence.load().entries == entries(1, 1, 2, 2)[3:] + (LogEntry(3, "replaced"),)


def test_cutting_right_after_the_snapshot_removes_every_entry(new_persistence):
    persistence = persistence_with(new_persistence, 2, None, 1, 1, 2, 2, 2)
    persistence.save_snapshot(3, 2, SNAPSHOT)
    persistence.save(2, None, 4, ())
    assert persistence.load() == SavedState(2, None, (), 3, 2, SNAPSHOT)


@pytest.mark.parametrize("unsaved_from", [3, 2, 1, 0])
def test_entries_cannot_be_saved_into_the_part_a_snapshot_covers(new_persistence, unsaved_from):
    persistence = persistence_with(new_persistence, 2, None, 1, 1, 2, 2)
    persistence.save_snapshot(3, 2, SNAPSHOT)
    before = persistence.load()
    with pytest.raises(ValueError):
        persistence.save(2, None, unsaved_from, (LogEntry(2, "x"),))
    assert persistence.load() == before


def test_a_gap_after_the_entries_that_follow_a_snapshot_is_still_refused(new_persistence):
    persistence = persistence_with(new_persistence, 2, None, 1, 1, 2, 2)
    persistence.save_snapshot(3, 2, SNAPSHOT)
    before = persistence.load()
    with pytest.raises(ValueError):
        persistence.save(2, None, 6, (LogEntry(2, "x"),))
    assert persistence.load() == before
    far = new_persistence()
    far.save_snapshot(10, 3, SNAPSHOT)
    with pytest.raises(ValueError):
        far.save(3, None, 12, (LogEntry(3, "x"),))
    far.save(3, None, 11, (LogEntry(3, "x"),))
    assert far.load().entries == (LogEntry(3, "x"),)


def test_a_newer_snapshot_replaces_the_older_one(new_persistence):
    persistence = persistence_with(new_persistence, 2, None, 1, 1, 2, 2, 2)
    persistence.save_snapshot(2, 1, {"version": "old"})
    persistence.save_snapshot(4, 2, {"version": "new"})
    state = persistence.load()
    assert (state.snapshot_index, state.snapshot_term, state.snapshot) == (4, 2, {"version": "new"})
    assert state.entries == entries(1, 1, 2, 2, 2)[4:]


def test_a_snapshot_at_the_same_index_may_be_saved_again(new_persistence):
    persistence = persistence_with(new_persistence, 2, None, 1, 1, 2)
    persistence.save_snapshot(2, 1, {"version": 1})
    persistence.save_snapshot(2, 1, {"version": 2})
    state = persistence.load()
    assert state.snapshot == {"version": 2}
    assert state.entries == entries(1, 1, 2)[2:]


@pytest.mark.parametrize("index", [2, 1, 0])
def test_an_older_snapshot_is_refused_and_changes_nothing(new_persistence, index):
    persistence = persistence_with(new_persistence, 2, None, 1, 1, 2, 2)
    persistence.save_snapshot(3, 2, SNAPSHOT)
    before = persistence.load()
    with pytest.raises(ValueError):
        persistence.save_snapshot(index, 1, {"older": True})
    assert persistence.load() == before


def test_changing_a_snapshot_after_saving_it_does_not_change_what_is_stored(new_persistence):
    persistence = new_persistence()
    given = {"data": {"x": [1, 2]}}
    persistence.save_snapshot(1, 1, given)
    given["data"]["x"].append(3)
    given["extra"] = True
    loaded = persistence.load().snapshot
    assert loaded == {"data": {"x": [1, 2]}}
    loaded["data"]["x"].append(4)
    assert persistence.load().snapshot == {"data": {"x": [1, 2]}}


def test_two_persistences_keep_their_snapshots_apart(new_persistence):
    first, second = new_persistence(), new_persistence()
    first.save_snapshot(5, 2, SNAPSHOT)
    assert second.load() == SavedState(0, None, ())


def test_a_log_that_is_saved_and_compacted_at_random_can_always_be_loaded_back(new_persistence, random_runs):
    for seed in range(random_runs):
        rng = random.Random(f"compaction/{seed}")
        persistence = new_persistence()
        log, current_term, history = Log(), 0, []
        try:
            for _ in range(40):
                choice = rng.random()
                if choice < 0.4:
                    current_term = max(current_term, log.last_term) + rng.randint(0, 1)
                    history.append(f"append(term={current_term})")
                    log.append(LogEntry(current_term, {"op": "set", "key": "k", "value": len(history)}))
                elif choice < 0.5 and log.last_index > log.snapshot_index:
                    index = rng.randint(log.snapshot_index + 1, log.last_index + 1)
                    history.append(f"truncate_from({index})")
                    log.truncate_from(index)
                else:
                    history.append("save")
                    unsaved_from = log.unsaved_from
                    if unsaved_from is None:
                        persistence.save(current_term, None)
                    else:
                        persistence.save(current_term, None, unsaved_from, log.entries_from(unsaved_from))
                    log.mark_saved()
                    if rng.random() < 0.4:
                        index = rng.randint(log.snapshot_index, log.last_index)
                        history.append(f"compact({index})")
                        log.compact(index)
                        persistence.save_snapshot(index, log.snapshot_term, {"upto": index})
                    state = persistence.load()
                    assert state.entries == tuple(log.entries_from(log.snapshot_index + 1))
                    assert (state.snapshot_index, state.snapshot_term) == (
                        log.snapshot_index,
                        log.snapshot_term,
                    )
                    assert state.current_term == current_term
                    if log.snapshot_index:
                        assert state.snapshot == {"upto": log.snapshot_index}
        except (AssertionError, ValueError, IndexError) as error:
            raise AssertionError(f"seed {seed} failed after: {', '.join(history)}: {error!r}") from error


def test_a_snapshot_that_disagrees_with_the_saved_entry_at_its_index_replaces_every_entry(new_persistence):
    persistence = persistence_with(new_persistence, 3, None, 1, 1, 2, 2, 2)
    persistence.save_snapshot(3, 3, SNAPSHOT)
    assert persistence.load() == SavedState(3, None, (), 3, 3, SNAPSHOT)


def test_a_snapshot_that_agrees_with_the_saved_entry_at_its_index_keeps_what_follows(new_persistence):
    persistence = persistence_with(new_persistence, 3, None, 1, 1, 2, 2, 2)
    persistence.save_snapshot(3, 2, SNAPSHOT)
    assert persistence.load() == SavedState(3, None, entries(1, 1, 2, 2, 2)[3:], 3, 2, SNAPSHOT)


def test_entries_can_be_saved_right_after_a_snapshot_that_replaced_the_log(new_persistence):
    persistence = persistence_with(new_persistence, 3, None, 1, 1, 1, 1)
    persistence.save_snapshot(2, 3, SNAPSHOT)
    persistence.save(3, None, 3, entries(3, 3, start=3))
    assert persistence.load() == SavedState(3, None, entries(3, 3, start=3), 2, 3, SNAPSHOT)


def test_a_snapshot_and_a_save_in_one_transaction_are_both_there(new_persistence):
    persistence = persistence_with(new_persistence, 1, "a", 1)
    with persistence.transaction():
        persistence.save_snapshot(10, 5, SNAPSHOT)
        persistence.save(5, None, 11, entries(5, start=11))
    assert persistence.load() == SavedState(5, None, entries(5, start=11), 10, 5, SNAPSHOT)


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_a_transaction_that_fails_leaves_everything_as_it_was(new_persistence, error):
    persistence = persistence_with(new_persistence, 1, "a", 1)
    with pytest.raises(error):
        with persistence.transaction():
            persistence.save_snapshot(10, 5, SNAPSHOT)
            persistence.save(5, None)
            raise error
    assert persistence.load() == SavedState(1, "a", entries(1))


def test_a_save_that_is_refused_undoes_the_snapshot_before_it(new_persistence):
    persistence = persistence_with(new_persistence, 3, "a", 1)
    with pytest.raises(ValueError):
        with persistence.transaction():
            persistence.save_snapshot(10, 5, SNAPSHOT)
            persistence.save(2, None)
    assert persistence.load() == SavedState(3, "a", entries(1))


def test_saves_work_after_a_transaction_whether_it_failed_or_not(new_persistence):
    persistence = persistence_with(new_persistence, 1, "a", 1)
    with pytest.raises(RuntimeError):
        with persistence.transaction():
            persistence.save(4, "b")
            raise RuntimeError
    persistence.save(2, "c")
    with persistence.transaction():
        persistence.save(3, "b")
    persistence.save(3, "b", 2, entries(3, start=2))
    assert persistence.load() == SavedState(3, "b", entries(1, 3))


def test_an_empty_transaction_changes_nothing(new_persistence):
    persistence = persistence_with(new_persistence, 1, "a", 1)
    with persistence.transaction():
        pass
    assert persistence.load() == SavedState(1, "a", entries(1))
