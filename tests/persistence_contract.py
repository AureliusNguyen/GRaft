"""What every persistence must do: keep a node's term, vote and log entries, and refuse a save that would break them."""

import random

import pytest

from graft.log import Log, LogEntry
from graft.persistence.base import Persistence, SavedState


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
