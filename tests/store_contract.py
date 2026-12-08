"""What every store must do: apply each committed command exactly once, in log order."""

import random

import pytest

from graft.store.base import Store


def set_command(key, value):
    return {"op": "set", "key": key, "value": value}


def get_command(key):
    return {"op": "get", "key": key}


def delete_command(key):
    return {"op": "delete", "key": key}


def store_with(new_store, *commands):
    store = new_store()
    for index, command in enumerate(commands, start=1):
        store.apply(index, command)
    return store


def test_it_is_a_store(new_store):
    assert isinstance(new_store(), Store)


def test_a_new_store_is_empty_and_has_applied_nothing(new_store):
    store = new_store()
    assert store.last_applied == 0
    assert store.snapshot() == {}


def test_two_stores_do_not_share_data(new_store):
    first, second = new_store(), new_store()
    first.apply(1, set_command("x", "1"))
    assert second.snapshot() == {}
    assert second.last_applied == 0


def test_set_stores_a_value_and_returns_it(new_store):
    store = new_store()
    assert store.apply(1, set_command("x", "1")) == {"ok": True, "value": "1"}
    assert store.snapshot() == {"x": "1"}


def test_set_overwrites_an_existing_value(new_store):
    store = store_with(new_store, set_command("x", "1"), set_command("x", "2"))
    assert store.snapshot() == {"x": "2"}


def test_get_returns_the_stored_value_and_changes_nothing(new_store):
    store = store_with(new_store, set_command("x", "1"))
    assert store.apply(2, get_command("x")) == {"ok": True, "value": "1"}
    assert store.snapshot() == {"x": "1"}


def test_get_of_a_missing_key_returns_none(new_store):
    assert new_store().apply(1, get_command("nope")) == {"ok": True, "value": None}


def test_delete_removes_a_key_and_returns_its_value(new_store):
    store = store_with(new_store, set_command("x", "1"), set_command("y", "2"))
    assert store.apply(3, delete_command("x")) == {"ok": True, "value": "1"}
    assert store.snapshot() == {"y": "2"}


def test_delete_of_a_missing_key_changes_nothing(new_store):
    store = store_with(new_store, set_command("y", "2"))
    assert store.apply(2, delete_command("x")) == {"ok": True, "value": None}
    assert store.snapshot() == {"y": "2"}


def test_a_deleted_key_reads_as_missing(new_store):
    store = store_with(new_store, set_command("x", "1"), delete_command("x"))
    assert store.apply(3, get_command("x")) == {"ok": True, "value": None}


@pytest.mark.parametrize("value", ["text", "", 7, 0, 2.5, True, False, None, [1, 2], {"nested": {"a": 1}}])
def test_a_value_can_be_any_json_value(new_store, value):
    store = new_store()
    assert store.apply(1, set_command("x", value)) == {"ok": True, "value": value}
    assert store.apply(2, get_command("x")) == {"ok": True, "value": value}


def test_last_applied_follows_every_command(new_store):
    store = new_store()
    for index, command in enumerate(
        [set_command("x", "1"), get_command("x"), delete_command("x"), get_command("x")], start=1
    ):
        store.apply(index, command)
        assert store.last_applied == index


def test_an_empty_command_does_nothing_but_counts_as_applied(new_store):
    store = store_with(new_store, set_command("x", "1"))
    assert store.apply(2, None) == {"ok": True, "value": None}
    assert store.last_applied == 2
    assert store.snapshot() == {"x": "1"}


def test_a_command_that_was_already_applied_is_not_applied_again(new_store):
    store = store_with(new_store, set_command("x", "1"), set_command("x", "2"))
    assert store.apply(1, set_command("x", "old")) is None
    assert store.apply(2, delete_command("x")) is None
    assert store.snapshot() == {"x": "2"}
    assert store.last_applied == 2


@pytest.mark.parametrize("index", [0, -1])
def test_an_index_before_the_log_is_not_applied(new_store, index):
    store = new_store()
    assert store.apply(index, set_command("x", "1")) is None
    assert store.snapshot() == {}
    assert store.last_applied == 0


@pytest.mark.parametrize("index", [2, 3, 10])
def test_skipping_an_index_is_refused(new_store, index):
    store = new_store()
    with pytest.raises(ValueError):
        store.apply(index, set_command("x", "1"))
    assert store.snapshot() == {}
    assert store.last_applied == 0


def test_skipping_ahead_later_in_the_log_is_refused_too(new_store):
    store = store_with(new_store, set_command("x", "1"), set_command("y", "2"))
    with pytest.raises(ValueError):
        store.apply(4, set_command("z", "3"))
    assert store.snapshot() == {"x": "1", "y": "2"}
    assert store.last_applied == 2


@pytest.mark.parametrize(
    "bad_command",
    [
        "set x 1",
        7,
        ["set", "x", "1"],
        {},
        {"op": "set"},
        {"op": "set", "key": "x"},
        {"op": "get"},
        {"op": "delete"},
        {"key": "x", "value": "1"},
        {"op": "explode", "key": "x"},
        {"op": "SET", "key": "x", "value": "1"},
        {"op": None, "key": "x"},
        {"op": "set", "key": 5, "value": "1"},
        {"op": "get", "key": None},
        {"op": "delete", "key": ["x"]},
    ],
)
def test_a_malformed_command_reports_an_error_and_changes_no_data(new_store, bad_command):
    store = store_with(new_store, set_command("x", "1"))
    result = store.apply(2, bad_command)
    assert result["ok"] is False
    assert isinstance(result["error"], str) and result["error"]
    assert store.snapshot() == {"x": "1"}


def test_a_malformed_command_still_counts_as_applied(new_store):
    store = new_store()
    store.apply(1, {"op": "explode"})
    assert store.last_applied == 1
    assert store.apply(2, set_command("x", "1")) == {"ok": True, "value": "1"}


def test_changing_a_snapshot_does_not_change_the_store(new_store):
    store = store_with(new_store, set_command("x", "1"))
    snapshot = store.snapshot()
    snapshot["x"] = "changed"
    snapshot["y"] = "added"
    assert store.snapshot() == {"x": "1"}


def test_a_snapshot_does_not_follow_later_commands(new_store):
    store = store_with(new_store, set_command("x", "1"))
    snapshot = store.snapshot()
    store.apply(2, set_command("x", "2"))
    assert snapshot == {"x": "1"}


def random_command(rng):
    key = rng.choice(["a", "b", "c", "d"])
    kind = rng.random()
    if kind < 0.5:
        return set_command(key, rng.randint(0, 99))
    if kind < 0.75:
        return get_command(key)
    if kind < 0.9:
        return delete_command(key)
    return rng.choice([None, {"op": "explode"}, "garbage"])


def expected_result(model, command):
    if command is None:
        return {"ok": True, "value": None}
    if not isinstance(command, dict) or command.get("op") not in ("set", "get", "delete"):
        return None
    key = command["key"]
    if command["op"] == "set":
        model[key] = command["value"]
        return {"ok": True, "value": command["value"]}
    if command["op"] == "get":
        return {"ok": True, "value": model.get(key)}
    return {"ok": True, "value": model.pop(key, None)}


def test_random_commands_match_a_plain_dictionary(new_store, random_runs):
    for seed in range(random_runs):
        rng = random.Random(seed)
        store, model = new_store(), {}
        for index in range(1, 41):
            command = random_command(rng)
            expected = expected_result(model, command)
            result = store.apply(index, command)
            if expected is None:
                assert result["ok"] is False, f"seed {seed}, index {index}"
            else:
                assert result == expected, f"seed {seed}, index {index}"
            assert store.snapshot() == model, f"seed {seed}, index {index}"
            assert store.last_applied == index


def test_two_stores_given_the_same_commands_end_up_identical(new_store, random_runs):
    for seed in range(random_runs // 2):
        rng = random.Random(seed)
        commands = [random_command(rng) for _ in range(40)]
        first, second = new_store(), new_store()
        results = [
            (first.apply(index, command), second.apply(index, command))
            for index, command in enumerate(commands, start=1)
        ]
        assert all(one == other for one, other in results), f"seed {seed}"
        assert first.snapshot() == second.snapshot(), f"seed {seed}"
