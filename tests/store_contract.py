"""What every store must do: apply each committed command exactly once, in log order."""

import random

import pytest

from graft.store.base import DEDUP_WINDOW, Store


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


def with_id(command, request_id):
    return {**command, "request_id": request_id}


def test_the_default_window_for_recognizing_repeats_is_large_but_bounded():
    assert 1_000 <= DEDUP_WINDOW <= 10_000_000


def test_a_command_with_a_request_id_is_executed_like_any_other(new_store):
    store = new_store()
    assert store.apply(1, with_id(set_command("x", "1"), "r1")) == {"ok": True, "value": "1"}
    assert store.apply(2, with_id(get_command("x"), "r2")) == {"ok": True, "value": "1"}
    assert store.apply(3, with_id(delete_command("x"), "r3")) == {"ok": True, "value": "1"}
    assert store.snapshot() == {}
    assert store.last_applied == 3


def test_a_repeated_request_is_answered_as_the_first_time_and_not_executed_again(new_store):
    store = new_store()
    first = store.apply(1, with_id(set_command("x", "mine"), "r1"))
    store.apply(2, set_command("x", "someone else"))
    again = store.apply(3, with_id(set_command("x", "mine"), "r1"))
    assert again == first == {"ok": True, "value": "mine"}
    assert store.snapshot() == {"x": "someone else"}


def test_a_repeated_request_still_counts_as_applied(new_store):
    store = new_store()
    store.apply(1, with_id(set_command("x", "1"), "r1"))
    store.apply(2, with_id(set_command("x", "1"), "r1"))
    assert store.last_applied == 2
    with pytest.raises(ValueError):
        store.apply(4, set_command("y", "2"))


def test_a_repeated_delete_returns_the_value_it_removed_the_first_time(new_store):
    store = new_store()
    store.apply(1, set_command("x", "old"))
    assert store.apply(2, with_id(delete_command("x"), "r1")) == {"ok": True, "value": "old"}
    store.apply(3, set_command("x", "new"))
    assert store.apply(4, with_id(delete_command("x"), "r1")) == {"ok": True, "value": "old"}
    assert store.snapshot() == {"x": "new"}


def test_a_repeated_read_returns_what_it_saw_the_first_time(new_store):
    store = new_store()
    store.apply(1, set_command("x", "then"))
    store.apply(2, with_id(get_command("x"), "r1"))
    store.apply(3, set_command("x", "now"))
    assert store.apply(4, with_id(get_command("x"), "r1")) == {"ok": True, "value": "then"}
    assert store.apply(5, get_command("x")) == {"ok": True, "value": "now"}


def test_a_request_id_is_remembered_whatever_command_comes_with_it_later(new_store):
    store = new_store()
    store.apply(1, with_id(set_command("x", "1"), "r1"))
    assert store.apply(2, with_id(set_command("y", "different"), "r1")) == {"ok": True, "value": "1"}
    assert store.apply(3, with_id(delete_command("x"), "r1")) == {"ok": True, "value": "1"}
    assert store.snapshot() == {"x": "1"}


def test_a_request_that_failed_is_answered_with_the_same_error_again(new_store):
    store = new_store()
    first = store.apply(1, with_id({"op": "explode", "key": "x"}, "r1"))
    assert first["ok"] is False
    assert store.apply(2, with_id(set_command("x", "now valid"), "r1")) == first
    assert store.snapshot() == {}


def test_different_request_ids_do_not_affect_each_other(new_store):
    store = new_store()
    for index, request_id in enumerate(["a", "b", "A", "a ", "ab"], start=1):
        assert store.apply(index, with_id(set_command("x", request_id), request_id)) == {
            "ok": True,
            "value": request_id,
        }
    assert store.snapshot() == {"x": "ab"}


def test_commands_without_a_request_id_are_never_treated_as_repeats(new_store):
    store = new_store()
    for index in range(1, 6):
        store.apply(index, set_command("x", index))
        assert store.snapshot() == {"x": index}


@pytest.mark.parametrize("bad_id", ["", None, 7, 2.5, True, ["r1"], {"id": "r1"}])
def test_a_request_id_that_is_not_a_filled_string_is_an_error_and_nothing_is_executed(new_store, bad_id):
    store = new_store()
    store.apply(1, set_command("x", "kept"))
    result = store.apply(2, with_id(set_command("x", "changed"), bad_id))
    assert result["ok"] is False and isinstance(result["error"], str)
    assert store.snapshot() == {"x": "kept"}
    assert store.last_applied == 2
    assert store.apply(3, with_id(set_command("x", "changed"), bad_id))["ok"] is False
    assert store.snapshot() == {"x": "kept"}


def test_changing_an_answer_does_not_change_what_is_remembered(new_store):
    store = new_store()
    first = store.apply(1, with_id(set_command("x", {"list": [1, 2]}), "r1"))
    first["value"]["list"].append(3)
    first["ok"] = "tampered"
    again = store.apply(2, with_id(set_command("x", "other"), "r1"))
    assert again == {"ok": True, "value": {"list": [1, 2]}}
    again["value"]["list"].append(4)
    assert store.apply(3, with_id(set_command("x", "other"), "r1")) == {"ok": True, "value": {"list": [1, 2]}}


def test_two_stores_remember_their_requests_separately(new_store):
    first, second = new_store(), new_store()
    first.apply(1, with_id(set_command("x", "first"), "r1"))
    assert second.apply(1, with_id(set_command("x", "second"), "r1")) == {"ok": True, "value": "second"}
    assert second.snapshot() == {"x": "second"}


def test_a_request_is_still_recognized_exactly_as_many_entries_later_as_the_memory_is_long(new_store):
    store = new_store(dedup_window=3)
    store.apply(1, with_id(set_command("x", "first"), "r1"))
    store.apply(2, set_command("x", "other"))
    store.apply(3, None)
    assert store.apply(4, with_id(set_command("x", "first"), "r1")) == {"ok": True, "value": "first"}
    assert store.snapshot() == {"x": "other"}


def test_a_request_is_forgotten_one_entry_after_that_and_then_executed_again(new_store):
    store = new_store(dedup_window=3)
    store.apply(1, with_id(set_command("x", "first"), "r1"))
    store.apply(2, set_command("x", "other"))
    store.apply(3, None)
    store.apply(4, None)
    assert store.apply(5, with_id(set_command("x", "again"), "r1")) == {"ok": True, "value": "again"}
    assert store.snapshot() == {"x": "again"}


def test_being_recognized_does_not_make_a_request_remembered_for_longer(new_store):
    store = new_store(dedup_window=3)
    store.apply(1, with_id(set_command("x", "first"), "r1"))
    assert store.apply(2, with_id(set_command("x", "repeat"), "r1")) == {"ok": True, "value": "first"}
    assert store.apply(3, with_id(set_command("x", "repeat"), "r1")) == {"ok": True, "value": "first"}
    assert store.apply(4, with_id(set_command("x", "repeat"), "r1")) == {"ok": True, "value": "first"}
    assert store.apply(5, with_id(set_command("x", "executed"), "r1")) == {"ok": True, "value": "executed"}
    assert store.snapshot() == {"x": "executed"}


def test_a_request_executed_again_after_being_forgotten_is_remembered_from_then_on(new_store):
    store = new_store(dedup_window=2)
    store.apply(1, with_id(set_command("x", "first"), "r1"))
    store.apply(2, None)
    store.apply(3, None)
    assert store.apply(4, with_id(set_command("x", "second"), "r1")) == {"ok": True, "value": "second"}
    store.apply(5, set_command("x", "other"))
    assert store.apply(6, with_id(set_command("x", "third"), "r1")) == {"ok": True, "value": "second"}
    assert store.apply(7, with_id(set_command("x", "third"), "r1")) == {"ok": True, "value": "third"}


def test_only_old_requests_are_forgotten(new_store):
    store = new_store(dedup_window=3)
    store.apply(1, with_id(set_command("a", 1), "old"))
    store.apply(2, None)
    store.apply(3, with_id(set_command("b", 3), "young"))
    store.apply(4, None)
    store.apply(5, with_id(set_command("a", "executed"), "old"))
    assert store.apply(6, with_id(set_command("b", "ignored"), "young")) == {"ok": True, "value": 3}
    assert store.snapshot() == {"a": "executed", "b": 3}


def test_with_no_memory_every_request_is_executed(new_store):
    store = new_store(dedup_window=0)
    store.apply(1, with_id(set_command("x", "first"), "r1"))
    assert store.apply(2, with_id(set_command("x", "second"), "r1")) == {"ok": True, "value": "second"}
    assert store.snapshot() == {"x": "second"}


def run_with_requests(store, model, remembered, memory, rng, index):
    request_id = rng.choice([None, None, "r1", "r2", "r3", "r4", "r5"])
    key = rng.choice(["x", "y"])
    command = rng.choice([set_command(key, rng.randint(0, 99)), delete_command(key), get_command(key)])
    if request_id is not None:
        command = with_id(command, request_id)
    known = remembered.get(request_id)
    if request_id is not None and known is not None and index - known[0] <= memory:
        expected = known[1]
    else:
        if command["op"] == "set":
            model[key] = command["value"]
            expected = {"ok": True, "value": command["value"]}
        elif command["op"] == "delete":
            expected = {"ok": True, "value": model.pop(key, None)}
        else:
            expected = {"ok": True, "value": model.get(key)}
        if request_id is not None:
            remembered[request_id] = (index, expected)
    assert store.apply(index, command) == expected, f"index {index}: {command}"
    assert store.snapshot() == model, f"index {index}: {command}"


@pytest.mark.parametrize("memory", [0, 1, 2, 5, 1000])
def test_random_requests_match_a_model_that_forgets_after_the_same_distance(new_store, random_runs, memory):
    for seed in range(max(random_runs // 5, 2)):
        rng = random.Random(f"{seed}/{memory}")
        store, model, remembered = new_store(dedup_window=memory), {}, {}
        try:
            for index in range(1, 80):
                run_with_requests(store, model, remembered, memory, rng, index)
        except AssertionError as error:
            raise AssertionError(f"seed {seed}, memory {memory}: {error}") from error


def test_a_query_returns_the_value_of_a_key(new_store):
    store = store_with(new_store, set_command("x", {"nested": [1, 2]}), set_command("y", 5))
    assert store.query(get_command("x")) == {"ok": True, "value": {"nested": [1, 2]}}
    assert store.query(get_command("y")) == {"ok": True, "value": 5}


def test_a_query_for_a_missing_or_deleted_key_returns_none(new_store):
    store = store_with(new_store, set_command("x", "1"), delete_command("x"))
    assert store.query(get_command("x")) == {"ok": True, "value": None}
    assert store.query(get_command("never set")) == {"ok": True, "value": None}
    assert new_store().query(get_command("x")) == {"ok": True, "value": None}


def test_a_query_sees_the_newest_applied_value(new_store):
    store = new_store()
    for index in range(1, 6):
        store.apply(index, set_command("x", index))
        assert store.query(get_command("x")) == {"ok": True, "value": index}


def test_a_query_does_not_count_as_applied_and_changes_nothing(new_store):
    store = store_with(new_store, set_command("x", "1"))
    for _ in range(5):
        store.query(get_command("x"))
        store.query(get_command("y"))
    assert store.last_applied == 1
    assert store.snapshot() == {"x": "1"}
    assert store.apply(2, set_command("y", "2")) == {"ok": True, "value": "2"}


@pytest.mark.parametrize(
    "not_a_read",
    [
        {"op": "set", "key": "x", "value": "changed"},
        {"op": "delete", "key": "x"},
        {"op": "explode", "key": "x"},
        {"key": "x"},
        {"op": "get"},
        {"op": "get", "key": 7},
        {"op": "get", "key": None},
        {},
        None,
        "get x",
        ["get", "x"],
        7,
    ],
)
def test_a_query_that_is_not_a_read_of_one_key_is_an_error_and_changes_nothing(new_store, not_a_read):
    store = store_with(new_store, set_command("x", "kept"))
    result = store.query(not_a_read)
    assert result["ok"] is False and isinstance(result["error"], str)
    assert store.snapshot() == {"x": "kept"}
    assert store.last_applied == 1


def test_a_query_takes_no_notice_of_a_request_id(new_store):
    store = new_store()
    store.apply(1, with_id(set_command("x", "first"), "r1"))
    assert store.query(with_id(get_command("x"), "r1")) == {"ok": True, "value": "first"}
    store.apply(2, set_command("x", "second"))
    assert store.query(with_id(get_command("x"), "r1")) == {"ok": True, "value": "second"}
    assert store.query(with_id(get_command("x"), "")) == {"ok": True, "value": "second"}
    assert store.apply(3, with_id(set_command("x", "ignored"), "r1")) == {"ok": True, "value": "first"}


def test_a_query_is_not_remembered_as_a_request(new_store):
    store = new_store()
    store.query(with_id(get_command("x"), "r1"))
    assert store.apply(1, with_id(set_command("x", "written"), "r1")) == {"ok": True, "value": "written"}
    assert store.snapshot() == {"x": "written"}


def test_changing_the_answer_to_a_query_does_not_change_the_store(new_store):
    store = store_with(new_store, set_command("x", {"list": [1, 2]}))
    answer = store.query(get_command("x"))
    answer["value"]["list"].append(3)
    answer["ok"] = "tampered"
    assert store.query(get_command("x")) == {"ok": True, "value": {"list": [1, 2]}}
    assert store.snapshot() == {"x": {"list": [1, 2]}}


def test_queries_agree_with_the_snapshot_through_random_commands(new_store, random_runs):
    for seed in range(max(random_runs // 4, 2)):
        rng = random.Random(seed)
        store = new_store()
        for index in range(1, 40):
            key = rng.choice(["x", "y", "z"])
            command = rng.choice([set_command(key, rng.randint(0, 99)), delete_command(key), get_command(key)])
            store.apply(index, command)
            for asked in ("x", "y", "z"):
                assert store.query(get_command(asked)) == {"ok": True, "value": store.snapshot().get(asked)}
            assert store.last_applied == index


def busy_store(new_store, **options):
    store = new_store(**options)
    commands = [
        with_id(set_command("x", {"nested": [1, 2]}), "r1"),
        set_command("y", "kept"),
        with_id(delete_command("y"), "r2"),
        set_command("z", 5),
        None,
        with_id({"op": "explode", "key": "x"}, "r3"),
    ]
    for index, command in enumerate(commands, start=1):
        store.apply(index, command)
    return store


def test_a_snapshot_is_plain_data_that_survives_being_written_as_json(new_store):
    import json

    snapshot = busy_store(new_store).take_snapshot()
    assert json.loads(json.dumps(snapshot)) == snapshot


def test_a_store_filled_from_a_snapshot_holds_the_same_data_and_applied_index(new_store):
    original = busy_store(new_store)
    copy = new_store()
    assert copy.install_snapshot(original.take_snapshot()) is None
    assert copy.snapshot() == original.snapshot() == {"x": {"nested": [1, 2]}, "z": 5}
    assert copy.last_applied == original.last_applied == 6


def test_a_snapshot_still_works_after_a_trip_through_json(new_store):
    import json

    original = busy_store(new_store)
    copy = new_store()
    copy.install_snapshot(json.loads(json.dumps(original.take_snapshot())))
    assert copy.snapshot() == original.snapshot()
    assert copy.last_applied == 6
    assert copy.apply(7, with_id(set_command("x", "again"), "r1")) == {"ok": True, "value": {"nested": [1, 2]}}


def test_a_store_filled_from_a_snapshot_continues_at_the_next_index(new_store):
    copy = new_store()
    copy.install_snapshot(busy_store(new_store).take_snapshot())
    assert copy.apply(6, set_command("x", "replayed")) is None
    with pytest.raises(ValueError):
        copy.apply(8, set_command("x", "gap"))
    assert copy.apply(7, set_command("w", "next")) == {"ok": True, "value": "next"}
    assert copy.last_applied == 7


def test_a_store_filled_from_a_snapshot_still_recognizes_repeated_requests(new_store):
    copy = new_store()
    copy.install_snapshot(busy_store(new_store).take_snapshot())
    assert copy.apply(7, with_id(set_command("x", "again"), "r1")) == {"ok": True, "value": {"nested": [1, 2]}}
    assert copy.apply(8, with_id(set_command("y", "again"), "r2")) == {"ok": True, "value": "kept"}
    assert copy.apply(9, with_id(set_command("x", "again"), "r3"))["ok"] is False
    assert copy.snapshot() == {"x": {"nested": [1, 2]}, "z": 5}


def test_a_store_filled_from_a_snapshot_forgets_requests_at_the_same_entry_as_the_original(new_store):
    original = busy_store(new_store, dedup_window=8)
    copy = new_store(dedup_window=8)
    copy.install_snapshot(original.take_snapshot())
    for store in (original, copy):
        for index in range(7, 9):
            store.apply(index, None)
        assert store.apply(9, with_id(set_command("x", "repeat"), "r1")) == {"ok": True, "value": {"nested": [1, 2]}}
        assert store.apply(10, with_id(set_command("x", "executed"), "r1")) == {"ok": True, "value": "executed"}
    assert copy.snapshot() == original.snapshot()


def test_installing_a_snapshot_replaces_everything_the_store_held(new_store):
    target = new_store()
    target.apply(1, with_id(set_command("old", "data"), "old-request"))
    target.apply(2, set_command("x", "old"))
    target.install_snapshot(busy_store(new_store).take_snapshot())
    assert target.snapshot() == {"x": {"nested": [1, 2]}, "z": 5}
    assert target.last_applied == 6
    assert target.apply(7, with_id(set_command("old", "new"), "old-request")) == {"ok": True, "value": "new"}


def test_a_snapshot_of_an_empty_store_makes_a_store_empty(new_store):
    target = busy_store(new_store)
    target.install_snapshot(new_store().take_snapshot())
    assert target.snapshot() == {}
    assert target.last_applied == 0
    assert target.apply(1, with_id(set_command("x", "fresh"), "r1")) == {"ok": True, "value": "fresh"}


def test_taking_a_snapshot_changes_nothing(new_store):
    store = busy_store(new_store)
    before = (store.snapshot(), store.last_applied)
    first = store.take_snapshot()
    second = store.take_snapshot()
    assert first == second
    assert (store.snapshot(), store.last_applied) == before
    assert store.apply(7, set_command("w", 1)) == {"ok": True, "value": 1}


def test_a_snapshot_does_not_follow_later_changes_of_the_store(new_store):
    store = busy_store(new_store)
    snapshot = store.take_snapshot()
    store.apply(7, set_command("x", "changed"))
    store.apply(8, with_id(set_command("new", 1), "r9"))
    copy = new_store()
    copy.install_snapshot(snapshot)
    assert copy.snapshot() == {"x": {"nested": [1, 2]}, "z": 5}
    assert copy.last_applied == 6
    assert copy.apply(7, with_id(set_command("new", 2), "r9")) == {"ok": True, "value": 2}


def test_changing_a_snapshot_after_installing_it_does_not_change_the_store(new_store):
    import copy as copying

    snapshot = busy_store(new_store).take_snapshot()
    pristine = copying.deepcopy(snapshot)
    target = new_store()
    target.install_snapshot(snapshot)

    def scramble(value):
        if isinstance(value, dict):
            for key in list(value):
                scramble(value[key])
            value["tampered"] = True
        elif isinstance(value, list):
            for item in value:
                scramble(item)
            value.append("tampered")

    scramble(snapshot)
    check = new_store()
    check.install_snapshot(pristine)
    assert target.snapshot() == check.snapshot() == {"x": {"nested": [1, 2]}, "z": 5}
    assert target.apply(7, with_id(set_command("x", "again"), "r1")) == {"ok": True, "value": {"nested": [1, 2]}}


def test_two_stores_built_by_the_same_commands_take_equal_snapshots(new_store, random_runs):
    for seed in range(max(random_runs // 10, 2)):
        rng = random.Random(seed)
        first, second = new_store(dedup_window=7), new_store(dedup_window=7)
        for index in range(1, 40):
            key = rng.choice(["x", "y", "z"])
            command = rng.choice([set_command(key, rng.randint(0, 99)), delete_command(key), get_command(key), None])
            if command is not None and rng.random() < 0.5:
                command = with_id(command, rng.choice(["r1", "r2", "r3"]))
            first.apply(index, command)
            second.apply(index, command)
            if index % 7 == 0:
                fresh = new_store(dedup_window=7)
                fresh.install_snapshot(first.take_snapshot())
                first = fresh
        assert first.take_snapshot() == second.take_snapshot(), f"seed {seed}"
        assert first.snapshot() == second.snapshot()


def test_changing_a_result_does_not_change_what_is_stored(new_store):
    store = new_store()
    written = store.apply(1, set_command("x", {"list": [1, 2]}))
    written["value"]["list"].append(3)
    read = store.apply(2, get_command("x"))
    read["value"]["list"].append(4)
    asked = store.query(get_command("x"))
    asked["value"]["list"].append(5)
    assert store.snapshot() == {"x": {"list": [1, 2]}}
    removed = store.apply(3, delete_command("x"))
    assert removed == {"ok": True, "value": {"list": [1, 2]}}


def test_changing_a_command_after_it_was_applied_does_not_change_what_is_stored(new_store):
    store = new_store()
    command = set_command("x", {"list": [1, 2]})
    store.apply(1, command)
    command["value"]["list"].append(3)
    assert store.snapshot() == {"x": {"list": [1, 2]}}
    assert store.query(get_command("x")) == {"ok": True, "value": {"list": [1, 2]}}


def test_changing_the_data_snapshot_does_not_change_what_is_stored(new_store):
    store = store_with(new_store, set_command("x", {"list": [1, 2]}))
    store.snapshot()["x"]["list"].append(3)
    store.snapshot()["y"] = 1
    assert store.snapshot() == {"x": {"list": [1, 2]}}


def test_the_result_of_a_request_is_kept_after_it_was_applied(new_store):
    store = new_store()
    assert store.result_of("r1") is None
    store.apply(1, {**set_command("x", 1), "request_id": "r1"})
    store.apply(2, {**set_command("x", 2), "request_id": "r2"})
    assert store.result_of("r1") == {"ok": True, "value": 1}
    assert store.result_of("r2") == {"ok": True, "value": 2}
    assert store.result_of("r3") is None
    assert (store.last_applied, store.snapshot()) == (2, {"x": 2})


def test_changing_the_result_of_a_request_does_not_change_what_is_kept(new_store):
    store = new_store()
    store.apply(1, {**set_command("x", {"list": [1]}), "request_id": "r1"})
    store.result_of("r1")["value"]["list"].append(2)
    assert store.result_of("r1") == {"ok": True, "value": {"list": [1]}}


def test_several_commands_under_one_index_run_in_order_and_each_gets_its_result(new_store):
    store = new_store()
    results = store.apply_all(1, [{"op": "set", "key": "x", "value": 1}, {"op": "get", "key": "x"}, {"op": "delete", "key": "x"}, {"op": "get", "key": "x"}])
    assert [result["value"] for result in results] == [1, 1, 1, None]
    assert store.last_applied == 1


def test_no_commands_still_take_an_index(new_store):
    store = new_store()
    assert store.apply_all(1, []) == []
    assert store.last_applied == 1
    assert store.apply_all(1, [{"op": "set", "key": "x", "value": 1}]) is None
    assert store.snapshot() == {}


def test_one_of_several_commands_that_was_seen_before_is_not_run_again(new_store):
    store = new_store()
    once = {"op": "set", "key": "x", "value": 1, "request_id": "r1"}
    store.apply_all(1, [once, {"op": "set", "key": "x", "value": 2}, once])
    assert store.snapshot() == {"x": 2}
