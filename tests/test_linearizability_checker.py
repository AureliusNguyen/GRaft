"""The checker accepts a history only when one machine, doing one operation at a time, could have given the same results."""

import random
import time
from itertools import permutations

import pytest

from graft.linearizability.checker import MAX_STATES, Verdict, check
from graft.linearizability.history import History, Operation

LINEARIZABLE, NOT_LINEARIZABLE, INCONCLUSIVE = Verdict.LINEARIZABLE, Verdict.NOT_LINEARIZABLE, Verdict.INCONCLUSIVE


def write(value, invoked_at, returned_at=None, key="x"):
    result = None if returned_at is None else {"ok": True, "value": value}
    return Operation("c", {"op": "set", "key": key, "value": value}, invoked_at, returned_at, result)


def read(value, invoked_at, returned_at, key="x"):
    return Operation("c", {"op": "get", "key": key}, invoked_at, returned_at, {"ok": True, "value": value})


def delete(value, invoked_at, returned_at, key="x"):
    return Operation("c", {"op": "delete", "key": key}, invoked_at, returned_at, {"ok": True, "value": value})


def unknown(op, invoked_at, key="x"):
    return Operation("c", {"op": op, "key": key}, invoked_at)


ACCEPTED = {
    "nothing_happened": [],
    "a_read_of_a_key_never_written": [read(None, 1, 2)],
    "a_write_then_a_read": [write(1, 1, 2), read(1, 3, 4)],
    "a_read_during_a_write_sees_the_old_value": [write(1, 1, 10), read(None, 2, 3)],
    "a_read_during_a_write_sees_the_new_value": [write(1, 1, 10), read(1, 2, 3)],
    "overlapping_writes_in_the_order_they_started": [write(1, 1, 10), write(2, 2, 9), read(2, 11, 12)],
    "overlapping_writes_in_the_other_order": [write(1, 1, 10), write(2, 2, 9), read(1, 11, 12)],
    "a_write_of_unknown_outcome_that_never_happened": [write(1, 1, 2), write(2, 3), read(1, 4, 5), read(1, 6, 7)],
    "a_write_of_unknown_outcome_that_happened": [write(1, 1, 2), write(2, 3), read(2, 4, 5)],
    "a_write_of_unknown_outcome_that_happened_much_later": [write(1, 1, 2), write(2, 3), read(1, 4, 5), read(1, 6, 7), read(2, 8, 9)],
    "a_delete_of_unknown_outcome_that_happened": [write(1, 1, 2), unknown("delete", 3), read(None, 4, 5)],
    "a_delete_of_unknown_outcome_that_never_happened": [write(1, 1, 2), unknown("delete", 3), read(1, 4, 5)],
    "a_read_of_unknown_outcome": [write(1, 1, 2), unknown("get", 3), read(1, 4, 5)],
    "a_delete_returns_what_it_removed": [write(1, 1, 2), delete(1, 3, 4), read(None, 5, 6)],
    "two_times_that_are_equal_count_as_overlapping": [write(1, 1, 5), read(None, 5, 6)],
    "values_that_are_lists_and_objects": [write([1, {"a": None}], 1, 2), read([1, {"a": None}], 3, 4)],
    "the_operations_come_in_any_order": [read(1, 3, 4), write(1, 1, 2)],
}

REFUSED = {
    "a_read_of_a_value_nobody_wrote": [read(7, 1, 2)],
    "a_stale_read_after_a_write_finished": [write(1, 1, 2), write(2, 3, 4), read(1, 5, 6)],
    "a_lost_write": [write(1, 1, 2), read(None, 3, 4)],
    "a_read_from_the_future": [read(1, 1, 2), write(1, 3, 4)],
    "a_read_before_a_write_of_unknown_outcome_started": [read(1, 1, 2), write(1, 3)],
    "a_value_that_goes_back": [write(1, 1, 2), write(2, 3, 20), read(2, 4, 5), read(1, 6, 7)],
    "a_write_of_unknown_outcome_that_is_undone": [write(1, 1, 2), write(2, 3), read(2, 4, 5), read(1, 6, 7)],
    "a_write_of_unknown_outcome_that_happened_twice": [write(1, 1, 2), write(2, 3), read(2, 4, 5), write(3, 6, 7), read(2, 8, 9)],
    "a_deleted_value_that_comes_back": [write(1, 1, 2), delete(1, 3, 4), read(1, 5, 6)],
    "a_delete_that_returns_another_value": [write(1, 1, 2), delete(2, 3, 4)],
    "two_deletes_that_both_removed_the_value": [write(1, 1, 2), delete(1, 3, 10), delete(1, 4, 9)],
    "true_is_not_one": [write(1, 1, 2), read(True, 3, 4)],
    "a_read_that_failed": [Operation("c", {"op": "get", "key": "x"}, 1, 2, {"ok": False, "error": "not_leader"})],
}


def verdicts(operations):
    return set(check(operations).values())


@pytest.mark.parametrize("operations", ACCEPTED.values(), ids=ACCEPTED)
def test_a_history_one_machine_could_have_given_is_accepted(operations):
    assert verdicts(operations) <= {LINEARIZABLE}


@pytest.mark.parametrize("operations", REFUSED.values(), ids=REFUSED)
def test_a_history_no_single_machine_could_have_given_is_refused(operations):
    assert check(operations) == {"x": NOT_LINEARIZABLE}


def test_every_key_gets_its_own_verdict():
    operations = [
        write(1, 1, 2, "good"),
        write(1, 1, 2, "stale"),
        write(2, 3, 4, "stale"),
        read(1, 5, 6, "good"),
        read(1, 5, 6, "stale"),
        read(5, 7, 8, "made_up"),
    ]
    assert check(operations) == {"good": LINEARIZABLE, "stale": NOT_LINEARIZABLE, "made_up": NOT_LINEARIZABLE}


def test_the_history_is_not_changed_by_checking_it():
    operations = [read(1, 3, 4), write(1, 1, 2)]
    check(operations)
    assert operations == [read(1, 3, 4), write(1, 1, 2)]


def test_an_operation_the_checker_does_not_know_is_an_error():
    with pytest.raises(ValueError):
        check([Operation("c", {"op": "increment", "key": "x"}, 1, 2, {"ok": True, "value": 1})])


def gives_the_same_results(order):
    value = None
    for operation in order:
        command = operation.command
        answer = command["value"] if command["op"] == "set" else value
        if operation.returned_at is not None and operation.result["value"] != answer:
            return False
        value = {"set": command.get("value"), "delete": None, "get": value}[command["op"]]
    return True


def respects_time(order):
    return not any(
        later.returned_at is not None and later.returned_at < earlier.invoked_at
        for position, earlier in enumerate(order)
        for later in order[position + 1 :]
    )


def by_trying_every_order(operations):
    returned = [operation for operation in operations if operation.returned_at is not None]
    open_ended = [operation for operation in operations if operation.returned_at is None]
    for chosen in range(2 ** len(open_ended)):
        happened = returned + [operation for index, operation in enumerate(open_ended) if chosen >> index & 1]
        if any(respects_time(order) and gives_the_same_results(order) for order in permutations(happened)):
            return True
    return False


def random_operation(rng):
    invoked_at = rng.randrange(12)
    op = rng.choice(["set", "get", "get", "delete"])
    command = {"op": op, "key": "x"} | ({"value": rng.randrange(1, 3)} if op == "set" else {})
    if rng.random() < 0.2:
        return Operation("c", command, invoked_at)
    value = command["value"] if op == "set" else rng.choice([None, 1, 2])
    return Operation("c", command, invoked_at, invoked_at + rng.randrange(1, 8), {"ok": True, "value": value})


def test_small_random_histories_get_the_same_verdict_as_trying_every_order():
    rng = random.Random(7)
    expected_verdicts = []
    for _ in range(1500):
        operations = [random_operation(rng) for _ in range(rng.randrange(1, 6))]
        expected = by_trying_every_order(operations)
        assert (verdicts(operations) <= {LINEARIZABLE}) == expected, operations
        expected_verdicts.append(expected)
    assert 300 < sum(expected_verdicts) < 1200


def history_of_one_machine(rng, clients, operations_per_client, keys):
    free_at = {client: rng.random() for client in range(clients)}
    calls = []
    for number in range(clients * operations_per_client):
        client = number % clients
        invoked_at = free_at[client]
        happens_at = invoked_at + rng.random()
        returned_at = happens_at + rng.random()
        free_at[client] = returned_at + 0.01
        op = rng.choice(["set", "get", "get", "delete"])
        command = {"op": op, "key": f"k{rng.randrange(keys)}"} | ({"value": number} if op == "set" else {})
        calls.append((happens_at, client, command, invoked_at, returned_at))
    data = {}
    operations = []
    for _, client, command, invoked_at, returned_at in sorted(calls, key=lambda call: call[0]):
        key = command["key"]
        value = command["value"] if command["op"] == "set" else data.get(key)
        if command["op"] != "get":
            data[key] = command.get("value")
        lost = rng.random() < 0.01
        operations.append(Operation(f"c{client}", command, invoked_at, None if lost else returned_at, None if lost else {"ok": True, "value": value}))
    return operations


@pytest.mark.parametrize("seed", range(5))
def test_a_long_history_of_one_machine_is_accepted_quickly(seed):
    operations = history_of_one_machine(random.Random(seed), clients=5, operations_per_client=600, keys=5)
    started = time.monotonic()
    assert check(operations) == {f"k{number}": LINEARIZABLE for number in range(5)}
    assert time.monotonic() - started < 10


@pytest.mark.parametrize("seed", range(5))
def test_one_stale_read_in_a_long_history_is_found_quickly(seed):
    rng = random.Random(seed)
    operations = history_of_one_machine(rng, clients=5, operations_per_client=200, keys=5)
    last = max(operation.returned_at or operation.invoked_at for operation in operations)
    operations += [write("new", last + 1, last + 2, "k0"), read("old", last + 3, last + 4, "k0")]
    started = time.monotonic()
    assert check(operations) == {"k0": NOT_LINEARIZABLE} | {f"k{number}": LINEARIZABLE for number in range(1, 5)}
    assert time.monotonic() - started < 10


def test_many_operations_at_the_same_time_are_refused_quickly():
    operations = [write(number, number, 100 + number) for number in range(11)] + [read("nobody wrote this", 200, 201)]
    started = time.monotonic()
    assert check(operations) == {"x": NOT_LINEARIZABLE}
    assert time.monotonic() - started < 10


def test_reads_that_never_returned_cost_nothing():
    operations = [write(1, 1, 2)] + [unknown("get", 3 + number) for number in range(200)] + [read(2, 500, 501)]
    assert check(operations, max_states=10) == {"x": NOT_LINEARIZABLE}


def test_a_key_with_nothing_but_reads_that_never_returned_has_no_verdict():
    assert check([unknown("get", 1)]) == {}


def test_a_search_that_is_too_long_is_inconclusive_and_not_a_pass():
    operations = [write(number, number) for number in range(40)] + [read("nobody wrote this", 200, 201)]
    started = time.monotonic()
    assert check(operations, max_states=5000) == {"x": INCONCLUSIVE}
    assert time.monotonic() - started < 5


def test_the_default_limit_ends_a_hopeless_search_in_reasonable_time():
    operations = [write(number, number) for number in range(40)] + [read("nobody wrote this", 200, 201)]
    started = time.monotonic()
    assert verdicts(operations) == {INCONCLUSIVE}
    assert time.monotonic() - started < 60
    assert MAX_STATES >= 100_000


def test_a_search_that_is_too_long_on_one_key_does_not_hide_the_verdict_on_another():
    operations = [write(number, number) for number in range(40)] + [read("nobody wrote this", 200, 201)]
    operations += [read(7, 1, 2, "stale"), read(None, 1, 2, "good")]
    assert check(operations, max_states=1000) == {"x": INCONCLUSIVE, "stale": NOT_LINEARIZABLE, "good": LINEARIZABLE}


def test_a_search_that_fits_the_limit_exactly_is_not_inconclusive():
    assert check([read(7, 1, 2)], max_states=1) == {"x": NOT_LINEARIZABLE}
    assert check([write(1, 1, 2), read(7, 3, 4)], max_states=2) == {"x": NOT_LINEARIZABLE}
    assert check([write(1, 1, 2), read(7, 3, 4)], max_states=1) == {"x": INCONCLUSIVE}


def test_a_stale_read_recorded_right_after_the_write_is_found():
    history = History()
    for command, value in (({"op": "set", "key": "x", "value": 1}, 1), ({"op": "set", "key": "x", "value": 2}, 2), ({"op": "get", "key": "x"}, 1)):
        history.complete(history.invoke("c1", command), {"ok": True, "value": value})
    assert check(history.operations()) == {"x": NOT_LINEARIZABLE}
