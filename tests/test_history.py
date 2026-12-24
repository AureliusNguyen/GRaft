"""A history records when each operation of each client started, when it returned and with what result."""

import threading

import pytest

from graft.linearizability.history import History, Operation

SET_X = {"op": "set", "key": "x", "value": [1]}
DONE = {"ok": True, "value": [1]}


def test_a_new_history_is_empty():
    assert History().operations() == []


def test_an_operation_that_was_only_invoked_has_no_return_time_and_no_result():
    history = History()
    history.invoke("c1", SET_X)
    assert history.operations() == [Operation("c1", SET_X, 1, None, None)]


def test_a_completed_operation_has_both_times_and_its_result():
    history = History()
    history.complete(history.invoke("c1", SET_X), DONE)
    assert history.operations() == [Operation("c1", SET_X, 1, 2, DONE)]


def test_operations_that_overlap_are_completed_each_on_its_own():
    history = History()
    first = history.invoke("c1", SET_X)
    second = history.invoke("c2", {"op": "get", "key": "x"})
    history.complete(second, {"ok": True, "value": None})
    history.complete(first, DONE)
    assert history.operations() == [
        Operation("c1", SET_X, 1, 4, DONE),
        Operation("c2", {"op": "get", "key": "x"}, 2, 3, {"ok": True, "value": None}),
    ]


def test_an_operation_cannot_return_twice():
    history = History()
    operation_id = history.invoke("c1", SET_X)
    history.complete(operation_id, DONE)
    with pytest.raises(ValueError):
        history.complete(operation_id, {"ok": True, "value": 2})
    assert history.operations() == [Operation("c1", SET_X, 1, 2, DONE)]


def test_later_changes_to_a_command_or_a_result_do_not_change_the_history():
    history = History()
    command = {"op": "set", "key": "x", "value": [1]}
    result = {"ok": True, "value": [1]}
    operation_id = history.invoke("c1", command)
    command["value"].append(2)
    history.complete(operation_id, result)
    result["value"].append(2)
    assert history.operations() == [Operation("c1", SET_X, 1, 2, DONE)]


def test_what_is_handed_out_can_be_changed_without_changing_the_history():
    history = History()
    history.complete(history.invoke("c1", SET_X), DONE)
    handed_out = history.operations()
    handed_out[0].command["value"].append(2)
    handed_out[0].result["value"].append(2)
    handed_out.clear()
    assert history.operations() == [Operation("c1", SET_X, 1, 2, DONE)]


def test_every_event_has_its_own_number_in_the_order_it_was_recorded():
    history = History()
    for _ in range(1000):
        history.complete(history.invoke("c1", SET_X), DONE)
    numbers = [number for operation in history.operations() for number in (operation.invoked_at, operation.returned_at)]
    assert numbers == list(range(1, 2001))


def test_many_clients_can_record_at_the_same_time():
    history = History()

    def work(client_id):
        for number in range(300):
            command = {"op": "set", "key": client_id, "value": number}
            history.complete(history.invoke(client_id, command), {"ok": True, "value": number})

    threads = [threading.Thread(target=work, args=(f"c{number}",)) for number in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    operations = history.operations()
    assert len(operations) == 2400
    assert all(operation.command["key"] == operation.client_id for operation in operations)
    assert all(operation.result["value"] == operation.command["value"] for operation in operations)
    numbers = [number for operation in operations for number in (operation.invoked_at, operation.returned_at)]
    assert sorted(numbers) == list(range(1, 4801))
