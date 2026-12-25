"""Several clients read and write at once, and the record they leave behind tells a correct store from a broken one."""

import time

import pytest

from graft.fault_injection.workload import Workload
from graft.linearizability.checker import Verdict, check
from tests.fake_nodes import FakeNode, OneMachine


def run_for(seconds, answers, **settings):
    nodes = [FakeNode(answer) for answer in answers]
    try:
        workload = Workload([node.address for node in nodes], **settings)
        workload.start()
        time.sleep(seconds)
        workload.stop()
    finally:
        for node in nodes:
            node.close()
    return workload, nodes


def slowly(answer):
    def respond(*request):
        time.sleep(0.01)
        return answer(*request)

    return respond


@pytest.fixture(scope="module")
def correct_run():
    return run_for(1.5, [slowly(OneMachine().answer)], client_count=3, keys=("p", "q"))


def test_a_correct_store_passes(correct_run):
    workload, _ = correct_run
    assert check(workload.history.operations()) == {"p": Verdict.LINEARIZABLE, "q": Verdict.LINEARIZABLE}


def test_every_client_takes_part_with_every_kind_of_operation(correct_run):
    operations = correct_run[0].history.operations()
    assert len({operation.client_id for operation in operations}) == 3
    assert {operation.command["op"] for operation in operations} == {"get", "set", "delete"}


def test_every_written_value_is_different(correct_run):
    values = [o.command["value"] for o in correct_run[0].history.operations() if o.command["op"] == "set"]
    assert len(values) > 10
    assert len(set(values)) == len(values)


def test_clients_work_at_the_same_time(correct_run):
    operations = correct_run[0].history.operations()
    assert any(
        later.invoked_at < earlier.returned_at for earlier, later in zip(operations, operations[1:])
    )


def test_one_client_does_one_operation_at_a_time(correct_run):
    operations = correct_run[0].history.operations()
    for client_id in {operation.client_id for operation in operations}:
        own = [operation for operation in operations if operation.client_id == client_id]
        assert all(earlier.returned_at < later.invoked_at for earlier, later in zip(own, own[1:]))


def test_nothing_is_recorded_after_stop():
    workload, _ = run_for(0.2, [slowly(OneMachine().answer)])
    count = len(workload.history.operations())
    time.sleep(0.2)
    operations = workload.history.operations()
    assert len(operations) == count
    assert all(operation.returned_at is not None for operation in operations)


def test_each_node_is_the_first_choice_of_some_client():
    store = OneMachine()
    _, nodes = run_for(0.3, [slowly(store.answer)] * 3, client_count=3)
    assert all(node.requests for node in nodes)


def test_a_node_that_answers_from_old_data_is_found():
    workload, _ = run_for(1.0, [slowly(OneMachine().answer), slowly(OneMachine().answer)], client_count=2, keys=("x",))
    assert check(workload.history.operations()) == {"x": Verdict.NOT_LINEARIZABLE}


def test_the_same_seed_gives_the_same_commands():
    def commands(seed):
        workload, _ = run_for(0.3, [OneMachine().answer], client_count=1, seed=seed)
        return [operation.command for operation in workload.history.operations()][:15]

    assert commands(1) == commands(1)
    assert commands(1) != commands(2)


def test_the_longest_silence_is_the_longest_time_without_an_answer():
    store = OneMachine()
    started = time.monotonic()

    def respond(*request):
        if 0.3 < time.monotonic() - started < 1.0:
            return 503, {"ok": False}
        return slowly(store.answer)(*request)

    workload, _ = run_for(1.4, [respond])
    assert 0.55 < workload.longest_silence() < 1.1


def test_a_silence_at_the_end_counts():
    started = time.monotonic()

    def respond(*request):
        if time.monotonic() - started > 0.3:
            time.sleep(0.6)
            return 503, {"ok": False}
        return 200, {"ok": True, "value": None}

    nodes = [FakeNode(respond)]
    workload = Workload([nodes[0].address], client_count=1)
    workload.clients[0].operation_seconds = 0.5
    workload.start()
    time.sleep(0.8)
    workload.stop()
    nodes[0].close()
    assert workload.longest_silence() > 0.4


def test_an_operation_that_ends_without_an_answer_does_not_break_the_silence():
    started = time.monotonic()

    def respond(*request):
        time.sleep(0.01)
        return (200, {"ok": True, "value": None}) if time.monotonic() - started < 0.2 else (503, {"ok": False})

    node = FakeNode(respond)
    workload = Workload([node.address], client_count=1)
    workload.clients[0].operation_seconds = 0.1
    workload.start()
    time.sleep(1.0)
    workload.stop()
    node.close()
    assert workload.longest_silence() > 0.6
