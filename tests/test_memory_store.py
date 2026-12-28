"""The in-memory store keeps its data in a dictionary and passes everything a store must do."""

import json
import time
import pytest

from graft.store.in_memory import MemoryStore
from tests.store_contract import *


@pytest.fixture
def new_store():
    return MemoryStore


@pytest.fixture
def random_runs():
    return 200


def write(number, request_id):
    return {"op": "set", "key": "x", "value": number, "request_id": request_id}


def test_remembering_many_requests_does_not_slow_a_write_down():
    def seconds_for_writes(already_remembered):
        store = MemoryStore(dedup_window=100_000)
        for index in range(1, already_remembered + 1):
            store.requests[f"old{index}"] = (index, {"ok": True})
        store.applied_index = already_remembered
        started = time.perf_counter()
        for index in range(already_remembered + 1, already_remembered + 301):
            store.apply(index, write(index, f"new{index}"))
        return time.perf_counter() - started

    assert seconds_for_writes(50_000) < 5 * min(seconds_for_writes(0) for _ in range(5)) + 0.05


def test_old_requests_are_forgotten_in_order_after_a_snapshot_that_lost_the_order():
    store = MemoryStore(dedup_window=3)
    for index, request_id in enumerate(("c", "b", "a"), start=1):
        store.apply(index, write(index, request_id))
    copy = MemoryStore(dedup_window=3)
    copy.install_snapshot(json.loads(json.dumps(store.take_snapshot(), sort_keys=True)))
    for each in (store, copy):
        each.apply(4, write(4, "d"))
        assert sorted(each.requests) == ["a", "b", "d"]
        each.apply(5, None)
        assert sorted(each.requests) == ["a", "d"]
