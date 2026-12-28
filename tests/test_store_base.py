"""Store is the interface that every database behind a node must implement."""

import pytest

from graft.store.base import Store


class OnlyApplies(Store):
    def apply_all(self, index, commands):
        return None


class NoSnapshot(Store):
    def apply_all(self, index, commands):
        return None

    @property
    def last_applied(self):
        return 0

    def query(self, command):
        return None


class NoApply(Store):
    @property
    def last_applied(self):
        return 0

    def snapshot(self):
        return {}

    def query(self, command):
        return None


class NoLastApplied(Store):
    def apply_all(self, index, commands):
        return None

    def snapshot(self):
        return {}

    def query(self, command):
        return None


class NoQuery(Store):
    def apply_all(self, index, commands):
        return None

    @property
    def last_applied(self):
        return 0

    def snapshot(self):
        return {}


class Complete(Store):
    def __init__(self):
        self.applied = []

    def apply_all(self, index, commands):
        self.applied.append((index, commands))
        return ["done"]

    @property
    def last_applied(self):
        return len(self.applied)

    def snapshot(self):
        return {"applied": len(self.applied)}

    def query(self, command):
        return f"answer to {command}"

    def take_snapshot(self):
        return {"applied": list(self.applied)}

    def install_snapshot(self, snapshot):
        self.applied = list(snapshot["applied"])

    def result_of(self, request_id):
        return None


class CannotTakeSnapshot(Complete):
    take_snapshot = Store.take_snapshot


class CannotInstallSnapshot(Complete):
    install_snapshot = Store.install_snapshot


class CannotTellResults(Complete):
    result_of = Store.result_of


def test_the_interface_itself_cannot_be_created():
    with pytest.raises(TypeError):
        Store()


@pytest.mark.parametrize("incomplete", [OnlyApplies, NoSnapshot, NoApply, NoLastApplied, NoQuery, CannotTakeSnapshot, CannotInstallSnapshot, CannotTellResults])
def test_a_store_missing_a_required_part_cannot_be_created(incomplete):
    with pytest.raises(TypeError):
        incomplete()


def test_a_complete_store_can_be_created_and_used():
    store = Complete()
    assert isinstance(store, Store)
    assert store.last_applied == 0
    assert store.apply(1, "x") == "done"
    assert store.last_applied == 1
    assert store.snapshot() == {"applied": 1}
    assert store.query("q") == "answer to q"
    other = Complete()
    other.install_snapshot(store.take_snapshot())
    assert other.last_applied == 1
