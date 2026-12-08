"""The in-memory store keeps its data in a dictionary and passes everything a store must do."""

import pytest

from graft.store.in_memory import MemoryStore
from tests.store_contract import *


@pytest.fixture
def new_store():
    return MemoryStore


@pytest.fixture
def random_runs():
    return 200
