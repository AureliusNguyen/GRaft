import copy
import threading
import time
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Operation:
    client_id: str
    command: dict
    invoked_at: int
    returned_at: int | None = None
    result: dict | None = None


class History:
    def __init__(self, clock=time.monotonic_ns):
        self.clock = clock
        self.lock = threading.Lock()
        self.recorded = []

    def invoke(self, client_id, command) -> int:
        with self.lock:
            self.recorded.append(Operation(client_id, copy.deepcopy(command), self.clock()))

            return len(self.recorded) - 1

    def complete(self, operation_id, result):
        with self.lock:
            operation = self.recorded[operation_id]

            if operation.returned_at is not None:
                raise ValueError("An operation returns only once")

            self.recorded[operation_id] = replace(operation, returned_at=self.clock(), result=copy.deepcopy(result))

    def operations(self) -> list:
        with self.lock:
            return list(self.recorded)