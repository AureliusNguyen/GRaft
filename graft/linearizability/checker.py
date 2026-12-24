from collections import defaultdict

from graft.signing import json_bytes


def execute(value, command):
    match command["op"]:
        case "get":
            return value, {"ok": True, "value": value}
        case "set":
            return command["value"], {"ok": True, "value": command["value"]}
        case "delete":
            return None, {"ok": True, "value": value}
        case op:
            raise ValueError(f"unknown operation {op!r}")


def next_candidates(operations, linearized):
    candidates = []
    earliest_return = float("inf")

    for index, operation in enumerate(operations):
        if operation.invoked_at > earliest_return:
            break

        if linearized >> index & 1:
            continue

        candidates.append(index)

        if operation.returned_at is not None:
            earliest_return = min(earliest_return, operation.returned_at)

    return candidates


def is_key_linearizable(operations) -> bool:
    operations = sorted(operations, key=lambda operation: operation.invoked_at)
    returned = sum(1 << index for index, operation in enumerate(operations) if operation.returned_at is not None)
    waiting = [(0, None)]
    seen = set()

    while waiting:
        linearized, value = waiting.pop()

        if linearized & returned == returned:
            return True

        if (linearized, json_bytes(value)) in seen:
            continue

        seen.add((linearized, json_bytes(value)))

        for index in reversed(next_candidates(operations, linearized)):
            operation = operations[index]
            next_value, result = execute(value, operation.command)

            if operation.returned_at is None or json_bytes(result) == json_bytes(operation.result):
                waiting.append((linearized | 1 << index, next_value))

    return False


def non_linearizable_keys(operations) -> list:
    operations_by_key = defaultdict(list)

    for operation in operations:
        operations_by_key[operation.command["key"]].append(operation)

    return [key for key, of_key in operations_by_key.items() if not is_key_linearizable(of_key)]