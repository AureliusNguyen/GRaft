import json
import math

MAX_NESTING_DEPTH = 32
MAX_STATE_NESTING_DEPTH = 2 * MAX_NESTING_DEPTH


def refuse_constant(name):
    raise ValueError(f"{name} is not a real number")

def depth_of(value):
    deepest = 0
    waiting = [(value, 0)]
    
    while waiting:
        item, depth = waiting.pop()
        
        if isinstance(item, dict):
            waiting.extend((child, depth + 1) for child in item.values())
            depth += 1
        elif isinstance(item, list):
            waiting.extend((child, depth + 1) for child in item)
            depth += 1
            
        deepest = max(deepest, depth)
        
    return deepest

def finite_number(text):
    number = float(text)

    if not math.isfinite(number):
        raise ValueError(f"{text} is too large to be a number")

    return number

def parse_json(text):
    return json.loads(text, parse_constant=refuse_constant, parse_float=finite_number)

def json_bytes(data) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=bytes.hex).encode()
