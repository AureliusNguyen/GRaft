from graft.store.base import Store, DEDUP_WINDOW
import copy

class MemoryStore(Store):
    def __init__(self, dedup_window=DEDUP_WINDOW):
        self.data = {}
        self.applied_index = 0
        self.dedup_window = dedup_window
        self.requests = {}
        
    @property
    def last_applied(self):
        return self.applied_index
    
    def snapshot(self):
        return copy.deepcopy(self.data)
    
    def apply_all(self, index, commands):
        if index <= self.applied_index:
            return None
        
        elif index != self.applied_index + 1:
            raise ValueError("Command index is out of order")
        
        else:
            self.applied_index = index
            results = [self.answer(index, command) for command in commands]
            self.forget_old_requests(index)
            
            return results
        
    def answer(self, index, command):
        if not isinstance(command, dict) or "request_id" not in command:
            return self.execute(command)

        request_id = command["request_id"]
        
        if not isinstance(request_id, str) or request_id == "":
            return {"ok": False, "error": "Request id must be a filled string"}

        known = self.result_of(request_id)

        if known is not None:
            return known
        
        result = self.execute(command)
        self.requests[request_id] = (index,copy.deepcopy(result))
        
        return result

    def forget_old_requests(self, index):
        while self.requests:
            oldest = next(iter(self.requests))
            applied_at, _ = self.requests[oldest]

            if applied_at > index - self.dedup_window:
                return

            del self.requests[oldest]

    def result_of(self, request_id):
        if request_id not in self.requests:
            return None

        return copy.deepcopy(self.requests[request_id][1])
    
    def query(self, command):
        if not isinstance(command, dict) or command.get("op") != "get" or not isinstance(command.get("key"), str):
            return {"ok": False, "error": "A query must read one key"}
        
        return {"ok": True, "value": copy.deepcopy(self.data.get(command["key"]))}
              
    def execute(self, command):
        if command is None:
            return {"ok": True, "value": None}
        
        elif not isinstance(command, dict):
            return {"ok": False, "error": "Command must be a dictionary"}
        
        else:
            key = command.get("key")
            
            if not isinstance(key, str):
                return {"ok": False, "error": "Key must be a string"}
            
            op = command.get("op")
            
            match op:
                case "set":
                    if "value" not in command:
                        return {"ok": False, "error": "Value is required"}
                    else:
                        value = command["value"]
                        self.data[key] = copy.deepcopy(value)
                        return {"ok": True, "value": value}
                    
                case "get":
                    return {"ok": True, "value": copy.deepcopy(self.data.get(key))}
                    
                case "delete":
                    return {"ok": True, "value": self.data.pop(key, None)}
                    
                case _:
                    return {"ok": False, "error": "Invalid operation"}
                    
    def take_snapshot(self):
        return copy.deepcopy({
            "last_applied": self.applied_index,
            "data": self.data,
            "requests": {request_id: [applied_at, result] for request_id, (applied_at, result) in self.requests.items()}
            })
        
    def install_snapshot(self, snapshot):
        snapshot = copy.deepcopy(snapshot)
        self.applied_index = snapshot["last_applied"]
        self.data = snapshot["data"]
        self.requests = {request_id: (applied_at, result) for request_id, (applied_at, result) in sorted(snapshot["requests"].items(), key=lambda request: request[1][0])}
        