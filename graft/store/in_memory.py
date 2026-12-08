from graft.store.base import Store
class MemoryStore(Store):
    def __init__(self):
        self.data = {}
        self.applied_index = 0
        
    @property
    def last_applied(self):
        return self.applied_index
    
    def snapshot(self):
        return dict(self.data)
    
    def apply(self, index, command):
        if index <= self.applied_index:
            return None
        
        elif index != self.applied_index + 1:
            raise ValueError("Command index is out of order")
        
        else:
            self.applied_index = index
            return self.execute(command)
    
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
                        self.data[key] = value
                        return {"ok": True, "value": value}
                    
                case "get":
                    return {"ok": True, "value": self.data.get(key)}
                    
                case "delete":
                    return {"ok": True, "value": self.data.pop(key, None)}
                    
                case _:
                    return {"ok": False, "error": "Invalid operation"}
                    
    