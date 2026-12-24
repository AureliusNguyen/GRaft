import os
import time
from pathlib import Path

class TimestampFile:
    def __init__(self, path, clock=time.time_ns):
        self.path = Path(path)
        self.clock = clock
    
    def last_timestamp(self) -> int:
        try:
            text = self.path.read_text()
        except FileNotFoundError:
            return 0
        
        if not text.isdecimal():
            raise ValueError(f"{self.path} does not hold a valid timestamp")
        
        return int(text)

    def next_timestamp(self) -> int:
        timestamp = max(self.clock(), self.last_timestamp() + 1)
        self.save(timestamp)
        
        return timestamp
    
    def save(self, timestamp): 
        unfinished = self.path.with_name(self.path.name + ".unfinished")
        
        with open(unfinished, "w") as file:
            file.write(str(timestamp))
            file.flush()
            os.fsync(file.fileno())
            
        os.replace(unfinished, self.path)
