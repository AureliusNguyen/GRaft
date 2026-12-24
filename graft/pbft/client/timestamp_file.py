import os
import time
import fcntl
from pathlib import Path
from contextlib import contextmanager

class TimestampFile:
    def __init__(self, path, clock=time.time_ns):
        self.path = Path(path)
        self.clock = clock
        
    @contextmanager
    def locked(self):
        with open(self.path.with_name(self.path.name + ".lock"), "w") as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            yield
    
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
