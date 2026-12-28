import json
import sqlite3

from graft.store.base import Store, DEDUP_WINDOW


class SQLiteStore(Store):
    def __init__(self, path, dedup_window=DEDUP_WINDOW):
        self.dedup_window = dedup_window
        self.conn = sqlite3.connect(str(path))

        with self.conn:
            self.conn.execute("create table if not exists requests (request_id text primary key, applied_index integer not null, result text not null)")
            self.conn.execute("create table if not exists data (key text primary key, value text not null)")
            self.conn.execute("create table if not exists progress (id integer primary key check (id = 1), last_applied integer not null)")
            self.conn.execute("insert or ignore into progress values (1, 0)")

    def close(self):
        self.conn.close()

    @property
    def last_applied(self):
        return self.conn.execute("select last_applied from progress where id = 1").fetchone()[0]

    def snapshot(self):
        rows = self.conn.execute("select key, value from data")

        return {key: json.loads(value) for key, value in rows}

    def apply_all(self, index, commands):
        applied_index = self.last_applied

        if index <= applied_index:
            return None

        elif index != applied_index + 1:
            raise ValueError("Command index is out of order")

        else:
            # One transaction: the data changes and the applied index are saved together or not at all.
            with self.conn:
                self.conn.execute("update progress set last_applied = ? where id = 1", (index,))
                results = [self.answer(index, command) for command in commands]
                self.conn.execute("delete from requests where applied_index <= ?", (index - self.dedup_window,))
                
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
        self.conn.execute("insert into requests values (?, ?, ?)", (request_id, index, json.dumps(result)))

        return result
    
    def result_of(self, request_id):
        row = self.conn.execute("select result from requests where request_id = ?", (request_id,)).fetchone()

        return None if row is None else json.loads(row[0])
    
    def query(self, command):
        if not isinstance(command, dict) or command.get("op") != "get" or not isinstance(command.get("key"), str):
            return {"ok": False, "error": "A query must read one key"}

        return {"ok": True, "value": self.read(command["key"])}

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
                        self.conn.execute("insert or replace into data values (?, ?)", (key, json.dumps(value)))
                        return {"ok": True, "value": value}

                case "get":
                    return {"ok": True, "value": self.read(key)}

                case "delete":
                    value = self.read(key)
                    self.conn.execute("delete from data where key = ?", (key,))
                    return {"ok": True, "value": value}

                case _:
                    return {"ok": False, "error": "Invalid operation"}

    def read(self, key):
        row = self.conn.execute("select value from data where key = ?", (key,)).fetchone()

        return None if row is None else json.loads(row[0])
    
    def take_snapshot(self):
        requests = self.conn.execute("select request_id, applied_index, result from requests")

        return {
            "last_applied": self.last_applied,
            "data": self.snapshot(),
            "requests": {request_id: [applied_at, json.loads(result)] for request_id, applied_at, result in requests},
        }
        
    def install_snapshot(self, snapshot):
        data = [(key, json.dumps(value)) for key, value in snapshot["data"].items()]
        requests = [(request_id, applied_at, json.dumps(result)) for request_id, (applied_at, result) in snapshot["requests"].items()]

        with self.conn:
            self.conn.execute("delete from data")
            self.conn.execute("delete from requests")
            self.conn.executemany("insert into data values (?, ?)", data)
            self.conn.executemany("insert into requests values (?, ?, ?)", requests)
            self.conn.execute("update progress set last_applied = ? where id = 1", (snapshot["last_applied"],))
