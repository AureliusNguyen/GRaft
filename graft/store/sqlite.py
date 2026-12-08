import json
import sqlite3

from graft.store.base import Store


class SQLiteStore(Store):
    def __init__(self, path):
        self.conn = sqlite3.connect(str(path))

        with self.conn:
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

    def apply(self, index, command):
        applied_index = self.last_applied

        if index <= applied_index:
            return None

        elif index != applied_index + 1:
            raise ValueError("Command index is out of order")

        else:
            # One transaction: the data change and the applied index are saved together or not at all.
            with self.conn:
                self.conn.execute("update progress set last_applied = ? where id = 1", (index,))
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
