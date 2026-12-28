import sqlite3
from pathlib import Path


class SQLiteFile:
    def __init__(self, path):
        self.conn = sqlite3.connect(str(path))
        self.conn.execute("pragma journal_mode = wal")
        self.conn.execute("pragma synchronous = full")

    @classmethod
    def create(cls, path):
        if Path(path).exists():
            raise FileExistsError(f"{path} already exists")

        return cls(path)

    @classmethod
    def open(cls, path):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} does not exist")

        try:
            cls.check_file(path)
            return cls(path)
        except (sqlite3.DatabaseError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path} is damaged: {error}")

    @classmethod
    def check_file(cls, path):
        conn = sqlite3.connect(str(path))

        try:
            cls.check(conn)
        finally:
            conn.close()

    @staticmethod
    def check(conn):
        raise NotImplementedError

    def close(self):
        self.conn.close()
