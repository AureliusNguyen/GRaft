import json
import sqlite3
from pathlib import Path
from contextlib import contextmanager

from graft.raft.log import LogEntry
from graft.raft.persistence.base import Persistence, SavedState


class SQLitePersistence(Persistence):
    def __init__(self, path):
        self.conn = sqlite3.connect(str(path))

        with self.conn:
            self.conn.execute("create table if not exists state (id integer primary key check (id = 1), current_term integer not null, voted_for text)")
            self.conn.execute("insert or ignore into state values (1, 0, null)")
            self.conn.execute("create table if not exists entries (idx integer primary key, term integer not null, command text not null)")
            self.conn.execute("create table if not exists snapshot (id integer primary key check (id = 1), snapshot_index integer not null, snapshot_term integer not null, state text)")
            self.conn.execute("insert or ignore into snapshot values (1, 0, 0, null)")

    @contextmanager
    def transaction(self):
        if self.conn.in_transaction:
            yield
            return
        
        with self.conn:
            self.conn.execute("begin")
            yield
    
    def close(self):
        self.conn.close()
        
    def saved_term_and_vote(self):
        return self.conn.execute("select current_term, voted_for from state where id = 1").fetchone()

    def saved_length(self):
        return self.conn.execute("select count(*) from entries").fetchone()[0]
    
    def load(self):
        current_term, voted_for = self.saved_term_and_vote()
        rows = self.conn.execute("select term, command from entries order by idx")
        entries = tuple(LogEntry(term, json.loads(command)) for term, command in rows)
        snapshot_index, snapshot_term, state = self.conn.execute("select snapshot_index, snapshot_term, state from snapshot where id = 1").fetchone()
        snapshot = None if state is None else json.loads(state)

        return SavedState(current_term, voted_for, entries, snapshot_index, snapshot_term, snapshot)
            
    def save(self, current_term, voted_for, unsaved_from=None, entries=()):
        saved_term, saved_vote = self.saved_term_and_vote()

        if current_term < saved_term:
            raise ValueError("Term went backwards")

        if current_term == saved_term and saved_vote is not None and voted_for != saved_vote:
            raise ValueError("Vote changed within a term")

        if unsaved_from is None and entries:
            raise ValueError("Entries need an index")

        first = self.saved_snapshot_index() + 1
        
        if unsaved_from is not None and not first <= unsaved_from <= first + self.saved_length():
            raise ValueError("Entries would leave a gap")
        
        with self.transaction():
            self.conn.execute("update state set current_term = ?, voted_for = ? where id = 1", (current_term, voted_for))

            if unsaved_from is not None:
                self.conn.execute("delete from entries where idx >= ?", (unsaved_from,))

                for index, entry in enumerate(entries, start=unsaved_from):
                    self.conn.execute("insert into entries values (?, ?, ?)", (index, entry.term, json.dumps(entry.command)))
                    
    @classmethod
    def create(cls, path):
        if Path(path).exists():
            raise FileExistsError(f"{path} already exists")
        
        return cls(path)

    @classmethod
    def open(cls, path):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} does not exist")

        conn = sqlite3.connect(str(path))

        try:
            damage = cls.damage_in(conn)
        finally:
            conn.close()

        if damage is not None:
            raise ValueError(f"{path} {damage}")

        return cls(path)

    @staticmethod
    def damage_in(conn):
        tables = {name for (name,) in conn.execute("select name from sqlite_master where type = 'table'")}

        if not {"state", "entries", "snapshot"} <= tables:
            return "does not hold a saved state"

        if conn.execute("select count(*) from state").fetchone()[0] != 1:
            return "lost its term and vote"

        snapshots = conn.execute("select snapshot_index from snapshot").fetchall()

        if len(snapshots) != 1:
            return "lost its snapshot record"

        count, first, last = conn.execute("select count(*), min(idx), max(idx) from entries").fetchone()

        if count and (first != snapshots[0][0] + 1 or last - first + 1 != count):
            return "has a gap in its log"

        return None
        
    def saved_snapshot_index(self):
        return self.conn.execute("select snapshot_index from snapshot where id = 1").fetchone()[0]

    def save_snapshot(self, snapshot_index, snapshot_term, snapshot):
        if snapshot_index < self.saved_snapshot_index():
            raise ValueError("The snapshot is older than the saved one")

        text = json.dumps(snapshot)
        held = self.conn.execute("select term from entries where idx = ?", (snapshot_index,)).fetchone()
        agrees = held is not None and held[0] == snapshot_term
        replaces_the_log = not agrees and snapshot_index > self.saved_snapshot_index()

        with self.transaction():
            self.conn.execute("update snapshot set snapshot_index = ?, snapshot_term = ?, state = ? where id = 1", (snapshot_index, snapshot_term, text))
            self.conn.execute("delete from entries where idx <= ?", (snapshot_index,))
            
            if replaces_the_log:
                self.conn.execute("delete from entries")