import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from graft.pbft.messages import Checkpoint, Commit, NewView, PreparedCertificate, PrePrepare, Prepare, Request
from graft.pbft.persistence.base import PbftPersistence, SavedReplica
from graft.transport.http_json.pbft_serde import many, record, signed

DECODERS = {
    "pre_prepares": signed(PrePrepare),
    "prepares": signed(Prepare),
    "commits": signed(Commit),
    "prepared_certificates": record(PreparedCertificate),
    "committed": signed(Request),
}
decode_checkpoint = many(signed(Checkpoint))
decode_new_view = signed(NewView)


def encode(message) -> str:
    return json.dumps(asdict(message), default=bytes.hex)


class SQLitePbftPersistence(PbftPersistence):
    def __init__(self, path):
        self.conn = sqlite3.connect(str(path))

        with self.conn:
            self.conn.execute("create table if not exists replica (id integer primary key check (id = 1), view integer not null, in_view_change integer not null, stable_checkpoint text not null, sent_new_view text)")
            self.conn.execute("insert or ignore into replica values (1, 0, 0, '[]', null)")
            self.conn.execute("create table if not exists messages (kind text, sequence_number integer, message text not null, primary key (kind, sequence_number))")
            self.conn.execute("create table if not exists checkpoint_state (id integer primary key check (id = 1), state text)")
            self.conn.execute("insert or ignore into checkpoint_state values (1, null)")

        self.saved = self.load()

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
            cls.check(path)
            return cls(path)
        except (sqlite3.DatabaseError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path} is damaged: {error}")

    @staticmethod
    def check(path):
        conn = sqlite3.connect(str(path))

        try:
            for table in ("replica", "checkpoint_state"):
                if conn.execute(f"select count(*) from {table}").fetchone()[0] != 1:
                    raise ValueError(f"it lost its {table} record")

            conn.execute("select count(*) from messages")
        finally:
            conn.close()

    def close(self):
        self.conn.close()

    def load(self) -> SavedReplica:
        view, in_view_change, stable_checkpoint, sent_new_view = self.conn.execute("select view, in_view_change, stable_checkpoint, sent_new_view from replica").fetchone()
        [state] = self.conn.execute("select state from checkpoint_state").fetchone()
        messages = {kind: {} for kind in DECODERS}

        for kind, sequence_number, message in self.conn.execute("select kind, sequence_number, message from messages order by sequence_number"):
            messages[kind][sequence_number] = DECODERS[kind](json.loads(message))

        return SavedReplica(
            view=view,
            in_view_change=bool(in_view_change),
            stable_checkpoint=decode_checkpoint(json.loads(stable_checkpoint)),
            sent_new_view=None if sent_new_view is None else decode_new_view(json.loads(sent_new_view)),
            checkpoint_state=None if state is None else json.loads(state),
            **messages,
        )

    def save(self, saved):
        if saved.view < self.saved.view:
            raise ValueError("The view went backwards")

        with self.conn:
            self.save_replica(saved)
            self.save_checkpoint_state(saved)

            for kind in DECODERS:
                self.save_messages(kind, getattr(self.saved, kind), getattr(saved, kind))

        self.saved = saved

    def save_replica(self, saved):
        before = self.saved

        if (saved.view, saved.in_view_change) == (before.view, before.in_view_change) and saved.stable_checkpoint is before.stable_checkpoint and saved.sent_new_view is before.sent_new_view:
            return

        stable_checkpoint = json.dumps([asdict(checkpoint) for checkpoint in saved.stable_checkpoint], default=bytes.hex)
        sent_new_view = None if saved.sent_new_view is None else encode(saved.sent_new_view)
        self.conn.execute("update replica set view = ?, in_view_change = ?, stable_checkpoint = ?, sent_new_view = ?", (saved.view, saved.in_view_change, stable_checkpoint, sent_new_view))

    def save_checkpoint_state(self, saved):
        if saved.checkpoint_state is self.saved.checkpoint_state:
            return

        state = None if saved.checkpoint_state is None else json.dumps(saved.checkpoint_state)
        self.conn.execute("update checkpoint_state set state = ?", (state,))

    def save_messages(self, kind, before, after):
        for sequence_number in before.keys() - after.keys():
            self.conn.execute("delete from messages where kind = ? and sequence_number = ?", (kind, sequence_number))

        for sequence_number, message in after.items():
            if before.get(sequence_number) is not message:
                self.conn.execute("insert or replace into messages values (?, ?, ?)", (kind, sequence_number, encode(message)))