"""Snapshots that travel in a single message, for tests that are not about chunks."""

from graft.raft.messages import InstallSnapshot
from graft.serialization import json_bytes


def install_whole(sender, receiver, term, snapshot_index, snapshot_term, snapshot, heartbeat_round=0):
    return InstallSnapshot(
        sender=sender,
        receiver=receiver,
        term=term,
        snapshot_index=snapshot_index,
        snapshot_term=snapshot_term,
        offset=0,
        data=json_bytes(snapshot).decode(),
        done=True,
        heartbeat_round=heartbeat_round,
    )
