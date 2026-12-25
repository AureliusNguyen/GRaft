"""A stand-in PBFT persistence that keeps the last save in memory and can be told to fail."""

import copy
import dataclasses

from graft.pbft.persistence.base import PbftPersistence, SavedReplica


class FakePbftPersistence(PbftPersistence):
    def __init__(self, saved=None):
        self.saved = saved or SavedReplica()
        self.error = None
        self.on_save = lambda: None

    def load(self):
        return dataclasses.replace(self.saved, checkpoint_state=copy.deepcopy(self.saved.checkpoint_state))

    def save(self, saved):
        if self.error is not None:
            raise self.error
        self.saved = saved
        self.on_save()
