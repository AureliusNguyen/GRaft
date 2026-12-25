from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SavedReplica:
    view: int = 0
    in_view_change: bool = False
    stable_checkpoint: tuple = ()
    sent_new_view: object = None
    pre_prepares: dict = field(default_factory=dict)
    prepares: dict = field(default_factory=dict)
    commits: dict = field(default_factory=dict)
    prepared_certificates: dict = field(default_factory=dict)
    committed: dict = field(default_factory=dict)
    checkpoint_state: dict | None = None


class PbftPersistence(ABC):
    @abstractmethod
    def load(self) -> SavedReplica:
        ...

    @abstractmethod
    def save(self, saved: SavedReplica):
        ...