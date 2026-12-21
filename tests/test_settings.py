"""A node is built from one Settings object that names everything about it that never changes while it runs."""

import random
from dataclasses import FrozenInstanceError

import pytest

from graft.raft.node import RaftNode, Settings


def test_the_optional_settings_are_off_unless_given():
    settings = Settings(node_id="a", peers=["b", "c"], election_timeout=10, heartbeat_interval=3)
    assert (settings.pre_vote, settings.joining, tuple(settings.non_voters)) == (False, False, ())


def test_settings_compare_by_value_and_cannot_be_changed():
    settings = Settings(node_id="a", peers=["b"], election_timeout=10, heartbeat_interval=3, pre_vote=True)
    assert settings == Settings("a", ["b"], 10, 3, True)
    assert settings != Settings("a", ["b"], 10, 3)
    with pytest.raises(FrozenInstanceError):
        settings.pre_vote = False


def test_a_node_takes_everything_from_its_settings():
    settings = Settings(
        node_id="d", peers=["a", "b"], election_timeout=7, heartbeat_interval=2, pre_vote=True, joining=True, non_voters=["e"]
    )
    node = RaftNode(settings, rng=random.Random(0))
    assert (node.node_id, list(node.peers), node.election_timeout, node.heartbeat_interval) == ("d", ["a", "b"], 7, 2)
    assert node.pre_vote is True
    assert sorted(node.members) == ["a", "b"]
    assert node.known_nodes == {"a", "b", "e"}


def test_the_same_settings_can_build_several_nodes():
    settings = Settings(node_id="a", peers=["b", "c"], election_timeout=10, heartbeat_interval=3)
    first, second = RaftNode(settings, rng=random.Random(0)), RaftNode(settings, rng=random.Random(0))
    first.tick()
    assert second.ticks_remaining == first.ticks_remaining + 1
    assert first.peers == second.peers == ["b", "c"]


def test_a_node_cannot_be_built_the_old_way():
    with pytest.raises(TypeError):
        RaftNode(node_id="a", peers=["b"], election_timeout=10, heartbeat_interval=3, rng=random.Random(0))
