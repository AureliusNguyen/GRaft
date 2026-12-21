"""Transport is the interface that every message carrier must implement."""

import pytest

from graft.raft.messages import RequestVote
from graft.transport.base import Transport


class OnlySends(Transport):
    def send_to(self, receiver, message):
        pass


class OnlyReceives(Transport):
    def receive(self):
        return []


class Complete(Transport):
    def __init__(self):
        self.sent = []

    def send_to(self, receiver, message):
        self.sent.append((receiver, message))

    def receive(self):
        return ["arrived"]


def test_the_interface_itself_cannot_be_created():
    with pytest.raises(TypeError):
        Transport()


def test_a_transport_without_receive_cannot_be_created():
    with pytest.raises(TypeError):
        OnlySends()


def test_a_transport_without_send_to_cannot_be_created():
    with pytest.raises(TypeError):
        OnlyReceives()


def test_a_transport_with_send_and_receive_can_be_created():
    transport = Complete()
    assert isinstance(transport, Transport)
    transport.send_to("b", "hello")
    assert transport.sent == [("b", "hello")]
    assert transport.receive() == ["arrived"]


def test_send_passes_a_message_to_the_receiver_it_names():
    transport = Complete()
    vote = RequestVote(sender="a", receiver="c", term=1, last_log_index=0, last_log_term=0)
    transport.send(vote)
    assert transport.sent == [("c", vote)]


def test_start_and_stop_do_nothing_unless_a_transport_overrides_them():
    transport = Complete()
    assert transport.start() is None
    assert transport.stop() is None
    assert transport.sent == []
