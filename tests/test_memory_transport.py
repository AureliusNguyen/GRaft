"""The in-memory transport delivers, delays, drops and blocks messages for the simulated cluster."""

import random

from graft.raft.messages import AppendEntries
from graft.transport.base import Transport
from graft.transport.memory import MemoryNetwork


def make_network(**options):
    network = MemoryNetwork(random.Random(0), **options)
    return network, {node_id: network.transport_for(node_id) for node_id in ("a", "b", "c")}


def message(sender, receiver, term=1):
    return AppendEntries(sender=sender, receiver=receiver, term=term, prev_log_index=0, prev_log_term=0, entries=(), leader_commit=0)


def test_memory_transport_is_a_transport():
    _, transports = make_network()
    assert isinstance(transports["a"], Transport)


def test_a_message_arrives_one_step_after_it_was_sent():
    network, transports = make_network()
    transports["a"].send(message("a", "b"))
    assert transports["b"].receive() == []
    network.advance()
    assert transports["b"].receive() == [message("a", "b")]


def test_a_message_reaches_only_its_receiver():
    network, transports = make_network()
    transports["a"].send(message("a", "b"))
    network.advance()
    assert transports["a"].receive() == []
    assert transports["c"].receive() == []
    assert transports["b"].receive() == [message("a", "b")]


def test_a_message_is_received_only_once():
    network, transports = make_network()
    transports["a"].send(message("a", "b"))
    network.advance()
    transports["b"].receive()
    network.advance()
    assert transports["b"].receive() == []


def test_messages_wait_until_the_receiver_asks():
    network, transports = make_network()
    transports["a"].send(message("a", "b", term=1))
    network.advance()
    transports["c"].send(message("c", "b", term=2))
    network.advance()
    network.advance()
    assert transports["b"].receive() == [message("a", "b", term=1), message("c", "b", term=2)]


def test_a_partition_blocks_traffic_between_groups_in_both_directions():
    network, transports = make_network()
    network.partition(("a",), ("b", "c"))
    transports["a"].send(message("a", "b"))
    transports["b"].send(message("b", "a"))
    transports["c"].send(message("c", "a"))
    network.advance()
    assert transports["a"].receive() == []
    assert transports["b"].receive() == []


def test_a_partition_leaves_traffic_inside_a_group_alone():
    network, transports = make_network()
    network.partition(("a",), ("b", "c"))
    transports["b"].send(message("b", "c"))
    network.advance()
    assert transports["c"].receive() == [message("b", "c")]


def test_a_message_in_flight_when_the_partition_starts_is_lost():
    network, transports = make_network()
    transports["a"].send(message("a", "b"))
    network.partition(("a",), ("b", "c"))
    network.advance()
    assert transports["b"].receive() == []


def test_healing_restores_traffic():
    network, transports = make_network()
    network.partition(("a",), ("b", "c"))
    network.heal()
    transports["a"].send(message("a", "b"))
    network.advance()
    assert transports["b"].receive() == [message("a", "b")]


def test_drop_rate_one_loses_everything_and_zero_loses_nothing():
    lossy, lossy_transports = make_network(drop_rate=1.0)
    reliable, reliable_transports = make_network(drop_rate=0.0)
    for term in range(50):
        lossy_transports["a"].send(message("a", "b", term))
        reliable_transports["a"].send(message("a", "b", term))
    lossy.advance()
    reliable.advance()
    assert lossy_transports["b"].receive() == []
    assert len(reliable_transports["b"].receive()) == 50


def test_a_partial_drop_rate_loses_roughly_that_share():
    network, transports = make_network(drop_rate=0.3)
    for term in range(1000):
        transports["a"].send(message("a", "b", term))
    network.advance()
    assert 600 < len(transports["b"].receive()) < 800


def test_delayed_messages_all_arrive_within_the_maximum_delay():
    network, transports = make_network(max_delay=5)
    for term in range(200):
        transports["a"].send(message("a", "b", term))
    arrivals_per_step = []
    for _ in range(5):
        network.advance()
        arrivals_per_step.append(len(transports["b"].receive()))
    assert sum(arrivals_per_step) == 200
    assert all(count > 0 for count in arrivals_per_step)
    network.advance()
    assert transports["b"].receive() == []


def test_send_to_delivers_anything_to_the_receiver_that_was_named():
    network, transports = make_network()
    transports["a"].send_to("b", "names no receiver")
    network.advance()
    assert transports["a"].receive() == []
    assert transports["c"].receive() == []
    assert transports["b"].receive() == ["names no receiver"]


def test_send_to_goes_to_the_named_receiver_and_not_to_the_one_inside_the_message():
    network, transports = make_network()
    transports["a"].send_to("c", message("a", "b"))
    network.advance()
    assert transports["b"].receive() == []
    assert transports["c"].receive() == [message("a", "b")]


def test_a_partition_blocks_the_transport_that_sends_whatever_name_the_message_carries():
    network, transports = make_network()
    network.partition(("a",), ("b", "c"))
    transports["a"].send_to("b", message("c", "b"))
    transports["c"].send_to("b", message("a", "b"))
    network.advance()
    assert transports["b"].receive() == [message("a", "b")]


def test_a_message_sent_with_send_to_is_lost_when_a_partition_starts_before_it_arrives():
    network, transports = make_network()
    transports["a"].send_to("b", "on its way")
    network.partition(("a",), ("b", "c"))
    network.advance()
    assert transports["b"].receive() == []


def test_send_to_loses_messages_at_the_drop_rate():
    network, transports = make_network(drop_rate=0.3)
    for number in range(1000):
        transports["a"].send_to("b", number)
    network.advance()
    assert 600 < len(transports["b"].receive()) < 800


def test_the_network_can_be_handed_a_message_with_its_sender_and_receiver():
    network, transports = make_network()
    network.send("a", "b", "by hand")
    network.advance()
    assert transports["b"].receive() == ["by hand"]
