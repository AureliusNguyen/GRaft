"""Nodes keep one connection open to each other node, and a crowd of clients that arrives at once is not turned away."""

import socket
import threading
import time

import pytest

from graft.http_server import HttpServer
from graft.pbft.api import PbftApi
from graft.transport.grpc_protobuf.transport import GrpcTransport
from graft.transport.http_json.transport import HttpJsonTransport
from tests.test_http_json_transport import HOST, addresses, free_addresses, heartbeat, receive_all, transports, wait_for


@pytest.fixture
def connections(monkeypatch):
    opened = []
    get_request = HttpServer.get_request

    def count(server):
        accepted = get_request(server)
        opened.append(server.server_address)
        return accepted

    monkeypatch.setattr(HttpServer, "get_request", count)
    return opened


def test_many_messages_to_one_node_share_a_connection(connections, transports):
    for term in range(1, 31):
        transports["a"].send(heartbeat("a", "b", term))
    received = receive_all(transports["b"], 30)
    assert [message.term for message in received] == list(range(1, 31))
    assert len(connections) == 1


def test_a_node_that_comes_back_is_reached_again_over_a_new_connection(connections, addresses):
    sender, first = HttpJsonTransport("a", addresses), HttpJsonTransport("b", addresses)
    sender.start()
    first.start()
    sender.send(heartbeat("a", "b"))
    assert len(receive_all(first, 1)) == 1
    first.stop()
    second = HttpJsonTransport("b", addresses)
    second.start()
    try:
        arrived = []

        def try_again():
            sender.send(heartbeat("a", "b", 2))
            time.sleep(0.05)
            arrived.extend(second.receive())
            return arrived

        assert wait_for(try_again)
        assert first.receive() == []
        assert len(connections) == 2
    finally:
        sender.stop()
        second.stop()


@pytest.mark.parametrize("transport_class", [HttpJsonTransport, GrpcTransport])
def test_a_transport_says_when_a_message_has_arrived(addresses, transport_class):
    sender, receiver = transport_class("a", addresses), transport_class("b", addresses)
    arrived = threading.Event()
    seen = []
    receiver.on_arrival = lambda: (seen.extend(receiver.receive()), arrived.set())
    sender.start()
    receiver.start()
    try:
        sender.send(heartbeat("a", "b"))
        assert arrived.wait(5)
        assert seen == [heartbeat("a", "b")]
    finally:
        sender.stop()
        receiver.stop()


def test_both_servers_let_a_crowd_wait_in_line(addresses):
    api = PbftApi(None, "a", addresses)
    transport = HttpJsonTransport("b", addresses)
    api.start()
    transport.start()
    try:
        assert isinstance(api.http_server, HttpServer) and isinstance(transport.http_server, HttpServer)
    finally:
        api.stop()
        transport.stop()


def test_a_hundred_clients_can_connect_before_the_first_is_served():
    server = HttpServer((HOST, 0), None)
    clients = []
    try:
        for _ in range(100):
            clients.append(socket.create_connection(server.server_address, timeout=0.5))
    finally:
        for client in clients:
            client.close()
        server.server_close()
    assert len(clients) == 100


def test_a_node_that_does_not_answer_gets_a_new_connection_for_the_next_message(addresses):
    silent = socket.create_server(addresses["b"])
    silent.settimeout(3)
    sender = HttpJsonTransport("a", addresses)
    sender.start()
    sender.send(heartbeat("a", "b", 1))
    sender.send(heartbeat("a", "b", 2))
    try:
        first, _ = silent.accept()
        second, _ = silent.accept()
        first.close()
        second.close()
    finally:
        sender.stop()
        silent.close()
