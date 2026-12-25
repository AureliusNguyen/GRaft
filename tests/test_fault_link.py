"""A link carries bytes both ways, holds them while it is cut, and delivers them once it is healed."""

import socket
import threading
import time

import pytest

from graft.fault_injection.link import Link

HOLD_SECONDS = 0.4


class EchoServer:
    def __init__(self):
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.address = self.listener.getsockname()
        threading.Thread(target=self.accept_loop, daemon=True).start()

    def accept_loop(self):
        while True:
            try:
                connection, _ = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=self.echo, args=(connection,), daemon=True).start()

    def echo(self, connection):
        with connection:
            try:
                while data := connection.recv(65536):
                    connection.sendall(data)
                connection.sendall(b"bye")
            except OSError:
                pass

    def close(self):
        self.listener.shutdown(socket.SHUT_RDWR)
        self.listener.close()


@pytest.fixture
def echo():
    server = EchoServer()
    yield server
    server.close()


@pytest.fixture
def link(echo):
    started = Link(echo.address)
    started.start()
    yield started
    started.stop()


def dial(link):
    return socket.create_connection(link.address, timeout=5)


def read(connection, count):
    data = b""
    while len(data) < count:
        chunk = connection.recv(65536)
        if not chunk:
            break
        data += chunk
    return data


def hears_nothing(connection):
    connection.settimeout(HOLD_SECONDS)
    try:
        return connection.recv(100) is None
    except TimeoutError:
        return True
    finally:
        connection.settimeout(5)


def test_a_link_has_its_own_address(link, echo):
    host, port = link.address
    assert host == "127.0.0.1"
    assert port != echo.address[1]


def test_bytes_travel_both_ways(link):
    with dial(link) as connection:
        for word in (b"one", b"two", b"three"):
            connection.sendall(word)
            assert read(connection, len(word)) == word


def test_a_large_message_arrives_whole(link):
    payload = bytes(range(256)) * 8000
    with dial(link) as connection:
        threading.Thread(target=connection.sendall, args=(payload,), daemon=True).start()
        assert read(connection, len(payload)) == payload


def test_connections_do_not_wait_for_each_other(link):
    with dial(link) as first, dial(link) as second:
        second.sendall(b"second")
        assert read(second, 6) == b"second"
        first.sendall(b"first")
        assert read(first, 5) == b"first"


def test_the_end_of_a_connection_is_passed_on_and_the_last_answer_still_arrives(link):
    with dial(link) as connection:
        connection.sendall(b"last")
        connection.shutdown(socket.SHUT_WR)
        assert read(connection, 100) == b"lastbye"


def test_a_cut_link_holds_bytes_on_an_open_connection_and_delivers_them_when_healed(link):
    with dial(link) as connection:
        connection.sendall(b"before")
        assert read(connection, 6) == b"before"
        link.cut()
        connection.sendall(b"during")
        assert hears_nothing(connection)
        link.heal()
        assert read(connection, 6) == b"during"


def test_a_cut_link_holds_a_new_connection_too(link):
    link.cut()
    with dial(link) as connection:
        connection.sendall(b"hello")
        assert hears_nothing(connection)
        link.heal()
        assert read(connection, 5) == b"hello"


def test_a_link_can_be_cut_again(link):
    with dial(link) as connection:
        for word in (b"first", b"again"):
            link.cut()
            connection.sendall(word)
            assert hears_nothing(connection)
            link.heal()
            assert read(connection, 5) == word


def test_cutting_one_link_leaves_another_to_the_same_target_alone(link, echo):
    other = Link(echo.address)
    other.start()
    try:
        link.cut()
        with dial(other) as connection:
            connection.sendall(b"hello")
            assert read(connection, 5) == b"hello"
    finally:
        other.stop()


def test_a_link_to_a_dead_target_closes_the_connection_and_works_once_the_target_is_back():
    spare = socket.create_server(("127.0.0.1", 0))
    address = spare.getsockname()
    spare.close()
    link = Link(address)
    link.start()
    try:
        with dial(link) as connection:
            assert connection.recv(10) == b""
        revived = socket.create_server(address)
        with revived, dial(link) as connection:
            accepted, _ = revived.accept()
            with accepted:
                connection.sendall(b"hi")
                assert read(accepted, 2) == b"hi"
    finally:
        link.stop()


def test_a_stopped_link_takes_no_connections(echo):
    link = Link(echo.address)
    link.start()
    link.stop()
    time.sleep(0.05)
    with pytest.raises(OSError):
        dial(link)


def test_a_slow_link_delays_both_directions_until_the_delay_is_taken_away(link):
    link.delay_seconds = 0.2
    with dial(link) as connection:
        started = time.monotonic()
        connection.sendall(b"slow")
        assert read(connection, 4) == b"slow"
        assert 0.4 <= time.monotonic() - started < 1.2
        link.delay_seconds = 0.0
        time.sleep(0.3)
        started = time.monotonic()
        connection.sendall(b"fast")
        assert read(connection, 4) == b"fast"
        assert time.monotonic() - started < 0.2
