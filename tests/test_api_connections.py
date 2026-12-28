"""A client may send many requests over one connection, and the node closes it when it is idle or was misused."""

import http.client
import json

import pytest

import graft.api
from graft.api import ClientApi
from graft.fault_injection.cluster import free_addresses


class EchoApi(ClientApi):
    def respond_to_request(self, method, path, body, request_id):
        return 200, {"method": method, "path": path, "body": body}, {}


@pytest.fixture
def api():
    api = EchoApi(None, "a", {"a": free_addresses(1)[0]})
    api.start()
    yield api
    api.stop()


@pytest.fixture
def connection(api):
    connection = http.client.HTTPConnection(*api.addresses["a"], timeout=5)
    yield connection
    connection.close()


def ask(connection, method, path, body=None, headers={}):
    connection.request(method, path, body=body, headers=headers)
    response = connection.getresponse()
    return response.status, json.loads(response.read())


def test_many_requests_share_one_connection_and_never_mix(connection):
    connection.connect()
    first_socket = connection.sock
    for number in range(20):
        method, body = ("PUT", str(number)) if number % 2 else ("GET", None)
        assert ask(connection, method, f"/kv/{number}", body) == (200, {"method": method, "path": f"/kv/{number}", "body": body or ""})
        assert connection.sock is first_socket


def test_a_client_that_asks_to_close_is_closed(connection):
    assert ask(connection, "GET", "/kv/x", headers={"Connection": "close"})[0] == 200
    assert connection.sock is None


@pytest.mark.parametrize(("length", "status"), [("-1", 400), ("many", 400), (str(10**6 + 1), 413)])
def test_a_refused_body_is_never_read_as_the_next_request(connection, length, status):
    connection.putrequest("PUT", "/kv/x")
    connection.putheader("Content-Length", length)
    connection.endheaders()
    connection.send(b"GET /kv/smuggled HTTP/1.1\r\nHost: x\r\n\r\n")
    response = connection.getresponse()
    assert response.status == status and json.loads(response.read())["ok"] is False
    assert connection.sock is None


def test_a_body_sent_in_chunks_is_refused_and_never_read_as_the_next_request(connection):
    smuggled = b"GET /kv/smuggled HTTP/1.1\r\nHost: x\r\n\r\n"
    connection.putrequest("PUT", "/kv/x")
    connection.putheader("Transfer-Encoding", "chunked")
    connection.endheaders()
    connection.send(b"%x\r\n%s\r\n0\r\n\r\n" % (len(smuggled), smuggled))
    response = connection.getresponse()
    assert response.status == 411 and json.loads(response.read())["ok"] is False
    assert connection.sock is None


def test_an_idle_connection_is_closed_by_the_node(monkeypatch, api):
    monkeypatch.setattr(graft.api, "IDLE_SECONDS", 0.2)
    api.stop()
    api.start()
    connection = http.client.HTTPConnection(*api.addresses["a"], timeout=5)
    assert ask(connection, "GET", "/kv/x")[0] == 200
    assert connection.sock.recv(1) == b""
    connection.close()
