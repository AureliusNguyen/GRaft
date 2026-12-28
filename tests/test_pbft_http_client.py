"""A client over HTTP sends its signed request to every replica, sends it again until f + 1 replicas vouch for one result, and takes its timestamps from a file."""

import json
import socket
import threading
import time
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from graft.pbft.client.client import Client
from graft.pbft.client.http_client import RETRY_SECONDS, TIMEOUT_SECONDS, HttpClient
from graft.pbft.messages import Reply, Request
from graft.pbft.client.timestamp_file import TimestampFile
from graft.signing import SignedMessage, Signer, Verifier
from graft.transport.http_json.serde import deserialize, serialize
from tests.pbft_samples import CLIENT_KEYS, CLIENT_PUBLIC_KEYS, IDS, KEYS, PUBLIC_KEYS, prepare
from tests.test_pbft_api import Running

HOST = "127.0.0.1"
DONE = {"ok": True, "value": [1, {"deep": None}]}
LIE = {"ok": True, "value": 666}
SET_X = {"op": "set", "key": "x", "value": [1, {"deep": None}]}


def reply_of(replica_id, signed, result=DONE, key=None):
    request = signed.message
    reply = Reply(sender=replica_id, view=0, timestamp=request.timestamp, client=request.client, result=result)
    return 200, serialize(Signer(replica_id, key or KEYS[replica_id]).sign(reply))


def honest(replica_id, signed, count):
    return reply_of(replica_id, signed)


def liar(replica_id, signed, count):
    return reply_of(replica_id, signed, LIE)


def refusing(replica_id, signed, count):
    return 403, json.dumps({"ok": False, "error": "refused"})


def timing_out(replica_id, signed, count):
    return 504, json.dumps({"ok": False, "error": "timeout"})


def babbling(replica_id, signed, count):
    return 200, "not a reply {"


def hanging(seconds):
    def behave(replica_id, signed, count):
        time.sleep(seconds)
        return reply_of(replica_id, signed)

    return behave


def honest_from(first_good):
    def behave(replica_id, signed, count):
        return reply_of(replica_id, signed) if count >= first_good else timing_out(replica_id, signed, count)

    return behave


class FakeReplicas:
    def __init__(self, behaviors, down=(), keep_open=False):
        self.keep_open = keep_open
        self.connections = {replica_id: 0 for replica_id in IDS}
        self.behaviors = dict(zip(IDS, behaviors))
        self.received = {replica_id: [] for replica_id in IDS}
        self.paths = []
        self.servers = {}
        self.addresses = {}
        for replica_id in IDS:
            if replica_id in down:
                with socket.socket() as probe:
                    probe.bind((HOST, 0))
                    self.addresses[replica_id] = (HOST, probe.getsockname()[1])
                continue
            server = ThreadingHTTPServer((HOST, 0), self.make_handler(replica_id))
            server.daemon_threads = True
            self.servers[replica_id] = server
            self.addresses[replica_id] = (HOST, server.server_address[1])
            threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()

    def make_handler(self, replica_id):
        fakes = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1" if fakes.keep_open else "HTTP/1.0"
            timeout = 5

            def setup(self):
                fakes.connections[replica_id] += 1
                super().setup()

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
                fakes.paths.append((self.command, self.path))
                fakes.received[replica_id].append(body)
                status, text = fakes.behaviors[replica_id](replica_id, deserialize(body), len(fakes.received[replica_id]))
                payload = text.encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except OSError:
                    pass

            do_GET = do_PUT = do_DELETE = do_POST

            def log_message(self, *args):
                pass

        return Handler

    def stop(self):
        for server in self.servers.values():
            server.shutdown()
            server.server_close()

    def counts(self):
        return {replica_id: len(bodies) for replica_id, bodies in self.received.items()}


class Counting:
    def __init__(self, start=100):
        self.last = start

    def locked(self):
        return nullcontext()

    def next_timestamp(self):
        self.last += 1
        return self.last


@pytest.fixture
def replicas():
    running = []

    def start(*behaviors, down=(), keep_open=False):
        fakes = FakeReplicas(behaviors or (honest,) * 4, down, keep_open)
        running.append(fakes)
        return fakes

    yield start
    for fakes in running:
        fakes.stop()


def http_client(fakes, timestamps=None, retry_seconds=0.2, timeout_seconds=2.0, client_id="c1"):
    return HttpClient(Client(client_id, CLIENT_KEYS[client_id], PUBLIC_KEYS), fakes.addresses, timestamps or Counting(), retry_seconds=retry_seconds, timeout_seconds=timeout_seconds)


def test_invoke_returns_the_result_that_the_replicas_vouch_for(replicas):
    fakes = replicas()
    assert http_client(fakes).invoke(SET_X) == DONE


def test_the_request_is_posted_to_every_replica_signed_and_in_the_wire_format(replicas):
    fakes = replicas()
    http_client(fakes).invoke(SET_X)
    time.sleep(0.1)
    assert fakes.counts() == {"a": 1, "b": 1, "c": 1, "d": 1}
    assert set(fakes.paths) == {("POST", "/request")}
    bodies = {bodies[0] for bodies in fakes.received.values()}
    assert len(bodies) == 1
    signed = deserialize(bodies.pop())
    assert isinstance(signed, SignedMessage) and Verifier(CLIENT_PUBLIC_KEYS).verify(signed)
    assert signed.message == Request(operation=SET_X, timestamp=101, client="c1")


def test_every_invoke_takes_the_next_timestamp(replicas):
    fakes = replicas()
    client = http_client(fakes, Counting(500))
    for _ in range(3):
        assert client.invoke(SET_X) == DONE
    time.sleep(0.1)
    assert [deserialize(body).message.timestamp for body in fakes.received["a"]] == [501, 502, 503]


def test_the_timestamp_is_saved_in_the_file_before_the_request_is_sent(replicas, tmp_path):
    seen = []

    def looking(replica_id, signed, count):
        seen.append(((tmp_path / "timestamp").read_text(), signed.message.timestamp))
        return reply_of(replica_id, signed)

    fakes = replicas(looking, looking, looking, looking)
    http_client(fakes, TimestampFile(tmp_path / "timestamp", lambda: 7_000)).invoke(SET_X)
    assert seen and set(seen) == {("7000", 7_000)}


def test_a_client_that_restarts_with_its_file_goes_on_with_later_timestamps_even_if_its_clock_went_back(replicas, tmp_path):
    fakes = replicas()
    http_client(fakes, TimestampFile(tmp_path / "timestamp", lambda: 7_000)).invoke(SET_X)
    http_client(fakes, TimestampFile(tmp_path / "timestamp", lambda: 12)).invoke(SET_X)
    time.sleep(0.1)
    assert [deserialize(body).message.timestamp for body in fakes.received["b"]] == [7_000, 7_001]


@pytest.mark.parametrize("position", range(4))
def test_one_liar_among_four_cannot_get_its_result_accepted(replicas, position):
    behaviors = [honest] * 4
    behaviors[position] = liar
    assert http_client(replicas(*behaviors)).invoke(SET_X) == DONE


def test_the_result_of_one_replica_alone_is_never_accepted(replicas):
    fakes = replicas(liar, refusing, timing_out, babbling)
    with pytest.raises(TimeoutError):
        http_client(fakes, timeout_seconds=0.6).invoke(SET_X)


def test_a_liar_that_signs_in_the_name_of_others_convinces_no_one(replicas):
    def forging(replica_id, signed, count):
        return reply_of("c" if count % 2 else "d", signed, LIE, KEYS[replica_id])

    fakes = replicas(liar, forging, timing_out, timing_out)
    with pytest.raises(TimeoutError):
        http_client(fakes, timeout_seconds=0.8).invoke(SET_X)
    assert fakes.counts()["b"] >= 2


def test_two_replicas_that_are_down_and_refuse_leave_two_that_are_enough(replicas):
    fakes = replicas(honest, refusing, honest, honest, down=("d",))
    assert http_client(fakes).invoke(SET_X) == DONE


def test_answers_that_are_not_signed_replies_are_skipped(replicas):
    def a_prepare(replica_id, signed, count):
        return 200, serialize(prepare(replica_id))

    def empty(replica_id, signed, count):
        return 200, ""

    fakes = replicas(babbling, a_prepare, honest, honest)
    assert http_client(fakes).invoke(SET_X) == DONE
    fakes = replicas(empty, honest, babbling, honest)
    assert http_client(fakes).invoke(SET_X) == DONE


def test_an_answer_that_is_skipped_does_not_make_the_client_send_again(replicas):
    fakes = replicas(babbling, hanging(0.4), babbling, hanging(0.4))
    assert http_client(fakes, retry_seconds=5.0, timeout_seconds=10.0).invoke(SET_X) == DONE
    time.sleep(0.1)
    assert fakes.counts() == {"a": 1, "b": 1, "c": 1, "d": 1}


def test_a_reply_under_another_status_than_200_does_not_count(replicas):
    def good_reply_under_403(replica_id, signed, count):
        return 403, reply_of(replica_id, signed)[1]

    fakes = replicas(honest, good_reply_under_403, good_reply_under_403, good_reply_under_403)
    with pytest.raises(TimeoutError):
        http_client(fakes, timeout_seconds=0.6).invoke(SET_X)


def test_invoke_does_not_wait_for_replicas_that_are_slow(replicas):
    fakes = replicas(hanging(3), honest, hanging(3), honest)
    began = time.monotonic()
    assert http_client(fakes, retry_seconds=5.0, timeout_seconds=10.0).invoke(SET_X) == DONE
    assert time.monotonic() - began < 1.5


def test_the_same_request_is_sent_again_until_enough_replicas_answer(replicas):
    fakes = replicas(honest_from(3), honest_from(3), timing_out, timing_out)
    began = time.monotonic()
    assert http_client(fakes, retry_seconds=0.2, timeout_seconds=5.0).invoke(SET_X) == DONE
    assert 0.3 <= time.monotonic() - began < 3
    time.sleep(0.2)
    assert fakes.counts()["a"] >= 3 and fakes.counts()["c"] >= 3
    assert len(set(fakes.received["a"])) == 1 and len(set(fakes.received["c"])) == 1
    assert fakes.received["a"][0] == fakes.received["c"][0]


def test_nothing_is_sent_again_before_the_retry_time(replicas):
    fakes = replicas(timing_out, timing_out, timing_out, timing_out)
    with pytest.raises(TimeoutError):
        http_client(fakes, retry_seconds=0.4, timeout_seconds=1.0).invoke(SET_X)
    time.sleep(0.1)
    assert all(2 <= count <= 3 for count in fakes.counts().values()), fakes.counts()


def test_replies_of_different_rounds_add_up(replicas):
    def only_first(replica_id, signed, count):
        return reply_of(replica_id, signed) if count == 1 else timing_out(replica_id, signed, count)

    def only_third(replica_id, signed, count):
        return reply_of(replica_id, signed) if count == 3 else timing_out(replica_id, signed, count)

    fakes = replicas(only_first, only_third, timing_out, timing_out)
    assert http_client(fakes, retry_seconds=0.2, timeout_seconds=5.0).invoke(SET_X) == DONE


def test_a_slow_reply_to_an_earlier_round_still_counts(replicas):
    fakes = replicas(hanging(0.5), hanging(0.5), timing_out, timing_out)
    assert http_client(fakes, retry_seconds=0.2, timeout_seconds=5.0).invoke(SET_X) == DONE


def test_when_no_result_is_accepted_in_time_invoke_raises_a_timeout(replicas):
    fakes = replicas(down=IDS)
    began = time.monotonic()
    with pytest.raises(TimeoutError):
        http_client(fakes, retry_seconds=0.1, timeout_seconds=0.5).invoke(SET_X)
    assert 0.4 <= time.monotonic() - began < 2


def test_after_a_timeout_the_next_invoke_works_with_a_later_timestamp(replicas):
    behaviors = {"now": timing_out}
    fakes = replicas(*[lambda replica_id, signed, count: behaviors["now"](replica_id, signed, count)] * 4)
    client = http_client(fakes, retry_seconds=0.1, timeout_seconds=0.4)
    with pytest.raises(TimeoutError):
        client.invoke(SET_X)
    behaviors["now"] = honest
    assert client.invoke({"op": "get", "key": "x"}) == DONE
    timestamps = [deserialize(body).message.timestamp for body in fakes.received["a"]]
    assert set(timestamps) == {101, 102} and timestamps == sorted(timestamps)


def test_late_replies_to_the_request_before_do_not_answer_the_next_one(replicas):
    def late_then_silent(replica_id, signed, count):
        if signed.message.timestamp == 101:
            time.sleep(0.5)
            return reply_of(replica_id, signed, LIE)
        return timing_out(replica_id, signed, count)

    fakes = replicas(late_then_silent, late_then_silent, late_then_silent, late_then_silent)
    client = http_client(fakes, retry_seconds=5.0, timeout_seconds=0.3)
    with pytest.raises(TimeoutError):
        client.invoke(SET_X)
    client.timeout_seconds = 1.0
    with pytest.raises(TimeoutError):
        client.invoke({"op": "get", "key": "x"})


def test_a_result_that_says_the_operation_failed_is_returned_like_any_other(replicas):
    failed = {"ok": False, "error": "unknown operation"}

    def failing(replica_id, signed, count):
        return reply_of(replica_id, signed, failed)

    assert http_client(replicas(failing, failing, failing, failing)).invoke({"op": "nonsense"}) == failed


def test_the_default_times_are_one_second_between_tries_and_thirty_in_all(replicas):
    fakes = replicas()
    client = HttpClient(Client("c1", CLIENT_KEYS["c1"], PUBLIC_KEYS), fakes.addresses, Counting())
    assert (client.retry_seconds, client.timeout_seconds) == (RETRY_SECONDS, TIMEOUT_SECONDS) == (1.0, 30.0)


@pytest.fixture
def servers():
    running = Running().start()
    yield running
    running.stop()


def test_real_servers_execute_what_the_client_invokes_and_answer_a_restarted_client(servers, tmp_path):
    def client(clock):
        return HttpClient(Client("c2", CLIENT_KEYS["c2"], PUBLIC_KEYS), servers.addresses, TimestampFile(tmp_path / "timestamp", clock), retry_seconds=0.5, timeout_seconds=10.0)

    assert client(lambda: 9_000).invoke(SET_X) == DONE
    assert client(lambda: 5).invoke({"op": "get", "key": "x"}) == DONE
    assert client(lambda: 5).invoke({"op": "delete", "key": "x"})["ok"] is True
    assert client(lambda: 9_500).invoke({"op": "get", "key": "x"}) == {"ok": True, "value": None}
    servers.wait_until(lambda: set(servers.last_applied().values()) == {4})
    assert servers.servers["a"].latest_replies["c2"][0] == 9_500


class EndlessReplica:
    def __init__(self, head):
        self.head = head
        self.sent = 0
        self.finished = threading.Event()
        self.listener = socket.create_server((HOST, 0))
        self.address = (HOST, self.listener.getsockname()[1])
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        connection, _ = self.listener.accept()
        try:
            connection.recv(65536)
            connection.sendall(self.head)
            while self.sent < 100 * 10**6:
                connection.sendall(b"9" * 65536)
                self.sent += 65536
        except OSError:
            pass
        connection.close()
        self.finished.set()


@pytest.mark.parametrize("head", [b"HTTP/1.1 200 OK\r\n\r\n", b"HTTP/1.1 200 OK\r\nContent-Length: 100000000000\r\n\r\n"], ids=["no_length", "huge_length"])
def test_a_replica_that_sends_an_endless_answer_is_cut_off(replicas, head):
    fakes = replicas()
    endless = EndlessReplica(head)
    fakes.addresses["a"] = endless.address
    assert http_client(fakes, retry_seconds=10.0, timeout_seconds=10.0).invoke(SET_X) == DONE
    assert endless.finished.wait(timeout=10.0)
    endless.listener.close()
    assert endless.sent < 30 * 10**6


def test_a_result_as_large_as_a_request_can_carry_is_accepted(replicas):
    large = {"ok": True, "value": "\u00e9" * 160000}

    def behave(replica_id, signed, count):
        return reply_of(replica_id, signed, large)

    fakes = replicas(behave, behave, behave, behave)
    assert http_client(fakes, timeout_seconds=10.0).invoke({"op": "get", "key": "x"}) == large


def test_two_programs_of_one_client_take_turns_and_each_gets_its_own_answer(replicas, tmp_path):
    active = []
    overlaps = []

    def echo(replica_id, signed, count):
        if replica_id == "a":
            overlaps.append(len(active))
            active.append(signed)
            time.sleep(0.1)
            active.remove(signed)
        return reply_of(replica_id, signed, {"ok": True, "value": signed.message.operation["value"]})

    refusing_first = replicas(echo, echo, refusing, refusing)
    results = {}

    def program(number):
        client = http_client(refusing_first, TimestampFile(tmp_path / "timestamp", clock=lambda: 0), retry_seconds=5.0, timeout_seconds=10.0)
        results[number] = client.invoke({"op": "set", "key": "x", "value": number})

    threads = [threading.Thread(target=program, args=(number,)) for number in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert results == {number: {"ok": True, "value": number} for number in range(6)}
    assert overlaps == [0] * 6
    timestamps = [deserialize(body).message.timestamp for body in refusing_first.received["a"]]
    assert timestamps == [1, 2, 3, 4, 5, 6]


def test_a_client_that_gave_up_lets_the_next_one_in(replicas, tmp_path):
    fakes = replicas(refusing, refusing, refusing, refusing)
    with pytest.raises(TimeoutError):
        http_client(fakes, TimestampFile(tmp_path / "timestamp"), timeout_seconds=0.3).invoke(SET_X)
    assert http_client(replicas(), TimestampFile(tmp_path / "timestamp"), timeout_seconds=5.0).invoke(SET_X) == DONE


def test_a_client_keeps_its_connections_open_between_requests(replicas):
    fakes = replicas(keep_open=True)
    client = http_client(fakes)
    for _ in range(5):
        assert client.invoke(SET_X) == DONE
        time.sleep(0.05)
    assert fakes.counts() == {"a": 5, "b": 5, "c": 5, "d": 5}
    assert fakes.connections == {"a": 1, "b": 1, "c": 1, "d": 1}


def test_a_client_asks_again_over_another_connection_while_the_first_still_waits(replicas):
    fakes = replicas(hanging(0.5), hanging(0.5), honest, liar, keep_open=True)
    assert http_client(fakes).invoke(SET_X) == DONE
    assert fakes.counts()["a"] > 1
    assert fakes.connections["a"] == fakes.counts()["a"]


def test_a_connection_the_replica_closed_is_replaced_without_losing_the_request(replicas):
    fakes = replicas(keep_open=True)
    client = http_client(fakes, retry_seconds=5.0)
    assert client.invoke(SET_X) == DONE
    time.sleep(0.05)
    for idle in client.idle_connections.values():
        connection = idle.get_nowait()
        connection.sock.shutdown(socket.SHUT_RDWR)
        idle.put(connection)
    began = time.monotonic()
    assert client.invoke(SET_X) == DONE
    assert time.monotonic() - began < 2


def test_a_connection_with_an_unread_rest_is_not_used_again(replicas, monkeypatch):
    fakes = replicas(keep_open=True)
    monkeypatch.setattr("graft.pbft.client.http_client.MAX_REPLY_BYTES", 10)
    client = http_client(fakes, timeout_seconds=0.3)
    with pytest.raises(TimeoutError):
        client.invoke(SET_X)
    assert all(idle.empty() for idle in client.idle_connections.values())
