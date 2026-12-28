import http.client
import queue
import threading
import time

from graft.api import MAX_BODY_BYTES
from graft.pbft.api import REQUEST_PATH
from graft.transport.http_json.serde import deserialize, serialize

RETRY_SECONDS = 1.0
TIMEOUT_SECONDS = 30.0
MAX_REPLY_BYTES = 4 * MAX_BODY_BYTES

class HttpClient:
    def __init__(self, client, addresses, timestamps, retry_seconds=RETRY_SECONDS, timeout_seconds=TIMEOUT_SECONDS):
        self.client = client
        self.addresses = dict(addresses)
        self.timestamps = timestamps
        self.retry_seconds = retry_seconds
        self.timeout_seconds = timeout_seconds
        self.idle_connections = {address: queue.SimpleQueue() for address in self.addresses.values()}

    def invoke(self, operation):
        with self.timestamps.locked():
            return self.invoke_alone(operation)
        
    def invoke_alone(self, operation):
        signed = self.client.request(operation, self.timestamps.next_timestamp())
        body = serialize(signed)
        replies = queue.Queue()
        deadline = time.monotonic() + self.timeout_seconds
        
        while time.monotonic() < deadline:
            self.send_to_all(body, replies)
            result = self.wait_for_result(replies, min(deadline, time.monotonic() + self.retry_seconds))
            
            if result is not None:
                return result

        raise TimeoutError(f"No result was accepted for {operation!r}")
    
    def send_to_all(self, body, replies):
        for address in self.addresses.values():
            threading.Thread(target=self.send, args=(address, body, replies), daemon=True).start()

    def send(self, address, body, replies):
        try:
            payload = self.ask(address, body)

            if payload is not None:
                replies.put(deserialize(payload.decode()))
        except (OSError, http.client.HTTPException, ValueError, RecursionError):
            pass

    def ask(self, address, body) -> bytes | None:
        try:
            return self.ask_over(self.idle_connections[address].get_nowait(), address, body)
        except (queue.Empty, OSError, http.client.HTTPException):
            return self.ask_over(http.client.HTTPConnection(*address, timeout=self.timeout_seconds), address, body)

    def ask_over(self, connection, address, body) -> bytes | None:
        try:
            connection.request("POST", REQUEST_PATH, body=body)
            response = connection.getresponse()
            payload = response.read(MAX_REPLY_BYTES + 1)
        except (OSError, http.client.HTTPException):
            connection.close()
            raise

        if len(payload) > MAX_REPLY_BYTES:
            connection.close()
            return None

        self.idle_connections[address].put(connection)

        return payload if response.status == 200 else None

    def wait_for_result(self, replies, until):
        while (remaining := until - time.monotonic()) > 0:
            try:
                self.client.handle_reply(replies.get(timeout=remaining))
            except queue.Empty:
                return None

            if self.client.accepted_result() is not None:
                return self.client.accepted_result()

        return None