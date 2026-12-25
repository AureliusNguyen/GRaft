import http.client
import itertools
import json
import time
import uuid
from urllib.parse import quote

METHODS = {"get": "GET", "set": "PUT", "delete": "DELETE"}
ATTEMPT_SECONDS = 1.0
OPERATION_SECONDS = 10.0
RETRY_SECONDS = 0.05


class RecordingClient:
    def __init__(self, client_id, addresses, history, attempt_seconds=ATTEMPT_SECONDS, operation_seconds=OPERATION_SECONDS):
        self.client_id = client_id
        self.addresses = list(addresses)
        self.history = history
        self.attempt_seconds = attempt_seconds
        self.operation_seconds = operation_seconds

    def invoke(self, command):
        operation_id = self.history.invoke(self.client_id, command)
        request_id = str(uuid.uuid4())
        deadline = time.monotonic() + self.operation_seconds

        for address in itertools.cycle(self.addresses):
            if time.monotonic() >= deadline:
                return None

            result = self.attempt(address, command, request_id)

            if result is not None:
                self.history.complete(operation_id, result)
                return result

            time.sleep(RETRY_SECONDS)

    def attempt(self, address, command, request_id):
        connection = http.client.HTTPConnection(*address, timeout=self.attempt_seconds)
        body = json.dumps(command["value"]) if command["op"] == "set" else None
        path = f"/kv/{quote(command['key'], safe='')}"

        try:
            connection.request(METHODS[command["op"]], path, body=body, headers={"Request-Id": request_id})
            response = connection.getresponse()
            result = json.loads(response.read())
        except (OSError, http.client.HTTPException, ValueError):
            return None
        finally:
            connection.close()

        if response.status == 200:
            return result
        else:
            return None