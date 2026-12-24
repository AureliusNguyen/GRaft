from urllib.parse import unquote

from graft.api import ClientApi, refusal
from graft.serialization import MAX_NESTING_DEPTH, depth_of, parse_json

OPERATIONS = {"GET": "get", "PUT": "set", "DELETE": "delete"}
MAX_REQUEST_ID_LENGTH = 100


def parse_value(body):
    value = parse_json(body)

    if depth_of(value) > MAX_NESTING_DEPTH:
        raise ValueError("the value is nested too deep")

    return value


def parse_path(path):
    parts = path.split("/")

    if len(parts) != 3 or parts[0] != "" or parts[2] == "":
        return None, None

    return parts[1], unquote(parts[2])


class RaftApi(ClientApi):
    def respond_to_request(self, method, path, body, request_id):
        collection, name = parse_path(path)

        if collection == "members" and method in ("PUT", "DELETE"):
            return self.change_members(method, name, path)

        if collection == "kv" and method in OPERATIONS:
            return self.run_command(method, name, path, body, request_id)

        return refusal(404, "not_found")

    def change_members(self, method, node_id, path):
        future = self.server.add_member(node_id) if method == "PUT" else self.server.remove_member(node_id)

        return self.answer(self.wait(future), path)

    def run_command(self, method, key, path, body, request_id):
        command = {"op": OPERATIONS[method], "key": key}

        if method == "GET":
            return self.answer(self.wait(self.server.read(command)), path)

        if method == "PUT":
            try:
                command["value"] = parse_value(body)
            except (ValueError, RecursionError):
                return refusal(400, "the body must be JSON")

        if request_id is not None:
            if not 1 <= len(request_id) <= MAX_REQUEST_ID_LENGTH:
                return refusal(400, "bad Request-Id")

            command["request_id"] = request_id

        return self.answer(self.wait(self.server.submit(command)), path)

    def answer(self, result, path):
        if result["ok"]:
            return 200, result, {}

        leader = result.get("leader")

        if result.get("error") == "not_leader" and leader in self.addresses:
            host, port = self.addresses[leader]
            return 307, result, {"Location": f"http://{host}:{port}{path}"}

        if result.get("error") == "configuration_refused":
            return 409, result, {}

        return 503, result, {}
