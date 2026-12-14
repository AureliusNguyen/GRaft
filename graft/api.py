import json
import math
import threading
from concurrent.futures import TimeoutError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

POLL_SECONDS = 0.02
OPERATIONS = {"GET": "get", "PUT": "set", "DELETE": "delete"}
MAX_BODY_BYTES = 10**6
MAX_NESTING_DEPTH = 32
MAX_REQUEST_ID_LENGTH = 100

def refuse_constant(name):
    raise ValueError(f"{name} is not a real number")

def depth_of(value):
    deepest = 0
    waiting = [(value, 0)]
    
    while waiting:
        item, depth = waiting.pop()
        
        if isinstance(item, dict):
            waiting.extend((child, depth + 1) for child in item.values())
            depth += 1
        elif isinstance(item, list):
            waiting.extend((child, depth + 1) for child in item)
            depth += 1
            
        deepest = max(deepest, depth)
        
    return deepest

def finite_number(text):
    number = float(text)

    if not math.isfinite(number):
        raise ValueError(f"{text} is too large to be a number")

    return number

def parse_json(text):
    return json.loads(text, parse_constant=refuse_constant, parse_float=finite_number)

def parse_value(body):
    value = parse_json(body)

    if depth_of(value) > MAX_NESTING_DEPTH:
        raise ValueError("the value is nested too deep")

    return value

class ClientApi:
    def __init__(self, server, node_id, addresses, timeout_seconds=5.0, listen_host=None):
        self.server = server
        self.node_id = node_id
        self.addresses = dict(addresses)
        self.timeout_seconds = timeout_seconds
        self.listen_host = listen_host
        self.http_server = None

    def start(self):
        host, port = self.addresses[self.node_id]
        host, port = self.addresses[self.node_id]
        self.http_server = ThreadingHTTPServer((self.listen_host or host, port), self.make_handler())
        threading.Thread(target=self.http_server.serve_forever, daemon=True).start()

    def stop(self):
        self.http_server.shutdown()
        self.http_server.server_close()

    def respond(self, method, path, body, request_id=None):
        if method == "GET" and path == "/status":
            return 200, self.server.status, {}

        parts = path.split("/")
        is_member_path = len(parts) == 3 and parts[0] == "" and parts[1] == "members" and parts[2] != ""
        
        if is_member_path and method in ("PUT", "DELETE"):
            node_id = unquote(parts[2])
            future = self.server.add_member(node_id) if method == "PUT" else self.server.remove_member(node_id)
            return self.wait(future, path)
        
        is_key_path = len(parts) == 3 and parts[0] == "" and parts[1] == "kv" and parts[2] != ""

        if not is_key_path or method not in OPERATIONS:
            return 404, {"ok": False, "error": "not_found"}, {}

        command = {"op": OPERATIONS[method], "key": unquote(parts[2])}

        if method == "PUT":
            try:
                command["value"] = parse_value(body)
            except (ValueError, RecursionError):
                return 400, {"ok": False, "error": "the body must be JSON"}, {}
        
        if method != "GET" and request_id is not None:
            if not 1 <= len(request_id) <= MAX_REQUEST_ID_LENGTH:
                return 400, {"ok": False, "error": "bad Request-Id"}, {}
        
            command["request_id"] = request_id
            
        return self.run(command, path)

    def run(self, command, path):
        future = self.server.read(command) if command["op"] == "get" else self.server.submit(command)
        return self.wait(future, path)
    
    def wait(self, future, path):
        try:
            result = future.result(timeout=self.timeout_seconds)
        except TimeoutError:
            future.cancel()
            return 504, {"ok": False, "error": "timeout"}, {}
        
        if result["ok"]:
            return 200, result, {}

        leader = result.get("leader")

        if result.get("error") == "not_leader" and leader in self.addresses:
            host, port = self.addresses[leader]
            return 307, result, {"Location": f"http://{host}:{port}{path}"}
        
        if result.get("error") == "configuration_refused":
            return 409, result, {}

        return 503, result, {}

    def make_handler(self):
        api = self

        class Handler(BaseHTTPRequestHandler):
            def handle_any(self):
                body, refusal = self.read_body()
                status, answer, headers = refusal or api.respond(self.command, self.path, body, self.headers.get("Request-Id"))
                self.close_connection = True
                payload = json.dumps(answer).encode()

                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_PUT = do_DELETE = do_POST = handle_any

            def log_message(self, *args):
                pass
            
            def read_body(self):
                try:
                    length = int(self.headers.get("Content-Length", 0))
                except ValueError:
                    length = -1
                    
                if length < 0:
                    return None, (400, {"ok": False, "error": "bad Content-Length"}, {})

                if length > MAX_BODY_BYTES:
                    return None, (413, {"ok": False, "error": "the body too large"}, {})

                try:
                    return self.rfile.read(length).decode(), None
                except Exception as e:
                    return None, (400, {"ok": False, "error": "the body must be UTF-8 text"}, {})
            
        return Handler
    
    