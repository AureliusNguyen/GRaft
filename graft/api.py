import json
import threading
from concurrent.futures import TimeoutError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

POLL_SECONDS = 0.02
OPERATIONS = {"GET": "get", "PUT": "set", "DELETE": "delete"}


class ClientApi:
    def __init__(self, server, node_id, addresses, timeout_seconds=5.0):
        self.server = server
        self.node_id = node_id
        self.addresses = dict(addresses)
        self.timeout_seconds = timeout_seconds
        self.http_server = None

    def start(self):
        self.http_server = ThreadingHTTPServer(self.addresses[self.node_id], self.make_handler())
        threading.Thread(target=self.http_server.serve_forever, daemon=True).start()

    def stop(self):
        self.http_server.shutdown()
        self.http_server.server_close()

    def respond(self, method, path, body):
        if method == "GET" and path == "/status":
            return 200, self.server.status, {}

        parts = path.split("/")
        is_key_path = len(parts) == 3 and parts[0] == "" and parts[1] == "kv" and parts[2] != ""

        if not is_key_path or method not in OPERATIONS:
            return 404, {"ok": False, "error": "not_found"}, {}

        command = {"op": OPERATIONS[method], "key": unquote(parts[2])}

        if method == "PUT":
            try:
                command["value"] = json.loads(body)
            except ValueError:
                return 400, {"ok": False, "error": "the body must be JSON"}, {}
            
        return self.run(command, path)

    def run(self, command, path):
        future = self.server.submit(command)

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

        return 503, result, {}

    def make_handler(self):
        api = self

        class Handler(BaseHTTPRequestHandler):
            def handle_any(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
                status, answer, headers = api.respond(self.command, self.path, body)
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

        return Handler