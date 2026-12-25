"""Small HTTP servers that answer /kv the way a test tells them to."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeNode:
    def __init__(self, answer):
        self.requests = []
        node = self

        class Handler(BaseHTTPRequestHandler):
            def handle_any(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
                request = (self.command, self.path, body, self.headers.get("Request-Id"))
                node.requests.append(request)
                status, payload = answer(*request)
                payload = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except OSError:
                    pass

            do_GET = do_PUT = do_DELETE = handle_any

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.server.block_on_close = False
        self.address = self.server.server_address
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class OneMachine:
    def __init__(self):
        self.lock = threading.Lock()
        self.data = {}

    def answer(self, method, path, body, request_id):
        with self.lock:
            if method == "GET":
                return 200, {"ok": True, "value": self.data.get(path)}
            if method == "PUT":
                self.data[path] = json.loads(body)
                return 200, {"ok": True, "value": self.data[path]}
            return 200, {"ok": True, "value": self.data.pop(path, None)}
