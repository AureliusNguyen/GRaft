import json
import threading
from http.server import BaseHTTPRequestHandler

from graft.http_server import HttpServer

MAX_BODY_BYTES = 10**6
IDLE_SECONDS = 30


def refusal(status, error):
    return status, {"ok": False, "error": error}, {}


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
        self.http_server = HttpServer((self.listen_host or host, port), self.make_handler())
        threading.Thread(target=self.http_server.serve_forever, daemon=True).start()

    def stop(self):
        self.http_server.shutdown()
        self.http_server.server_close()

    def respond(self, method, path, body, request_id=None):
        if method == "GET" and path == "/status":
            return 200, self.server.status, {}

        try:
            return self.respond_to_request(method, path, body, request_id)
        except TimeoutError:
            return refusal(504, "timeout")

    def respond_to_request(self, method, path, body, request_id):
        raise NotImplementedError

    def wait(self, future):
        try:
            return future.result(timeout=self.timeout_seconds)
        except TimeoutError:
            future.cancel()
            raise

    def make_handler(self):
        api = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = IDLE_SECONDS
            disable_nagle_algorithm = True

            def handle_any(self):
                body, refused = self.read_body()
                status, answer, headers = refused or api.respond(self.command, self.path, body, self.headers.get("Request-Id"))
                self.close_connection = self.close_connection or refused is not None
                payload = json.dumps(answer).encode()

                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                if self.close_connection:
                    self.send_header("Connection", "close")
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_PUT = do_DELETE = do_POST = handle_any

            def log_message(self, *args):
                pass

            def read_body(self):
                if "Transfer-Encoding" in self.headers:
                    return None, refusal(411, "the body needs a Content-Length")

                try:
                    length = int(self.headers.get("Content-Length", 0))
                except ValueError:
                    length = -1

                if length < 0:
                    return None, refusal(400, "bad Content-Length")

                if length > MAX_BODY_BYTES:
                    return None, refusal(413, "the body too large")

                try:
                    return self.rfile.read(length).decode(), None
                except Exception:
                    return None, refusal(400, "the body must be UTF-8 text")

        return Handler
