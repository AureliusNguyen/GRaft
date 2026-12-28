import http.client
import queue
import threading
from http.server import BaseHTTPRequestHandler

from graft.http_server import HttpServer
from graft.transport.base import Transport
from graft.transport.http_json.serde import serialize, deserialize

SEND_TIMEOUT_SECONDS = 0.5
OUTBOX_SIZE = 1000
POLL_SECONDS = 0.02
PATH = "/message"

class HttpJsonTransport(Transport):
    def __init__(self, node_id, addresses, listen_host=None):
        self.node_id = node_id
        self.addresses = dict(addresses)
        self.listen_host = listen_host
        self.inbox = queue.Queue()
        self.outboxes = {
            peer: queue.Queue(maxsize=OUTBOX_SIZE)
            for peer in addresses
            if peer != node_id
        }        
        self.http_server = None
        self.running = False
        
    def start(self):
        self.running = True
        host, port = self.addresses[self.node_id]
        self.http_server = HttpServer((self.listen_host or host, port), self.make_handler())
        threading.Thread(target=self.http_server.serve_forever, args=(POLL_SECONDS, ), daemon=True).start()

        for peer in self.outboxes:
            threading.Thread(target=self.send_loop, args=(peer,), daemon=True).start()
            
    def stop(self):
        self.running = False
        self.http_server.shutdown()
        self.http_server.server_close()
            
    def send_to(self, receiver, message):
        outbox = self.outboxes.get(receiver)

        if not self.running or outbox is None:
            return

        try:
            outbox.put_nowait(message)
        except queue.Full:
            pass
            
    def receive(self):
        messages = []
        
        while True:
            try:
                messages.append(self.inbox.get_nowait())
            except queue.Empty:
                return messages
            
    
    def make_handler(self):
        transport = self
        
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                if not transport.running:
                    self.send_error(503)
                    return

                if self.path != PATH:
                    self.send_error(404)
                    return
                
                body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
                
                try:
                    message = deserialize(body)
                    transport.inbox.put(message)
                    transport.on_arrival()
                except (ValueError, RecursionError):
                    self.send_error(400)
                    return
                
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
                
            def log_message(self, *args):
                pass
        
        return Handler
    
    def send_loop(self, peer):
        host, port = self.addresses[peer]
        outbox = self.outboxes[peer]
        connection = http.client.HTTPConnection(host, port, timeout=SEND_TIMEOUT_SECONDS)
        
        while self.running:
            try:
                message = outbox.get(timeout=SEND_TIMEOUT_SECONDS)
            except queue.Empty:
                continue
            
            try:
                connection.request("POST", PATH, body=serialize(message))
                connection.getresponse().read()
            except (OSError, http.client.HTTPException, TypeError, ValueError):
                connection.close()

        connection.close()
