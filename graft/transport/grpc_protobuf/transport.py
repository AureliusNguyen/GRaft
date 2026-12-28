import queue
import threading
from concurrent import futures

import grpc

from graft.transport.grpc_protobuf import raft_pb2, raft_pb2_grpc
from graft.transport.base import Transport
from graft.transport.grpc_protobuf.serde import from_envelope, to_envelope

SEND_TIMEOUT_SECONDS = 0.5
OUTBOX_SIZE = 1000
SERVER_THREADS = 8
MAX_MESSAGE_BYTES = 64 * 1024 * 1024

SERVER_OPTIONS = [
    ("grpc.so_reuseport", 0),
    ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
]

CHANNEL_OPTIONS = [
    ("grpc.initial_reconnect_backoff_ms", 100),
    ("grpc.min_reconnect_backoff_ms", 100),
    ("grpc.max_reconnect_backoff_ms", 500),
]


class Receiver(raft_pb2_grpc.RaftServicer):
    def __init__(self, transport):
        self.transport = transport

    def Deliver(self, envelope, context):
        try:
            self.transport.inbox.put(from_envelope(envelope))
            self.transport.on_arrival()
        except (ValueError, RecursionError) as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))

        return raft_pb2.Delivered()


class GrpcTransport(Transport):
    def __init__(self, node_id, addresses, listen_host=None):
        self.node_id = node_id
        self.addresses = dict(addresses)
        self.listen_host = listen_host
        self.inbox = queue.Queue()
        self.outboxes = {peer: queue.Queue(maxsize=OUTBOX_SIZE) for peer in addresses if peer != node_id}
        self.grpc_server = None
        self.running = False

    def start(self):
        host, port = self.addresses[self.node_id]
        self.grpc_server = grpc.server(futures.ThreadPoolExecutor(max_workers=SERVER_THREADS), options=SERVER_OPTIONS)
        raft_pb2_grpc.add_RaftServicer_to_server(Receiver(self), self.grpc_server)
        self.grpc_server.add_insecure_port(f"{self.listen_host or host}:{port}")
        self.grpc_server.start()
        self.running = True

        for peer in self.outboxes:
            threading.Thread(target=self.send_loop, args=(peer,), daemon=True).start()

    def stop(self):
        self.running = False
        self.grpc_server.stop(0).wait()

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

    def send_loop(self, peer):
        host, port = self.addresses[peer]
        outbox = self.outboxes[peer]

        with grpc.insecure_channel(f"{host}:{port}", options=CHANNEL_OPTIONS) as channel:
            deliver = raft_pb2_grpc.RaftStub(channel).Deliver

            while self.running:
                try:
                    message = outbox.get(timeout=SEND_TIMEOUT_SECONDS)
                except queue.Empty:
                    continue

                try:
                    deliver(to_envelope(message), timeout=SEND_TIMEOUT_SECONDS)
                except (grpc.RpcError, TypeError, ValueError):
                    pass