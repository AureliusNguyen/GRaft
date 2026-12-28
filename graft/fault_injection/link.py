import socket
import threading
import time

CHUNK_BYTES = 65536


class Link:
    def __init__(self, target):
        self.target = target
        self.delay_seconds = 0.0
        self.connected = threading.Event()
        self.connected.set()
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.address = self.listener.getsockname()

    def start(self):
        threading.Thread(target=self.accept_loop, daemon=True).start()

    def stop(self):
        self.listener.shutdown(socket.SHUT_RDWR)
        self.listener.close()
        self.connected.set()

    def cut(self):
        self.connected.clear()

    def heal(self):
        self.connected.set()

    def accept_loop(self):
        while True:
            try:
                source, _ = self.listener.accept()
            except OSError:
                return

            threading.Thread(target=self.carry, args=(source,), daemon=True).start()

    def carry(self, source):
        with source:
            try:
                destination = socket.create_connection(self.target)
            except OSError:
                return

            for connection in (source, destination):
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            with destination:
                answers = threading.Thread(target=self.copy, args=(destination, source), daemon=True)
                answers.start()
                self.copy(source, destination)
                answers.join()

    def copy(self, source, destination):
        try:
            while True:
                data = source.recv(CHUNK_BYTES)
                time.sleep(self.delay_seconds)
                self.connected.wait()

                if not data:
                    break

                destination.sendall(data)

            destination.shutdown(socket.SHUT_WR)
        except OSError:
            source.close()
            destination.close()