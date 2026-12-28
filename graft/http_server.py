from http.server import ThreadingHTTPServer


class HttpServer(ThreadingHTTPServer):
    request_queue_size = 128
