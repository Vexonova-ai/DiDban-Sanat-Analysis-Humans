"""HTTP client and local dashboard lifecycle helpers for test-only use."""

import http.client
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Thread

from src.pipeline.dashboard import DashboardServer, JobManager


@contextmanager
def serve_dashboard(manager: JobManager) -> Iterator[DashboardServer]:
    server = DashboardServer(0, manager, [{"name": "test", "ready": True}])
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        yield server
    finally:
        manager.cancel.set()
        if manager.thread:
            manager.thread.join(10)
        server.shutdown()
        server.server_close()
        thread.join()


def request(server, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def credentials(server):
    code, headers, body = request(server, "GET", "/")
    assert code == 200 and b"DiDban | Human analytics" in body
    return {
        "Cookie": headers["Set-Cookie"].split(";")[0],
        "Origin": server.origin,
        "X-Requested-With": "DiDban",
    }
