"""Run python -m examples.http_service. Only a temporary loopback service is contacted."""

import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import resta
from resta.adapters import HTTPService

from .quickstart import QUESTION, DemoEncoder, answer, demo_budget, make_pool


class Handler(BaseHTTPRequestHandler):
    """This handler is just a local fixture, not a production server."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, payload))
        if self.path == "/retrieve":
            pool = make_pool()
            result = {
                "triples": [line[1:-1].split("><") for line in pool.triples],
                "relation_scores": dict(pool.relation_scores),
            }
        elif self.path == "/generate":
            result = {"answer": answer(payload["question"], payload["context"])}
        else:
            self.send_error(404)
            return
        data = json.dumps(result).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@contextmanager
def demo_service():
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.calls = []
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            yield f"http://localhost:{server.server_port}", server.calls
        finally:
            server.shutdown()
            thread.join()


def main():
    with demo_service() as (url, calls):
        service = HTTPService(url)
        rag = resta.register(
            "generic",
            service,
            encoder=DemoEncoder(),
            acp=demo_budget,
            count_tokens=len,
            generate=service.generate,
        )
        result, info = rag.query(QUESTION, details=True)
        print("Local demo with a test predictor and a character counter")
        print(" -> ".join(path for path, _ in calls))
        print("Evidence sent to the generator:")
        print(info.text)
        print("Answer:", result)


if __name__ == "__main__":
    main()
