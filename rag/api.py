"""HTTP API on stdlib http.server: GET /health, POST /ask."""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.embed import TfIdf
from rag.store import Store

MAX_BODY = 1_000_000  # bytes; a question longer than that is abuse, not input


class Handler(BaseHTTPRequestHandler):
    store = None
    tfidf = None

    def _send(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/ask":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY:
            self._send(400, {"error": 'expected JSON body {"question": "..."}'})
            return
        try:
            question = json.loads(self.rfile.read(length))["question"]
            if not isinstance(question, str) or not question.strip():
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self._send(400, {"error": 'expected JSON body {"question": "..."}'})
            return

        hits = self.store.search(self.tfidf.transform(question), k=5)
        hits = [(score, text, doc_id) for score, text, doc_id in hits if score > 0]
        self._send(200, {
            "answer_parts": [text for _, text, _ in hits],
            "sources": [
                {"doc_id": doc_id, "score": round(score, 4)}
                for score, _, doc_id in hits
            ],
        })

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rag.api")
    parser.add_argument("db", help="path to the SQLite database")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)

    Handler.store = Store(args.db)
    Handler.tfidf = TfIdf().fit(text for _, text in Handler.store.texts())
    server = HTTPServer((args.host, args.port), Handler)  # single-threaded: sqlite stays on one thread
    print(f"listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
