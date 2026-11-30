"""Loopback UI, with direct links to the verified local PDF and the university."""

import asyncio
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import urlsplit

from .answers import ask
from .corpus import CATALOG, DOCS, pdf_path, url


def make_server(engine, home, port=8765, crew=False):
    if not 0 <= port <= 65535:
        raise ValueError("포트 번호는 0~65535 사이여야 합니다.")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, kind, data):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def json(self, status, value):
            self.reply(
                status,
                "application/json; charset=utf-8",
                json.dumps(value, ensure_ascii=False).encode(),
            )

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self.reply(
                    200,
                    "text/html; charset=utf-8",
                    files(__package__).joinpath("search.html").read_bytes(),
                )
            elif path == "/api/sources":
                self.json(
                    200,
                    {
                        "edition": CATALOG["edition"],
                        "crew": crew,
                        "chunks": len(engine.chunks),
                        "documents": [
                            {**d, "url": url(d["id"])} for d in DOCS.values()
                        ],
                    },
                )
            elif match := re.fullmatch(r"/pdf/([a-zA-Z0-9_-]+)\.pdf", path):
                doc = DOCS.get(match[1])
                if doc and pdf_path(home, doc).is_file():
                    self.reply(200, "application/pdf", pdf_path(home, doc).read_bytes())
                else:
                    self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/api/ask":
                return self.send_error(404)
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers.get("Host", ""):
                return self.send_error(403)
            if self.headers.get_content_type() != "application/json":
                return self.send_error(415)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16000:
                    return self.send_error(413)
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict) or not isinstance(
                    body.get("question"), str
                ):
                    raise ValueError("질문을 입력해 주세요.")
                answer = asyncio.run(ask(engine, body["question"], crew=crew))
                self.json(200, answer)
            except (TypeError, ValueError) as exc:
                self.json(400, {"error": str(exc)})
            except (OSError, RuntimeError):
                self.json(
                    503,
                    {
                        "error": "질의 처리를 완료하지 못했습니다. 터미널 설정과 색인 상태를 확인해 주세요."
                    },
                )

        def log_message(self, fmt, *args):
            return  # Do not persist research questions in server logs.

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(engine, home, port, crew):
    with make_server(engine, home, port, crew) as server:
        print(f"http://127.0.0.1:{server.server_port}  ·  종료 Ctrl+C", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
