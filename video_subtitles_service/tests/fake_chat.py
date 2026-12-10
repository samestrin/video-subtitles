"""
video_subtitles_service/tests/fake_chat.py - a local OpenAI-compatible chat server.

It answers POST /v1/chat/completions on a free port and records each request's
JSON body and Authorization header. `respond(cues, request_no)` returns the
`translations` list for the cues of one request (the default prefixes each
cue's text with "EN "); it can return a (status, raw body) pair instead to
answer with an error. The server can also stall before answering, so the
service's timeout path is tested over a real socket.

The demo gateway is one base URL for speech-to-text and chat, so the server
also answers POST /v1/audio/transcriptions with `stt_reply`, without
recording it or stalling.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def echo(cues, request_no):
    return [{"id": c["id"], "text": "EN " + c["text"]} for c in cues]


class FakeChat:
    def __init__(self, stt_reply, respond=echo, stall=0.0):
        self.stt_reply = stt_reply
        self.respond = respond
        self.stall = stall  # seconds to wait before answering
        self.requests = []
        self.released = threading.Event()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                raw_body = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path.endswith("/audio/transcriptions"):
                    self.answer(200, json.dumps(server.stt_reply))
                    return
                body = json.loads(raw_body)
                payload = json.loads(body["messages"][-1]["content"])
                server.requests.append({"path": self.path, "authorization": self.headers.get("Authorization"),
                                        "body": body, "payload": payload})
                if server.stall:
                    server.released.wait(server.stall)
                answer = server.respond(payload["cues"], len(server.requests))
                if isinstance(answer, tuple):
                    status, raw = answer
                else:
                    content = json.dumps({"translations": answer})
                    status, raw = 200, json.dumps({"choices": [{"message": {"content": content}}]})
                self.answer(status, raw)

            def answer(self, status, raw):
                data = raw.encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass  # the client gave up (timeout test)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.released.set()  # let a stalled handler finish before shutdown
        self.httpd.shutdown()
        self.httpd.server_close()
