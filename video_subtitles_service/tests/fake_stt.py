"""
video_subtitles_service/tests/fake_stt.py - a local OpenAI-compatible speech-to-text server.

Like FakeSTTServer in test_video_subtitles.py, it answers
POST /v1/audio/transcriptions on a free port and records what was uploaded and
the Authorization header. It can also answer with an error status and body, or
stall before answering, so the service's error and timeout paths are tested
over a real socket.
"""

import json
import threading
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeSTT:
    def __init__(self, reply=None, status=200, body=None, stall=0.0):
        self.reply = reply
        self.status = status
        self.body = body  # raw text sent instead of the JSON reply (error bodies)
        self.stall = stall  # seconds to wait before answering
        self.requests = []
        self.released = threading.Event()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                head = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode()
                message = BytesParser(policy=HTTP).parsebytes(head + raw)
                seen = {"path": self.path, "authorization": self.headers.get("Authorization"), "fields": {}}
                for part in message.iter_parts():
                    if part.get_filename() is not None:
                        seen["filename"] = part.get_filename()
                        seen["content_type"] = part.get_content_type()
                        seen["data"] = part.get_payload(decode=True)
                    else:
                        name = part.get_param("name", header="content-disposition")
                        seen["fields"].setdefault(name, []).append(part.get_payload(decode=True).decode())
                server.requests.append(seen)
                if server.stall:
                    server.released.wait(server.stall)
                payload = (server.body if server.body is not None else json.dumps(server.reply)).encode()
                try:
                    self.send_response(server.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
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
