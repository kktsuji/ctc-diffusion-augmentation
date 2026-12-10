"""The BloodMNIST download resumes after a dropped connection and checks the MD5."""

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts import prepare_bloodmnist as pb

PAYLOAD = bytes(range(256)) * 400  # 102,400 bytes


class Handler(BaseHTTPRequestHandler):
    calls: list = []

    def do_GET(self):  # noqa: N802
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.removeprefix("bytes=").rstrip("-"))
        body = PAYLOAD[start:]
        Handler.calls.append(start)
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if (
            len(Handler.calls) == 1
        ):  # first request: send part of the body, then drop the connection
            self.wfile.write(body[:30000])
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.mark.unit
def test_download_resumes_and_checks_md5(tmp_path, monkeypatch):
    Handler.calls = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setattr(pb, "URL", f"http://127.0.0.1:{server.server_port}/x.npz")
        monkeypatch.setattr(pb, "MD5", hashlib.md5(PAYLOAD).hexdigest())
        monkeypatch.setattr(pb.time, "sleep", lambda s: None)
        npz = tmp_path / "x.npz"
        pb.download(npz)
        assert npz.read_bytes() == PAYLOAD
        assert Handler.calls[0] == 0 and Handler.calls[1] == 30000
        assert not npz.with_suffix(".part").exists()
    finally:
        server.shutdown()


@pytest.mark.unit
def test_download_rejects_wrong_md5(tmp_path, monkeypatch):
    Handler.calls = [None]  # no dropped connection
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setattr(pb, "URL", f"http://127.0.0.1:{server.server_port}/x.npz")
        monkeypatch.setattr(pb, "MD5", "0" * 32)
        with pytest.raises(SystemExit, match="MD5 mismatch"):
            pb.download(tmp_path / "x.npz")
        assert not (tmp_path / "x.part").exists()
    finally:
        server.shutdown()
