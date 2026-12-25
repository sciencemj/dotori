"""Pictures from the web, with a server on this Mac in its place."""

import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from dotori import web


class Handler(BaseHTTPRequestHandler):
    asked: list[str] = []

    def do_GET(self) -> None:
        self.asked.append(self.path)
        if self.path.startswith("/to/"):
            self.send_response(302)
            self.send_header("Location", self.path.removeprefix("/to/"))
            self.end_headers()
        elif self.path == "/gone":
            self.send_error(404)
        else:
            self.send_response(200)
            self.end_headers()
            for _ in range(10):
                self.wfile.write(b"x" * 100)
                time.sleep(0.05 if self.path == "/slow" else 0)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def site() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    Handler.asked.clear()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_only_public_addresses_are_asked(site: str, monkeypatch: pytest.MonkeyPatch):
    for address in ("127.0.0.1", "::1", "::ffff:127.0.0.1", "10.0.0.1", "192.168.0.1", "0.0.0.0"):
        assert not web.is_public(address)
    for address in ("169.254.169.254", "100.64.0.1", "fe80::1%en0", "fd00::1"):
        assert not web.is_public(address)
    assert web.is_public("8.8.8.8") and web.is_public("2606:4700::1111")
    for url in (site, site.replace("127.0.0.1", "localhost")):
        with pytest.raises(ValueError, match="web: it is not a public address"):
            web.get(f"{url}/a")
    assert Handler.asked == []

    first = iter([True])  # a public page that leads home
    monkeypatch.setattr(web, "is_public", lambda _: next(first, False))
    with pytest.raises(ValueError, match="not a public address"):
        web.get(f"{site}/to/{site}/a")
    assert Handler.asked == [f"/to/{site}/a"]


def test_a_file_and_what_can_go_wrong(site: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(web, "is_public", lambda _: True)
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")  # not used: it would hide the address
    assert web.get(f"{site}/도토리.jpg?a=1&b=%20") == b"x" * 1000
    assert Handler.asked == ["/%EB%8F%84%ED%86%A0%EB%A6%AC.jpg?a=1&b=%20"]
    assert web.get(f"{site}/to/{site}/a") == b"x" * 1000
    for path, why in (
        ("gone", "404"),
        ("to/file:///etc/passwd", "file"),
        ("to/ftp://127.0.0.1/a", "ftp"),
    ):
        with pytest.raises(ValueError, match=why):
            web.get(f"{site}/{path}")
    with pytest.raises(ValueError, match="more than"):
        web.get(f"{site}/a", most=999)
    for path in ("a", "slow"):  # no time left at all, or not enough
        Handler.asked.clear()
        with pytest.raises(ValueError, match="longer"):
            web.get(f"{site}/{path}", end=time.monotonic() + (0.1 if path == "slow" else -1))
        assert Handler.asked == (["/slow"] if path == "slow" else [])
    for wrong in (
        "http://",
        "http://[",
        "http://a b/",
        "http://127.0.0.1:x/",
        "http://no.invalid/",
    ):
        with pytest.raises(ValueError):
            web.get(wrong)
