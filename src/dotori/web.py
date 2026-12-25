"""Gets a picture from a public address of the web.

Whoever names the address makes this Mac send the request. So it must not reach what only this Mac
can: its own servers, the router, other machines at home. That is checked for each connection, so
after each redirect too."""

import socket
import time
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from ipaddress import ip_address
from typing import Any
from urllib import request
from urllib.error import URLError
from urllib.parse import quote

LARGEST = 32 << 20  # bytes of all pictures of a request
SECONDS = 60  # for all of them


def is_public(address: str) -> bool:
    ip = ip_address(address)
    return (getattr(ip, "ipv4_mapped", None) or ip).is_global


def dial(address: tuple[str, int], timeout: float, _: Any = None) -> socket.socket:
    """`socket.create_connection`, to public addresses only. It connects to the very address that
    was checked: a name may lead elsewhere when it is looked up again."""
    found = [to[0] for *_, to in socket.getaddrinfo(*address, type=socket.SOCK_STREAM)]
    if not all(is_public(str(ip)) for ip in found):
        raise OSError("it is not a public address")
    error = OSError("it has no address")
    for ip in found:
        try:
            return socket.create_connection((ip, address[1]), timeout)
        except OSError as failed:
            error = failed
    raise error


class Plain(HTTPConnection):
    def __init__(self, *args: Any, **more: Any) -> None:
        super().__init__(*args, **more)
        self._create_connection = dial


class Secure(HTTPSConnection):
    def __init__(self, *args: Any, **more: Any) -> None:
        super().__init__(*args, **more)
        self._create_connection = dial


class PlainHandler(request.HTTPHandler):
    def http_open(self, req: request.Request) -> Any:
        return self.do_open(Plain, req)


class SecureHandler(request.HTTPSHandler):
    def https_open(self, req: request.Request) -> Any:
        return self.do_open(Secure, req)


def get(url: str, most: int = LARGEST, end: float | None = None) -> bytes:
    """The file at `url`, of up to `most` bytes and before the time `end`. A ValueError says why it
    cannot be had."""
    # Not `build_opener`: that also knows files, FTP and proxies, which would hide the address.
    opener = request.OpenerDirector()
    for handler in (
        PlainHandler,
        SecureHandler,
        request.HTTPRedirectHandler,
        request.HTTPErrorProcessor,
        request.HTTPDefaultErrorHandler,
        request.UnknownHandler,
    ):
        opener.add_handler(handler())
    end, data = end or time.monotonic() + SECONDS, bytearray()
    # Letters such as 도 may stand in an address as they are, but not in a request.
    asked = quote(url, safe="%/:=&?~#+!$,;'@()*[]")
    try:
        if time.monotonic() > end:
            raise OSError(f"it takes longer than {SECONDS} seconds")
        # some servers refuse the name Python gives itself
        named = request.Request(asked, headers={"User-Agent": "picture-reader/1.0"})
        with opener.open(named, timeout=10) as answer:
            while piece := answer.read1(1 << 16):
                data += piece
                if len(data) > most:
                    raise OSError(f"more than {LARGEST >> 20} MB")
                if time.monotonic() > end:
                    raise OSError(f"it takes longer than {SECONDS} seconds")
    except (OSError, HTTPException, ValueError) as error:
        why = error.reason if type(error) is URLError else error
        raise ValueError(f"cannot get the picture from the web: {why}") from None
    return bytes(data)
