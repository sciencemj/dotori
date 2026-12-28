"""The coding agent pi (https://pi.dev) with this model:   dotori pi"""

import json
import os
import signal
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext, redirect_stderr
from http.client import HTTPConnection, HTTPException
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from dotori import history, settings
from dotori.server import MODEL, opened

EXTENSION = Path(__file__).with_name("pi.js")
KEY = "DOTORI_API_KEY"  # in the environment of pi
# pi's levels of thinking and what it sends for them; it does not offer those with None. Without
# "off" it would send nothing for that, and the server take the level of its settings.
LEVELS = {
    "off": "none",
    "minimal": None,
    "low": "low",
    "medium": None,
    "high": "high",
    "xhigh": "xhigh",
}


def host(args: Any) -> str:
    return "127.0.0.1" if args.host == "0.0.0.0" else args.host


def there(args: Any) -> int:
    """The longest conversation of the dotori that answers there already; 0: there is none."""
    server = HTTPConnection(host(args), args.port, timeout=2)
    try:
        server.request("GET", "/v1/models", headers={"Authorization": f"Bearer {args.api_key}"})
        model = json.load(server.getresponse())["data"][0]
        if model["owned_by"] != "dotori":
            return 0
        # 0.5.0 and older do not say it
        return int(model.get("context_length", settings.SETTINGS["context"].default))
    except (OSError, HTTPException, ValueError, LookupError, TypeError):
        return 0
    finally:
        server.close()


def provider(args: Any) -> dict[str, Any]:
    """The server as pi wants it described."""
    model = {
        "id": MODEL,
        "name": "Qwen4-35B-A3B",
        "reasoning": True,
        "thinkingLevelMap": LEVELS,
        "input": ["text", "image"] if find_spec("PIL") else ["text"],
        "contextWindow": args.context,
        "maxTokens": min(args.max_tokens, args.context),
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
    }
    return {
        "name": "dotori",
        "baseUrl": f"http://{host(args)}:{args.port}/v1",
        "api": "openai-completions",
        "apiKey": f"${KEY}",
        "models": [model],
    }


@contextmanager
def serving(args: Any) -> Iterator[None]:
    """The server in the background. The screen is pi's: what the server says goes to a file."""
    history.folder().mkdir(parents=True, exist_ok=True, mode=0o700)
    file = history.folder().parent / "pi.log"
    with opened(args) as server, open(file, "w", buffering=1) as log, redirect_stderr(log):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield
        finally:
            server.shutdown()


def run(args: Any) -> int:
    """Runs until pi ends, and gives its exit status. The files of pi stay as they are: it gets
    the model from an extension, for this run only."""
    if running := there(args):
        print(f"Using the dotori that runs at {host(args)}:{args.port}, with its settings.")
        args.context = running
    if not find_spec("PIL"):
        print('pi gets no pictures: for them start it with uvx "dotori[pictures]" pi')
    with nullcontext() if running else serving(args):
        # Before what the user gave, which counts where both say something.
        flags = ["--extension", str(EXTENSION), "--model", f"dotori/{MODEL}"]
        flags += ["--thinking", args.think]
        before = signal.signal(signal.SIGINT, lambda *_: None)  # Ctrl-C is for pi
        try:
            env = {**os.environ, "DOTORI_PI": json.dumps(provider(args))}
            env[KEY] = args.api_key or "none"
            return subprocess.run(["pi", *flags, *args.rest], env=env).returncode
        finally:
            signal.signal(signal.SIGINT, before)
