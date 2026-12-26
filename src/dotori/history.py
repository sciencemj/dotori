"""Conversations on the disk, a file each, which only this user can read. /continue goes on with
one."""

import base64
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

SHOWN = 20  # so many are offered, the latest first


def folder() -> Path:
    home = os.environ.get("XDG_STATE_HOME") or "~/.local/state"
    return Path(home).expanduser() / "dotori" / "conversations"


def new() -> Path:
    return folder() / f"{time.strftime('%Y-%m-%d %H.%M.%S')} {os.urandom(2).hex()}.json"


def save(path: Path, messages: list[dict[str, Any]]) -> None:
    folder().mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, half = tempfile.mkstemp(dir=folder())  # with the rights 0600
    try:
        with open(fd, "w") as f:
            json.dump(messages, f, ensure_ascii=False, default=packed)
        os.replace(half, path)
    except BaseException:
        os.unlink(half)
        raise


def packed(picture: Any) -> dict[str, Any]:
    """A `Picture`, as it is after it was made smaller."""
    pixels = picture.pixels
    return {
        "key": picture.key,
        "size": pixels.shape,
        "pixels": base64.b64encode(pixels.tobytes()).decode(),
    }


def load(path: Path) -> list[dict[str, Any]]:
    """A ValueError or OSError says that it cannot be read."""
    messages = json.loads(path.read_text())
    try:
        for m in messages:
            for part in m["content"] if isinstance(m["content"], list) else []:
                if part["type"] == "image":
                    part["picture"] = unpacked(part["picture"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path} is not a conversation of dotori") from error
    return messages


def unpacked(held: dict[str, Any]) -> Any:
    import numpy as np

    from dotori.pictures import Picture

    pixels = np.frombuffer(base64.b64decode(held["pixels"]), np.uint8).reshape(held["size"])
    return Picture(held["key"], pixels)


def text(message: dict[str, Any]) -> str:
    """What a message says; of pictures only that they are there."""
    if isinstance(content := message["content"], str):
        return content
    return " ".join(p["text"] if p["type"] == "text" else "[picture]" for p in content)


def latest(but: Path | None = None) -> list[tuple[Path, str]]:
    """The last conversations, each with when it was and how it began; `but` is left out."""
    out = list[tuple[Path, str]]()
    files = {p: p.stat().st_mtime for p in folder().glob("*.json") if p != but}
    for path in sorted(files, key=lambda p: files[p], reverse=True):
        try:
            began = " ".join(text(load(path)[0]).split())
        except (OSError, ValueError, IndexError):
            continue
        began = began if len(began) <= 60 else f"{began[:60]}…"
        out.append((path, f"{time.strftime('%m-%d %H:%M', time.localtime(files[path]))}  {began}"))
        if len(out) == SHOWN:
            break
    return out
