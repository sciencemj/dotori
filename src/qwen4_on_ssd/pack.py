"""Store each expert of Qwen4-35B-A3B in one piece, for engine.py: experts.bin holds layer
after layer, expert after expert, its nine parts side by side.

An expert is 108 pages of 16 KB, so every read can skip the page cache and land in its slot
directly. This changes the checkpoint in place, because the disk may not hold two copies: a layer is
written, read back and compared, and only then given up in the original (its bytes become a hole
there; the rest of the file stays as it was). Safe to stop and start again.

    uv run python -m qwen4_on_ssd.pack <folder of the checkpoint>"""

# On Linux, where CI checks the types, numpy is not installed.
# pyright: reportMissingImports=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import fcntl
import json
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

PARTS = [f"{p}_proj.{t}" for p in ("gate", "up", "down") for t in ("weight", "scales", "biases")]
F_PUNCHHOLE, BLOCK = 99, 4096


def find(folder: Path) -> dict[tuple[int, str], tuple[Path, int, int, int]]:
    """(file, offset, bytes, experts) of each part of each layer's experts."""
    where: dict[tuple[int, str], tuple[Path, int, int, int]] = {}
    for path in sorted(folder.glob("model-*.safetensors")):
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            for name, m in json.loads(f.read(size)).items():
                layer, _, part = name.removeprefix("model.layers.").partition(".mlp.switch_mlp.")
                if part in PARTS:
                    lo, hi = m["data_offsets"]
                    where[int(layer), part] = (path, 8 + size + lo, hi - lo, m["shape"][0])
    return where


def pack(folder: Path) -> None:
    if (folder / "experts.bin").exists():
        # going on would replace it with an empty file, and the original no longer has the bytes
        sys.exit("already done")
    files = find(folder)
    layers = 1 + max(layer for layer, _ in files)
    state = folder / "experts.json"
    done = json.loads(state.read_text())["layers"] if state.exists() else 0
    out = os.open(folder / "experts.part", os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.fcntl(out, fcntl.F_NOCACHE, 1)  # pyright: ignore[reportAttributeAccessIssue]
    for layer in range(done, layers):
        if shutil.disk_usage(folder).free < 3e9:
            sys.exit("less than 3 GB free: stopped, nothing lost")
        where = [files[layer, part] for part in PARTS]
        pieces = [
            np.fromfile(path, np.uint8, size, offset=start).reshape(experts, -1)
            for path, start, size, experts in where
        ]
        whole = np.concatenate(pieces, axis=1)
        place = layer * whole.nbytes
        if os.pwrite(out, whole.data, place) != whole.nbytes:
            sys.exit(f"layer {layer}: short write, original kept")
        fcntl.fcntl(out, fcntl.F_FULLFSYNC)  # pyright: ignore[reportAttributeAccessIssue]
        if os.pread(out, whole.nbytes, place) != whole.tobytes():
            sys.exit(f"layer {layer}: read back differently, original kept")
        state.write_text(json.dumps({"layers": layer + 1}))
        for path, start, size, _ in where:
            first, last = -(-start // BLOCK) * BLOCK, (start + size) // BLOCK * BLOCK
            fd = os.open(path, os.O_RDWR)
            fcntl.fcntl(fd, F_PUNCHHOLE, struct.pack("IIqq", 0, 0, first, last - first))
            os.close(fd)
        print(
            f"layer {layer} moved, {shutil.disk_usage(folder).free / 1e9:.1f} GB free", flush=True
        )
    os.rename(folder / "experts.part", folder / "experts.bin")


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
