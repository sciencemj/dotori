"""Makes the folder that is published, from the one pack.py made:   python release.py <packed folder> <new folder>

- model-*.safetensors: everything but the experts, byte for byte, without the holes packing left behind
- experts.bin: the same file (a clone on the same disk, so it takes no space)
- vision.safetensors, mtp.safetensors: the parts the text-only conversion left out, fetched alone (2.6 of 114 GB) from the
  original. Vision as it is there; of MTP the matrices in 4 bits like the rest of the model, but not its expert gate.

Nothing reads the last two yet; they are here so that nobody has to download the model twice."""

import hashlib
import json
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import numpy as np

ORIGINAL = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/"
COPIED = ["chat_template.jinja", "generation_config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json"]
FETCHED = ["LICENSE", "preprocessor_config.json", "video_preprocessor_config.json"]
LIMIT = 4.9e9  # bytes in a file


def fetch(name: str, span: tuple[int, int] | None = None) -> bytes:
    headers = {"User-Agent": "python"} | ({"Range": f"bytes={span[0]}-{span[1] - 1}"} if span else {})
    for attempt in range(5):
        try:
            data = urllib.request.urlopen(urllib.request.Request(ORIGINAL + name, headers=headers), timeout=60).read()
            if not span or len(data) == span[1] - span[0]:
                return data
        except OSError as error:
            print(name, attempt, error, flush=True)
    raise SystemExit(f"{name}: could not be fetched")


def header(read) -> tuple[dict, int]:
    size = int.from_bytes(read(0, 8), "little")
    return {k: v for k, v in json.loads(read(8, 8 + size)).items() if k != "__metadata__"}, 8 + size


def write(path: Path, tensors: list[tuple[str, str, list[int], int]], read) -> None:
    """tensors: name, type, shape, bytes. Read back from the disk and compared."""
    head, at = {"__metadata__": {"format": "mlx"}}, 0
    for name, kind, shape, size in tensors:
        head[name] = {"dtype": kind, "shape": shape, "data_offsets": [at, at + size]}
        at += size
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 8)
    sums = []
    with path.open("wb") as f:
        f.write(len(text).to_bytes(8, "little") + text)
        for name, *_ in tensors:
            data = read(name)
            sums.append(hashlib.sha256(data).digest())
            f.write(data)
    with path.open("rb") as f:
        f.seek(8 + len(text))
        for (name, _, _, size), want in zip(tensors, sums):
            if hashlib.sha256(f.read(size)).digest() != want:
                raise SystemExit(f"{path.name}: {name} was not written correctly")
    print(f"{path.name}: {len(tensors)} tensors, {path.stat().st_size / 1e9:.2f} GB", flush=True)


def text_part(old: Path, new: Path) -> None:
    where = {}
    for path in sorted(old.glob("model-*.safetensors")):
        with path.open("rb") as f:
            tensors, start = header(lambda a, b: (f.seek(a), f.read(b - a))[1])
        where |= {k: (path, start + v["data_offsets"][0], v) for k, v in tensors.items() if ".switch_mlp." not in k}
    size = lambda k: where[k][2]["data_offsets"][1] - where[k][2]["data_offsets"][0]  # noqa: E731
    files, room = [[]], LIMIT
    for name in where:
        if size(name) > room:
            files, room = [*files, []], LIMIT
        files[-1].append(name)
        room -= size(name)

    def read(name: str) -> bytes:
        path, start, _ = where[name]
        with path.open("rb") as f:
            f.seek(start)
            return f.read(size(name))

    for i, names in enumerate(files):
        names.sort(key=lambda k: where[k][2]["dtype"] != "U32")  # 32-bit numbers first, so that they start at a multiple of 4
        write(new / f"model-{i + 1:05d}-of-{len(files):05d}.safetensors", [(k, where[k][2]["dtype"], where[k][2]["shape"], size(k)) for k in names], read)


def other_parts(new: Path) -> None:
    index = json.loads(fetch("model.safetensors.index.json"))["weight_map"]
    names = [k for k in index if k.startswith(("model.visual.", "mtp."))]
    heads = {f: header(lambda a, b, f=f: fetch(f, (a, b))) for f in sorted({index[k] for k in names})}

    def get(name: str) -> bytes:
        tensors, start = heads[index[name]]
        lo, hi = tensors[name]["data_offsets"]
        return fetch(index[name], (start + lo, start + hi))

    with ThreadPoolExecutor(8) as threads:
        data = dict(zip(names, threads.map(get, names)))
    info = {k: heads[index[k]][0][k] for k in names}
    vision = [k for k in names if k.startswith("model.visual.")]
    write(new / "vision.safetensors", [(k, info[k]["dtype"], info[k]["shape"], len(data[k])) for k in vision], data.__getitem__)

    mtp = {}
    for k in names:
        if not k.startswith("mtp."):
            continue
        if info[k]["dtype"] != "BF16":
            raise SystemExit(f"{k}: {info[k]['dtype']}")
        x = mx.array(np.frombuffer(data[k], np.uint16)).view(mx.bfloat16).reshape(info[k]["shape"])
        if x.ndim == 1 or k.endswith(".mlp.gate.weight"):
            mtp[k] = x
        else:
            parts = mx.quantize(x, group_size=64, bits=4)
            mtp |= {f"{k.removesuffix('.weight')}.{part}": y for part, y in zip(("weight", "scales", "biases"), parts)}
    mx.save_safetensors(str(new / "mtp.safetensors"), mtp, {"format": "mlx"})
    print(f"mtp.safetensors: {len(mtp)} tensors, {(new / 'mtp.safetensors').stat().st_size / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    old, new = map(Path, sys.argv[1:])
    new.mkdir()
    for name in FETCHED:
        (new / name).write_bytes(fetch(name))
    for name in COPIED:
        (new / name).write_bytes((old / name).read_bytes())
    config = json.loads((old / "config.json").read_text())
    config["vision_config"] = json.loads(fetch("config.json"))["vision_config"]
    (new / "config.json").write_text(json.dumps(config, indent=4) + "\n")
    subprocess.run(["cp", "-c", old / "experts.bin", new / "experts.bin"], check=True)
    other_parts(new)
    text_part(old, new)
