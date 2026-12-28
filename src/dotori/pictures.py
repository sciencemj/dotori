"""Pictures for the model: a file becomes `Picture`, its place in the prompt a row of `Spot`s, and
`see` turns it into the numbers that stand there instead of a word's.

    picture = Picture.open(Path("photo.jpg").read_bytes())
    ids = place(ids, [picture], engine.picture_id)  # one <|image_pad|> of the template for each
    for token in engine.stream(ids): ..."""

# MLX leaves many of its types open, and on Linux, where CI checks them, it is not installed.
# The rest of this module is strict.
# pyright: reportMissingImports=false, reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUnknownParameterType=false, reportUnknownLambdaType=false

import hashlib
import math
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

NO_PILLOW = 'pictures need Pillow: start dotori with uvx "dotori[pictures]"'
PATCH, MERGE = 16, 2  # the model looks at squares of 16 pixels, and 2 x 2 of them are one token
SIDE = PATCH * MERGE
SMALLEST, MOST = 64, 2048  # tokens of a picture; it is made larger or smaller to fit
LARGEST = 50_000_000  # pixels of a file: 150 MB while it is read
TOO_LARGE = f"the picture has more than {LARGEST // 10**6} million pixels"
KINDS = ("JPEG", "PNG", "WEBP", "GIF")
HEIF = (b"heic", b"heix", b"heim", b"heis", b"hevc", b"mif1", b"msf1")  # photos of an iPhone


@dataclass(frozen=True)
class Picture:
    """Equal pictures have equal keys, so a conversation with one can be recognized."""

    key: str
    pixels: np.ndarray = field(compare=False, repr=False)  # (height, width, 3), whole tokens

    @classmethod
    def open(cls, data: bytes) -> "Picture":
        """A ValueError says why it cannot be read."""
        try:
            from PIL import Image, ImageOps
        except ImportError:
            raise ValueError(NO_PILLOW) from None
        if data[4:8] == b"ftyp" and data[8:12] in HEIF:
            data = jpeg(data)
        try:
            with Image.open(BytesIO(data), formats=KINDS) as image:
                size = image.size
                if size[0] * size[1] <= LARGEST:
                    image = ImageOps.exif_transpose(image)
                    if image.has_transparency_data:  # else what is clear would become black
                        image = image.convert("RGBA")
                        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
                    image = image.convert("RGB")
        except Exception:  # a broken file can fail in any way
            raise ValueError(
                f"this is not a picture that can be read ({', '.join(KINDS)}, HEIC)"
            ) from None
        if size[0] * size[1] > LARGEST:
            raise ValueError(TOO_LARGE)
        height, width = fit(image.height, image.width)
        if (width, height) != image.size:
            image = image.resize((width, height), Image.Resampling.BICUBIC)
        pixels = np.array(image)
        return cls(hashlib.sha256(b"%d %b" % (width, pixels.tobytes())).hexdigest(), pixels)

    @property
    def rows(self) -> int:
        return self.pixels.shape[0] // SIDE

    @property
    def columns(self) -> int:
        return self.pixels.shape[1] // SIDE

    def __len__(self) -> int:
        """Its tokens."""
        return self.rows * self.columns


class Spot(NamedTuple):
    """One token of a picture. It stands among the numbers of the words, so a prompt can be cut,
    compared and remembered as any other."""

    picture: Picture
    at: int


def jpeg(data: bytes) -> bytes:
    """A HEIC file as JPEG, made by a tool of macOS: Pillow cannot read HEIC. Nothing if that tool
    cannot either."""
    with TemporaryDirectory() as folder:
        old, new = Path(folder, "a.heic"), Path(folder, "a.jpg")
        old.write_bytes(data)

        def sips(*what: str | Path) -> str:
            run = ["/usr/bin/sips", *what]
            return subprocess.run(run, capture_output=True, text=True, timeout=30).stdout

        try:
            sizes = re.findall(
                r"pixel\w+: (\d+)", sips("-g", "pixelWidth", "-g", "pixelHeight", old)
            )
            if len(sizes) == 2 and int(sizes[0]) * int(sizes[1]) > LARGEST:
                raise ValueError(TOO_LARGE)
            sips("-s", "format", "jpeg", "-s", "formatOptions", "best", old, "--out", new)
            return new.read_bytes()
        except (OSError, subprocess.SubprocessError):
            return b""


def fit(height: int, width: int) -> tuple[int, int]:
    """The size the model looks at: whole tokens, about the same shape."""
    if max(height, width) > 200 * min(height, width):
        raise ValueError("the picture is more than 200 times as long as it is wide")
    h, w = round(height / SIDE) * SIDE, round(width / SIDE) * SIDE
    most, least = MOST * SIDE**2, SMALLEST * SIDE**2
    if h * w > most:
        by = math.sqrt(height * width / most)
        h, w = (max(SIDE, math.floor(x / by / SIDE) * SIDE) for x in (height, width))
    elif h * w < least:
        by = math.sqrt(least / (height * width))
        h, w = (math.ceil(x * by / SIDE) * SIDE for x in (height, width))
    return h, w


def place(ids: Sequence[int], pictures: Sequence[Picture], mark: int) -> list[int | Spot]:
    """The prompt with all tokens of each picture where the chat template left its one `mark`."""
    if ids.count(mark) != len(pictures):
        raise ValueError("the text itself holds the mark of a picture")
    left, out = iter(pictures), list[int | Spot]()
    for i in ids:
        if i == mark:
            picture = next(left)
            out += [Spot(picture, at) for at in range(len(picture))]
        else:
            out.append(i)
    return out


def positions(tokens: Sequence[int | Spot], at: int) -> tuple[np.ndarray, int]:
    """Where each token is, in time, down and across (3, tokens), if the first is at `at`; and
    where the next one will be. A word has the same number three times. A picture stands still in
    time, and what follows it goes on behind its longer side."""
    out = list[tuple[int, int, int]]()
    for token in tokens:
        if isinstance(token, Spot):
            down, across = divmod(token.at, token.picture.columns)
            out.append((at, at + down, at + across))
            if token.at + 1 == len(token.picture):
                at += max(token.picture.rows, token.picture.columns)
        else:
            out.append((at, at, at))
            at += 1
    return np.array(out, np.int32).T, at


def see(weights: Path, c: dict[str, Any], picture: Picture) -> mx.array:
    """What the model sees in a picture: (tokens, width of a word). One layer at a time is read and
    forgotten again, so this takes 0.4 GB for a million pixels instead of 1.6."""
    if (c["patch_size"], c["spatial_merge_size"], c["temporal_patch_size"]) != (
        PATCH,
        MERGE,
        2,
    ) or c["deepstack_visual_indexes"]:
        raise ValueError("not the Qwen4 this engine was written for")
    if not weights.is_file():
        raise FileNotFoundError(f"{weights} is missing: it holds the part that sees pictures")
    w: Any = mx.load(str(weights))  # nothing is read before it is used
    d, heads = c["hidden_size"], c["num_heads"]
    height, width = (n // PATCH for n in picture.pixels.shape[:2])

    def get(name: str) -> mx.array:
        return w.pop(f"model.visual.{name}")

    def linear(name: str, x: mx.array) -> mx.array:
        return mx.addmm(get(f"{name}.bias"), x, get(f"{name}.weight").T)

    def norm(name: str, x: mx.array) -> mx.array:
        return mx.fast.layer_norm(x, get(f"{name}.weight"), get(f"{name}.bias"), 1e-6)

    # The squares, in the order of the tokens: the four of a token follow each other.
    order = np.arange(height * width).reshape(height // MERGE, MERGE, width // MERGE, MERGE)
    down, across = np.divmod(order.transpose(0, 2, 1, 3).ravel(), width)
    squares = picture.pixels.reshape(height, PATCH, width, PATCH, 3).transpose(0, 2, 4, 1, 3)
    x = (squares[down, across].astype(np.float32) * np.float32(1 / 255) - 0.5) / 0.5
    x = np.repeat(x[:, :, None], 2, axis=2)  # made for films: a picture is the same moment twice
    first = get("patch_embed.proj.weight")
    x = mx.array(x.reshape(len(x), -1)).astype(first.dtype)
    x = x @ first.reshape(d, -1).T + get("patch_embed.proj.bias")

    # Where each square is: once as learned for 48 x 48 places, with what lies between them ...
    table, side = get("pos_embed.weight"), math.isqrt(c["num_position_embeddings"])

    def between(count: int, which: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        exact = np.array(mx.linspace(0, side - 1, count))[which]
        low = exact.astype(np.int32)
        return [(low, 1 - (exact - low)), (np.minimum(low + 1, side - 1), exact - low)]

    learned = [
        table[mx.array(i * side + j)] * mx.array(a * b)[:, None].astype(table.dtype)
        for i, a in between(height, down)
        for j, b in between(width, across)
    ]
    x = x + (learned[0] + learned[1] + learned[2] + learned[3])

    # ... and once as an angle, half of it for down and half for across.
    size = d // heads
    speed = 1 / 10000 ** (mx.arange(0, size // 2, 2, dtype=mx.float32) / (size // 2))
    angle = mx.concatenate([mx.array(p, mx.float32)[:, None] * speed for p in (down, across)], -1)
    cos, sin = (mx.tile(f(angle), (1, 2)) for f in (mx.cos, mx.sin))

    def turn(y: mx.array) -> mx.array:
        a, b = mx.split(y, 2, axis=-1)
        return (y * cos + mx.concatenate([-b, a], axis=-1) * sin).astype(y.dtype)

    # MLX has a fast attention for widths of 64, 80 and 128. Without it 8,192 squares take 2 GB.
    fill = [(0, 0), (0, 0), (0, 0), (0, next((n for n in (64, 80, 128) if n >= size), size) - size)]
    for i in range(c["depth"]):
        at = f"blocks.{i}"
        q, k, v = (
            linear(f"{at}.attn.qkv", norm(f"{at}.norm1", x))
            .reshape(1, len(x), 3, heads, size)
            .transpose(2, 0, 3, 1, 4)
        )
        q, k, v = (mx.pad(y, fill) for y in (turn(q), turn(k), v))
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=size**-0.5)[..., :size]
        x = x + linear(f"{at}.attn.proj", y.transpose(0, 2, 1, 3).reshape(x.shape))
        y = nn.gelu_approx(linear(f"{at}.mlp.linear_fc1", norm(f"{at}.norm2", x)))
        x = x + linear(f"{at}.mlp.linear_fc2", y)
        mx.eval(x)
    x = norm("merger.norm", x).reshape(-1, d * MERGE**2)
    x = linear("merger.linear_fc2", nn.gelu(linear("merger.linear_fc1", x)))
    if w:
        raise ValueError(f"unexpected weights: {sorted(w)[:4]}")
    mx.eval(x)
    return x
