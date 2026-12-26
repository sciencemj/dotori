"""Drawings in an answer: finds the SVG that the model writes, and paints it while it is written.

macOS paints it (`sips`). The model may have been told to write anything, by a page it was given for
example, so what could run or reach for a file or an address is taken out before."""

import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path

import numpy as np

SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
LONGEST = 200_000  # letters of a drawing
PATIENCE = 3  # seconds for one painting

# An SVG begins a line, or a block of code. All of these look at the letter before, too.
START = re.compile(r"(?<=\n)[ \t]*(```[\w-]*[ \t]*\n\s*)?(?:<\?xml[^>]*>\s*)?(?=<svg\s)")
# What may still become that, at the end of what came so far.
PERHAPS = re.compile(
    r"(?<=\n)[ \t]*(?:`{1,2}|```[\w-]*[ \t]*(?:\n\s*)?)?"
    r"(?:<\?[^>\n]{0,200}(?:>\s*)?)?(?:<s?v?g?)?\Z"
)
FENCE = re.compile(r"(?<=\n)[ \t]*```")
TAG = re.compile(r"<(/?)svg\b[^>]*?(/?)>")
PART = re.compile(r"</?(?:s?v?g?|svg\b[^>]*)\Z")


class Parts:
    """Parts an answer into its text and its drawings, as it comes."""

    def __init__(self) -> None:
        self.rest = ""  # came, but is not given yet
        self.last = "\n"  # letter that was given
        self.where = "text"  # "svg", or "after" it, where its block of code ends
        self.code = self.fenced = False  # whether the text, or the drawing, is in a block of code
        self.deep = 0  # an SVG may hold others

    def feed(self, new: str, end: bool = False) -> Iterator[tuple[str, str]]:
        """What can be told apart by now: pieces of "text" and "svg", and "done" after each drawing.
        `end`: nothing more comes."""
        self.rest += new
        while True:
            before = self.where, len(self.rest)
            if self.where == "text":
                yield from self.text(end)
            elif self.where == "svg":
                yield from self.svg(end)
            elif end or not re.fullmatch(r"\s*`{0,3}[ \t]*", self.rest):
                mark = re.match(r"\s*```[ \t]*\n?", self.rest)
                # Something else in the same block: it goes on as one.
                self.rest = self.rest[mark.end() :] if mark else "```\n" * (not end) + self.rest
                self.where, self.last = "text", "\n"
            if (self.where, len(self.rest)) == before or not self.rest:
                return

    def give(self, count: int) -> Iterator[tuple[str, str]]:
        text, self.rest = self.rest[:count], self.rest[count:]
        if text:
            self.code ^= len(FENCE.findall(self.last + text)) % 2 == 1
            self.last = text[-1]
            yield "text", text

    def text(self, end: bool) -> Iterator[tuple[str, str]]:
        seen = self.last + self.rest
        for m in START.finditer(seen):
            code = self.code ^ (len(FENCE.findall(seen[: m.start()])) % 2 == 1)
            if code and not m[1]:
                continue  # a part of a page, say: that is code
            # In a block of code already, the marks end that one.
            yield from self.give((m.end(1) if code else m.start()) - 1)
            self.rest = self.rest[self.rest.index("<svg") :]
            self.where, self.fenced, self.deep = "svg", bool(m[1]) and not code, 0
            return
        m = None if end else PERHAPS.search(seen)
        yield from self.give(m.start() - 1 if m else len(self.rest))

    def svg(self, end: bool) -> Iterator[tuple[str, str]]:
        for m in TAG.finditer(self.rest):
            self.deep += -1 if m[1] else not m[2]
            if self.deep <= 0:
                yield "svg", self.rest[: m.end()]
                yield "done", ""
                self.rest, self.last = self.rest[m.end() :], ">"
                self.where = "after" if self.fenced else "text"
                return
        part = None if end else PART.search(self.rest)
        cut = part.start() if part else len(self.rest)
        if cut:
            yield "svg", self.rest[:cut]
        self.rest = self.rest[cut:]
        if end:
            yield "done", ""


def named(code: str) -> str:
    """With the names in its first tag that make it an SVG by itself."""
    tag = code[: code.index(">") + 1] if ">" in code else code
    for key, space in ("xmlns", SVG), ("xmlns:xlink", XLINK):
        if f"{key}=" not in tag:
            code = code.replace("<svg", f'<svg {key}="{space}"', 1)
    return code


def page(code: str) -> Path:
    """A web page with the drawing as the model wrote it, beside it as `drawing.svg`. In an <img>
    a browser neither runs what is in it nor gets anything for it from elsewhere."""
    folder = Path(tempfile.mkdtemp(prefix="dotori-"))
    (folder / "drawing.svg").write_text(named(code))
    page = folder / "drawing.html"
    page.write_text(
        '<!doctype html><meta charset="utf-8"><title>dotori</title>'
        "<style>body{margin:0;height:100vh;background:#fff}"
        "img{display:block;width:100%;height:100%;object-fit:contain}</style>"
        '<img src="drawing.svg" alt="">'
    )
    return page


class Drawing:
    """An SVG that may not be finished yet."""

    def __init__(self) -> None:
        self.parser = ET.XMLPullParser(("start",))
        self.root: ET.Element | None = None
        self.size = 0
        self.over = False  # nothing more can be read

    def feed(self, new: str) -> None:
        self.size += len(new)
        if self.over or self.size > LONGEST:
            self.over = True
            return
        if self.root is None:  # `Parts` gives the whole first tag at once
            new = named(new)
        try:
            self.parser.feed(new)
            for _, element in self.parser.read_events():
                self.root = element if self.root is None else self.root
        except ET.ParseError:  # what came before it can be painted
            self.over = True

    def paint(self, columns: int, rows: int) -> np.ndarray | None:
        """What is there by now, as (height, width, 3) bytes: at most `columns` wide and `rows`
        high, an even number. None if macOS cannot paint it."""
        if self.root is None:
            return None
        root = clean(self.root)
        if root is None:
            return None
        x, y, w, h = view(root)
        one = min(columns / w, rows / h)
        width, height = max(1, round(w * one)), 2 * max(1, round(h * one / 2))
        paper = dict(x=f"{x}", y=f"{y}", width=f"{w}", height=f"{h}")
        paper["fill"] = paper_colour(root.attrib.pop("style", ""))
        root.insert(0, ET.Element(f"{{{SVG}}}rect", paper))
        root.attrib |= {"viewBox": f"{x} {y} {w} {h}", "width": f"{width}", "height": f"{height}"}
        root.set("preserveAspectRatio", "none")  # it is less than a pixel
        with tempfile.TemporaryDirectory() as folder:
            svg, bmp = Path(folder, "a.svg"), Path(folder, "a.bmp")
            svg.write_bytes(ET.tostring(root))
            run = ["/usr/bin/sips", "-s", "format", "bmp", str(svg), "--out", str(bmp)]
            try:
                subprocess.run(run, capture_output=True, timeout=PATIENCE)
                return pixels(bmp.read_bytes(), width, height)
            except (OSError, subprocess.SubprocessError, ValueError):
                return None


def paper_colour(style: str) -> str:
    """Of the style of an SVG: browsers show its background, macOS does not."""
    back = re.search(r"background(?:-color)?\s*:([^;]*)", style)
    colour = r"#[0-9a-fA-F]{3,8}|rgba?\([\d.,% ]*\)|^\s*(?!none|transparent)[a-z]+\s*$"
    first = re.search(colour, back[1]) if back else None
    return first[0].strip() if first else "white"


def name(tag: str) -> str:
    return tag.rpartition("}")[2].lower()


def harmless(value: str) -> bool:
    """Whether it names nothing outside of the drawing. CSS can hide letters behind a backslash."""
    inside = re.sub(r"url\(\s*['\"]?#", "", value.lower())
    return not any(x in inside for x in ("url(", "\\", "@import", "image("))


def clean(e: ET.Element) -> ET.Element | None:
    """A copy without what could run, or reach for something outside of the drawing."""
    if not str(e.tag).startswith(f"{{{SVG}}}"):
        return None
    if name(e.tag) in ("script", "foreignobject", "image", "feimage"):
        return None
    if name(e.tag) == "style" and not harmless("".join(e.itertext())):
        return None
    new = ET.Element(e.tag)
    new.text, new.tail = e.text, e.tail
    for key, value in e.attrib.items():
        if name(key).startswith("on") or not harmless(value):
            continue
        if name(key) == "href" and not value.strip().startswith("#"):
            continue
        new.set(key, value)
    new.extend([c for c in map(clean, e) if c is not None])
    return new


def view(root: ET.Element) -> tuple[float, float, float, float]:
    """What part of the plane it shows: left, top, width and height."""
    numbers = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", root.get("viewBox", ""))]
    if len(numbers) != 4:
        sides = [
            re.fullmatch(r"\s*(\d+(?:\.\d+)?)(?:px)?\s*", root.get(k, ""))
            for k in ("width", "height")
        ]
        numbers = [0, 0, *(float(m[1]) if m else d for m, d in zip(sides, (300, 150), strict=True))]
    x, y, w, h = numbers
    return (x, y, w, h) if w > 0 and h > 0 else (0, 0, 300, 150)


def pixels(bmp: bytes, width: int, height: int) -> np.ndarray:
    """Of a picture as `sips` writes it: 4 bytes a pixel, blue first, the uppermost row first."""
    start, w, h, bits = (
        int.from_bytes(bmp[a:b], "little", signed=True)
        for a, b in ((10, 14), (18, 22), (22, 26), (28, 30))
    )
    if (w, abs(h), bits) != (width, height, 32):
        raise ValueError("not the picture that was asked for")
    rows = np.frombuffer(bmp, np.uint8, width * height * 4, start).reshape(height, width, 4)
    return rows[:: 1 if h < 0 else -1, :, 2::-1]
