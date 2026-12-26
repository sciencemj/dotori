"""Finding an SVG in an answer, and painting it."""

import sys
import time

import numpy as np
import pytest

from dotori.drawing import SVG, Drawing, Parts, clean

RED = '<svg viewBox="0 0 20 10"><rect width="10" height="10" fill="red"/></svg>'
mac = pytest.mark.skipif(sys.platform != "darwin", reason="macOS paints it")


def parts(text: str, step: int) -> list[list[str]]:
    feed, out = Parts(), list[list[str]]()
    pieces = [p for i in range(0, len(text), step) for p in feed.feed(text[i : i + step])]
    for kind, new in [*pieces, *feed.feed("", end=True)]:
        if out and out[-1][0] == kind != "done":
            out[-1][1] += new
        else:
            out.append([kind, new])
    return out


HELD = '<svg width="9"><g><svg x="1"/><svg y="1"><rect/></svg></g></svg>'
DRAWN = [["svg", RED], ["done", ""]]


@pytest.mark.parametrize(
    ("text", "result"),
    [
        (f"Here:\n```svg\n{RED}\n```\n\nDone.", [["text", "Here:\n"], *DRAWN, ["text", "\nDone."]]),
        (f"```xml\n<?xml version='1.0'?>\n{RED}\n```", DRAWN),
        (RED, DRAWN),
        (HELD, [["svg", HELD], ["done", ""]]),
        (f"{RED}\n\n{RED}", [*DRAWN, ["text", "\n\n"], *DRAWN]),
        ("```svg\n<svg x='1'><rect", [["svg", "<svg x='1'><rect"], ["done", ""]]),  # stopped
        *(
            (text, [["text", text]])
            for text in (
                "A `<svg>` tag\n<svg> is one, too\n",
                f"```html\n<html>\n{RED}\n</html>\n```\nx",
                "```python\na < b\n```\n\n- ``x``\n<b",
            )
        ),
    ],
)
def test_drawings_are_told_from_text_however_they_come(text: str, result: list[list[str]]):
    for step in (1, 2, 5, 1000):
        assert parts(text, step) == result


def drawn(svg: str, columns: int = 20, rows: int = 20) -> np.ndarray:
    drawing = Drawing()
    drawing.feed(svg)
    pixels = drawing.paint(columns, rows)
    assert pixels is not None
    return pixels


@mac
def test_a_drawing_is_painted_also_before_it_is_finished():
    pixels = drawn(RED)
    assert pixels.shape == (10, 20, 3)
    assert pixels[5, 4].tolist() == [255, 0, 0] and pixels[5, 15].tolist() == [255] * 3
    assert drawn(RED, rows=4).shape == (4, 8, 3)
    assert drawn(RED, columns=14).shape == (8, 14, 3)  # a letter holds two rows
    half = RED[: RED.index("</svg>")] + '<g><circle cx="15" cy="5" r="4" fill="blue"/><path d="M0'
    assert drawn(half)[5, 15].tolist() == [0, 0, 255]
    assert drawn(RED[: RED.index("</svg>")] + "<b></c>")[5, 4].tolist() == [255, 0, 0]  # a mistake
    dark = RED.replace("<svg", '<svg style="background: #000080; color: red"')
    assert drawn(dark)[5, 15].tolist() == [0, 0, 128]
    assert drawn('<svg xmlns:xlink="http://www.w3.org/1999/xlink" width="8px" height="4"/>').any()


def test_what_is_no_drawing_is_not_painted():
    drawing = Drawing()
    assert drawing.paint(20, 20) is None
    drawing.feed("<svg <<")
    assert drawing.paint(20, 20) is None


@pytest.mark.parametrize(
    "bad",
    [
        "<script>x</script>",
        "<foreignObject><p/></foreignObject>",
        '<image href="file:///x"/>',
        '<g onload="x"/>',
        '<use xlink:href="https://x.test/a.svg#b"/>',
        '<rect fill="url(https://x.test/a)"/>',
        "<style>@import 'https://x.test'</style>",
        '<rect style="fill: u\\72l(//x.test)"/>',
        '<iframe xmlns="http://www.w3.org/1999/xhtml" src="x.test"/>',
    ],
)
def test_nothing_outside_of_a_drawing_is_reached(bad: str):
    drawing = Drawing()
    drawing.feed(f'<svg width="9"><g fill="url(#a)">{bad}</g><use href="#b"/></svg>')
    assert drawing.root is not None and not drawing.over
    root = clean(drawing.root)
    assert root is not None
    left = {v for e in root.iter() for v in e.attrib.values()}
    assert left == {"9", "url(#a)", "#b"}
    assert not any(e.text for e in root.iter()) and {e.tag for e in root.iter()} <= {
        f"{{{SVG}}}{n}" for n in ("svg", "g", "use", "rect")
    }


@mac
def test_a_drawing_that_takes_too_long_is_given_up():
    uses = "".join(f'<g id="a{i + 1}">' + f'<use href="#a{i}"/>' * 10 + "</g>" for i in range(12))
    drawing, start = Drawing(), time.monotonic()
    drawing.feed(f'<svg viewBox="0 0 9 9"><defs><rect id="a0" width="1" height="1"/>{uses}</defs>')
    drawing.feed('<use href="#a12"/></svg>')
    drawing.paint(20, 20)
    assert time.monotonic() - start < 5
