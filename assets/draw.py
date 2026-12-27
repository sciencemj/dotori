"""Draws the pictures of the two READMEs: `uv run --no-project assets/draw.py` writes them here.

Every number comes from README.md or from src/dotori/engine.py."""

import sys
from html import escape
from pathlib import Path
from random import Random

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

from dotori.acorn import (  # noqa: E402
    ACORN,
    COLOURS,
    FREE,
    IDLE,
    INK,
    NEXT,
    NOW,
    PIXELS,
    REST,
    SOFT,
    SOIL,
)

FONT = (
    "system-ui,-apple-system,'Segoe UI','Apple SD Gothic Neo','Malgun Gothic','Noto Sans CJK KR',"
    "'Noto Sans KR',sans-serif"
)
LEFT = "left for macOS and other programs", "macOS와 다른 프로그램의 몫"


def box(x: float, y: float, w: float, h: float, fill: str) -> str:
    return f'<path fill="{fill}" d="M{x:g} {y:g}h{w:g}v{h:g}h{-w:g}z"/>'


def text(x: float, y: float, words: str, fill: str = INK, size: int = 15, more: str = "") -> str:
    return (
        f'<text x="{x:g}" y="{y:g}" fill="{fill}" font-size="{size}"{more}>{escape(words)}</text>'
    )


def middle(x: float, y: float, lines: list[str], fill: str = SOIL) -> str:
    """Lines of words around a point."""
    top = y + 5 - 9 * (len(lines) - 1)
    return "".join(
        text(x, top + 18 * i, line, fill, 14, ' text-anchor="middle"')
        for i, line in enumerate(lines)
    )


def card(name: str, lang: str, height: int, title: str, parts: list[str]) -> None:
    """Its own dark ground, so that it looks the same on light and dark pages."""
    w, h = 840, height
    ground = (
        f"M8 0H{w - 8}V4H{w - 4}V8H{w}V{h - 8}H{w - 4}V{h - 4}H{w - 8}V{h}"
        f"H8V{h - 4}H4V{h - 8}H0V8H4V4H8z"
    )
    body = "\n".join([text(32, 42, title, size=19, more=' font-weight="600"'), *parts])
    (HERE / f"{name}.{lang}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'xml:lang="{lang}" font-family="{FONT}">\n'
        f'<path fill="{SOIL}" d="{ground}"/>\n{body}\n</svg>\n'
    )


def acorn() -> None:
    assert len(PIXELS) == 16 and {len(row) for row in PIXELS} == {16}
    paths = "".join(
        f'<path fill="{colour}" d="'
        + "".join(
            f"M{x} {y}h1v1h-1z" for y, row in enumerate(PIXELS) for x, p in enumerate(row) if p == c
        )
        + '"/>\n'
        for c, colour in COLOURS.items()
    )
    (HERE / "acorn.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" width="160" height="160" '
        f'shape-rendering="crispEdges">\n{paths}</svg>\n'
    )


def blocks(x: float, y: float, gb: float, total: int, pool: float, one: float) -> list[str]:
    """`gb` of `total` GB, the first `pool` of them experts. A gap after every GB."""
    return [
        box(x, y, total * one, 24, FREE),
        box(x, y, gb * one, 24, REST),
        box(x, y, pool * one, 24, ACORN),
        *(box(x + i * one - 2, y, 2, 24, SOIL) for i in range(1, total + 1)),
    ]


def key(x: float, y: float, fill: str, words: str) -> str:
    return box(x, y - 11, 12, 12, fill) + text(x + 20, y, words, SOFT, 14)


def step(x: float, y: float, n: int) -> str:
    return box(x, y, 18, 18, INK) + middle(x + 9, y + 9, [str(n)])


def memory(ko: bool) -> None:
    one = 25
    parts = [
        text(32, 84, "SSD에 있는 모델 전체" if ko else "On the SSD: the whole model"),
        *blocks(32, 96, 31, 31, 18, one),
        text(808, 84, "31GB" if ko else "31 GB", more=' text-anchor="end" font-weight="600"'),
        text(
            32,
            158,
            "메모리에 있는 것(16GB Mac에서 짧은 질문에 답할 때)"
            if ko
            else "In memory: what it takes to answer a short question, on a Mac with 16 GB",
        ),
        *blocks(32, 170, 7.2, 16, 4.5, one),
        text(32 + 16 * one + 12, 188, "7.2GB" if ko else "7.2 GB", more=' font-weight="600"'),
        key(
            32,
            228,
            ACORN,
            "전문가: SSD에 10,240개 모두(18GB), 메모리에는 최근에 쓴 2,543개만(4.5GB)"
            if ko
            else "experts: all 10,240 on the SSD (18 GB), the 2,543 used last in memory (4.5 GB)",
        ),
        key(32, 254, REST, "나머지" if ko else "everything else"),
        key(182, 254, FREE, LEFT[ko]),
        text(808, 254, "한 칸 = 1GB" if ko else "1 block = 1 GB", SOFT, 14, ' text-anchor="end"'),
    ]
    title = "모델은 31GB, 메모리는 약 7.2GB" if ko else "A model of 31 GB in about 7.2 GB of memory"
    card("memory", "ko" if ko else "en", 278, title, parts)


def experts(ko: bool) -> None:
    layers, each, kept, top = 40, 256, 2543, 8
    luck = Random(8)
    now = {(layer, e) for layer in range(layers) for e in luck.sample(range(each), top)}
    others = [(la, e) for la in range(layers) for e in range(each) if (la, e) not in now]
    pool = set(luck.sample(others, kept - len(now)))
    assert len(now) == 320 and len(now | pool) == kept
    left, up = 32, 92

    def dots(which: set[tuple[int, int]], fill: str) -> str:
        d = "".join(f"M{left + 3 * e} {up + 3 * la}h2v2h-2z" for la, e in sorted(which))
        return f'<path fill="{fill}" d="{d}"/>'

    parts = [
        text(32, 78, "가로: 한 층의 전문가 256개" if ko else "across: the 256 experts of a layer",
             SOFT, 14),
        text(798, 78, "세로: 40개 층" if ko else "down: the 40 layers", SOFT, 14,
             ' text-anchor="end"'),
        f'<pattern id="d" x="{left}" y="{up}" width="3" height="3" patternUnits="userSpaceOnUse">'
        f'<path fill="{IDLE}" d="M0 0h2v2h-2z"/></pattern>',
        box(left, up, 3 * each, 3 * layers, "url(#d)"),
        dots(pool, ACORN),
        dots(now, NOW),
        key(32, 242, IDLE, "SSD: 10,240개 모두, 18GB" if ko else "on the SSD: all 10,240, 18 GB"),
        key(32, 268, ACORN, "메모리에도 있음: 최근에 쓴 2,543개, 4.5GB" if ko
            else "also in memory: the 2,543 used last, 4.5 GB"),
        key(32, 294, NOW, "이번 토큰이 쓰는 것: 층마다 8개" if ko
            else "used for this token: 8 in every layer"),
        text(798, 294, "켜진 자리는 예시" if ko else "which ones are lit is an example", SOFT, 14,
             ' text-anchor="end"'),
    ]  # fmt: skip
    title = "점 하나가 전문가 하나" if ko else "Every dot is one expert"
    card("experts", "ko" if ko else "en", 318, title, parts)


def layer(ko: bool) -> None:
    """The order of Engine.read, bring and expect, when some experts of layer 12 are missing."""

    def gpu(x: float, to: float, fill: str, lines: list[str]) -> str:
        return box(x, 78, to - x - 2, 56, fill) + middle((x + to) / 2 - 1, 106, lines)

    def down(x: float, y: float, to: float) -> str:
        return f'<path fill="{SOFT}" d="M{x} {y}h2V{to - 9}h4l-5 9l-5 -9h4z"/>'

    def pool(x: float, fill: str, gone: int, words: str) -> str:
        """The 8 experts of a layer, empty where the pool does not have them."""
        return "".join(
            [box(x + 14 * i, 180, 12, 12, FREE if i < gone else fill) for i in range(8)]
        ) + text(x + 14 * gone + 4, 213, words, SOFT, 14)

    lanes = [(106, "GPU"), (186, "풀" if ko else "pool"), (292, "SSD")]
    parts = [
        *(text(32, y + 5, name, more=' font-weight="600"') for y, name in lanes),
        *(box(32, y, 776, 1, FREE) for y in (156, 236, 348)),
        box(602, 78, 2, 270, FREE),
        gpu(92, 176, REST, ["11층의", "전문가 8개"] if ko else ["8 experts", "of layer 11"]),
        gpu(176, 296, ACORN, ["12층이 쓸", "8개를 고름"] if ko else ["layer 12", "chooses its 8"]),
        gpu(296, 372, ACORN, ["공용", "전문가"] if ko else ["shared", "expert"]),
        gpu(372, 466, NEXT, ["13층이 고를", "8개 예측"] if ko else ["a guess for", "layer 13"]),
        middle(534, 106, ["아주 작은 일로", "클럭 유지"] if ko
               else ["a tiny task keeps", "the clock up"], SOFT),
        gpu(604, 690, ACORN, ["12층의", "전문가 8개"] if ko else ["8 experts", "of layer 12"]),
        gpu(690, 810, NEXT, ["13층이 쓸", "8개를 고름"] if ko else ["layer 13", "chooses its 8"]),
        down(307, 136, 176),
        pool(302, ACORN, 2, "2개 없음" if ko else "2 missing"),
        down(314, 196, 306),
        box(302, 310, 268, 12, ACORN),
        box(302, 326, 300, 12, ACORN),
        text(612, 329, "먼저: 12층에 필요한 것" if ko else "first: what layer 12 needs", SOFT, 14),
        down(473, 136, 176),
        pool(468, NEXT, 3, "3개 없음" if ko else "3 missing"),
        down(487, 196, 250),
        *(box(476, 254 + 16 * i, to - 476, 12, NEXT) for i, to in enumerate((640, 676, 658))),
        text(690, 277, "그다음: 예측한 것" if ko else "then: the guess", SOFT, 14),
        step(176, 68, 1),
        step(278, 177, 2),
        step(296, 68, 3),
        step(444, 177, 4),
        step(604, 68, 5),
        text(32, 374, "시간은 왼쪽에서 오른쪽으로. 실제 비율이 아닌 예시" if ko
            else "Time runs from left to right. An example, not to scale", SOFT, 14),
    ]  # fmt: skip
    title = "층 하나를 계산하는 동안 일어나는 일" if ko else "What happens in one layer"
    card("layer", "ko" if ko else "en", 396, title, parts)


def situations(ko: bool) -> None:
    rows = [
        (7.2, "짧은 질문" if ko else "short questions"),
        (7.7, "2,600토큰 입력 뒤" if ko else "after a prompt of 2,600 tokens"),
        (7.9, "16,000토큰 입력 뒤" if ko else "after a prompt of 16,000 tokens"),
        (8.9, "서버, 한도 64,000토큰" if ko else "server, at its limit of 64,000"),
    ]
    x, one, parts = 316, 27, []
    for i, (gb, name) in enumerate(rows):
        y = 70 + 38 * i
        parts += [
            text(32, y + 17, name),
            *blocks(x, y, gb, 16, 4.5, one),
            text(
                808,
                y + 17,
                f"{gb}GB" if ko else f"{gb} GB",
                more=' text-anchor="end" font-weight="600"',
            ),
        ]
    parts += [
        key(32, 246, ACORN, "전문가 풀, 4.5GB" if ko else "pool of experts, 4.5 GB"),
        key(232, 246, REST, "나머지" if ko else "everything else"),
        key(382, 246, FREE, LEFT[ko]),
        text(808, 246, "한 칸 = 1GB" if ko else "1 block = 1 GB", SOFT, 14, ' text-anchor="end"'),
    ]
    title = "16GB Mac에서 잰 최대 메모리" if ko else "Most memory used, on a Mac with 16 GB"
    card("situations", "ko" if ko else "en", 270, title, parts)


def turbo(ko: bool) -> None:
    """One word: the numbers are those of the table in the READMEs."""
    choose, skipped = 62, 36

    def line(y: float, stop: int, run: int, gone: tuple[int, ...], guess: int) -> list[str]:
        """The GPU's work from left to right, and below it the experts of each layer."""
        x, parts = 32, list[str]()
        for name, missing in zip((1, 2, 40), gone, strict=True):
            if name == 40:
                parts.append(middle(x + skipped / 2 - 1, y + 22, ["…"], SOFT))
                x += skipped
            parts += [
                text(x, y - 8, f"{name}층" if ko else f"layer {name}", SOFT, 14),
                box(x, y, choose - 2, 44, REST),
                middle(x + choose / 2 - 1, y + 22, ["고르기" if ko else "choose"]),
            ]
            x += choose
            if stop:
                parts.append(middle(x + stop / 2 - 1, y + 22, ["멈춤" if ko else "stop"], SOFT))
            elif missing:
                x += 20  # the GPU waits for the SSD
            x += stop
            wide = 10 * run + 4
            words = ["전문가", f"{run}개"] if ko else [str(run), "experts"]
            parts += [box(x, y, wide - 2, 44, ACORN), middle(x + wide / 2 - 1, y + 22, words)]
            parts += [
                box(x + 1 + 10 * i, y + 52, 9, 9, IDLE if i < missing else ACORN)
                for i in range(run)
            ]
            x += wide
        words = ["다음 단어", "찍기"] if ko else ["guess", "next words"]
        if not stop:
            words = ["찍기"] if ko else ["guess"]
        return [*parts, box(x, y, guess - 2, 44, NEXT), middle(x + guess / 2 - 1, y + 22, words)]

    slow, fast = 112, 258
    parts = [
        text(32, 80, "터보 모드 끔" if ko else "without turbo mode", more=' font-weight="600"'),
        *line(slow, 58, 8, (2, 1, 1), 110),
        text(32, 226, "extreme 터보 모드" if ko else "with extreme turbo mode",
             more=' font-weight="600"'),
        *line(fast, 0, 5, (0, 1, 0), 54),
        step(174 if ko else 224, 212, 1),
        text(200 if ko else 250, 226, "40개 층을 한꺼번에 맡겨 멈추지 않음" if ko
             else "all 40 layers handed over at once, no stops", SOFT, 14),
        step(72, 306, 2),
        step(436, 240, 3),
        step(94, 240, 5),
        text(286, 319, "잠깐 기다림" if ko else "a short wait", SOFT, 14),
        text(510, 276, "초당 단어 수 1.9~2.5배" if ko else "1.9 to 2.5 times the words a second",
             more=' font-weight="600"'),
        text(510, 296, "답을 쓰는 동안, M5에서 잰 값" if ko
             else "while it writes, measured on an M5", SOFT, 14),
        box(32, 336, 776, 1, FREE),
        key(32, 362, ACORN, "메모리에 있던 전문가" if ko else "expert that was in memory"),
        key(262, 362, IDLE, "SSD에서 읽은 전문가" if ko else "expert read from the SSD"),
        text(32, 388, "시간은 왼쪽에서 오른쪽으로. 실제 비율이 아닌 예시. 4번은 그리지 않음" if ko
             else "Time runs from left to right. An example, not to scale. 4 is not drawn",
             SOFT, 14),
    ]  # fmt: skip
    title = "단어 하나를 만드는 동안" if ko else "One word, without and with extreme turbo mode"
    card("turbo", "ko" if ko else "en", 410, title, parts)


if __name__ == "__main__":
    acorn()
    for ko in (False, True):
        memory(ko)
        layer(ko)
        experts(ko)
        situations(ko)
        turbo(ko)
