"""The squirrel beside a conversation. It shows what the model is at: it reads the question in a
book, thinks, digs for experts on the SSD, eats those that are there, and cheers at the end."""

import math
from typing import Any, NamedTuple

import numpy as np

from dotori.acorn import COLOURS, INK, NEXT, SOIL

WIDE, HIGH = 34, 34  # pixels; a letter holds two, one above the other
A_SECOND = 4  # pictures

BODY = """
...kkkk.................
..koooook......k..k.....
.koorrrook....krkkrk....
.korrrrrok....krrrrk....
korrRRrrrok..krrrrrrk...
korrRkRrrok..krrrerrrk..
korrRkkrrok..krrrrrrbkk.
.korrRkkrrk..kprrrbbbbek
.kkorrkkrrk..krrrbbbbkk.
..korrrkrrkkkrrrbbbkk...
...korrrrrkrrrrrbbk.....
...kkorrrkrrrrrbbbk.....
....korrkrrrrrrbrrkk....
....kkrrkrrrrrbbkrrrk...
.....kRrkrrRrrbbbkkkk...
.....kkRkrrrRrbbbk......
......kkkrrrRrbbbk......
........kRRrrrbbk.......
........kkrrrkkrrkk.....
.........kkkkkkkkkkk....
""".split()
FEET = {
    "air": ["........kRRrrrbbk.......", ".......krrkkkkrrrk......", ".......kkk....kkkk......"],
    "kick": [".......kRRRrrrbbk.......", "....kkrrkk.kkrrk........", "....kkkk.....kkk........"],
    "land": ["........kRRrrrbbkk......", "........kkrrkkrrrrk.....", "..........kkk..kkkk....."],
}
NUT = "..k..", ".ccc.", "ccccc", "hnnns", ".nns.", "..k.."
BOOK = (
    "kkkkkkkkk",  # without it the pages run into the light fur of the chin
    "kwwwkwwwk",
    "BwwwkwwwB",
    "BwllkllwB",
    "BwwwkwwwB",
    "BwllkllwB",
    "BwwwkwwwB",
    "BBBBkBBBB",
)
CLOUD = (
    "...IIII.III....",
    ".IIIIIIIIIIII..",
    "IIIIIIIIIIIIII.",
    "IIIIIIIIIIIIIII",
    "IIIIIIIIIIIIIII",
    ".IIIIIIIIIIIII.",
    "..IIII..IIII...",
)
# without an outline, the body begins there, in the rows from 8 on; before that is the tail
LEFT = 13, 10, 10, 9, 8, 8, 8, 8, 8, 8, 8, 9
PAINT = COLOURS | {
    "r": "#b5562b",  # fur: middle, shade, light
    "R": "#8c3d1e",
    "o": "#d9773c",
    "b": "#f7dcb4",  # belly
    "e": "#1a0f0a",
    "p": "#e8a08a",
    "B": NEXT,
    "I": INK,
    "i": "#dccbb6",
}
NAMES = "." + "".join(PAINT)
RGB = np.array([list(bytes.fromhex(c[1:])) for c in (SOIL, *PAINT.values())], np.uint8)
# the bones of the tail: angle, length, and how thick it is where they begin and end
ANGLES = 138, 122, 108, 94, 84, 130, 186, 240
LENGTHS = np.array([2.1, 2.1, 2.1, 2.1, 1.9, 1.9, 1.9, 1.8])
THICK = np.array([1.8, 2.6, 3.5, 4.3, 4.8, 4.7, 4, 3.1, 2.2])


class Pose(NamedTuple):
    """Where its parts are; the numbers are half pixels, `turn` and `sway` of the tail degrees."""

    up: float = 0  # of a jump, from 0 to 1
    down: int = 0  # how far the knees are bent
    lean: int = 0
    head: int = 0  # lower
    turn: int = 0
    arm: tuple[int, int] = (0, 0)
    feet: str = ""
    other: tuple[int, int] | None = None  # the arm behind
    back: bool = False  # it looks behind it
    ear: int = 0
    sniff: int = 0
    blink: bool = False
    wave: int = 0  # of the tail, in twelfths of a round
    sway: int = 3
    nut: bool = False
    book: tuple[int, int] | None = None
    page: int = 0  # 1 to 3: it is being turned
    cloud: int = 0  # 1 to 3: it comes, and from 4 on with none to three dark dots


# a jump for joy: up, down, lean, head, turn, arm, feet
CHEER = (
    (0, 3, 0, 2, -4, (0, 2), ""),
    (0.3, -2, 1, -1, 10, (1, -5), "kick"),
    (0.85, -1, 1, -1, 16, (1, -8), "air"),
    (1, 0, 0, -1, 8, (1, -7), "air"),
    (0.75, 0, 0, 0, -4, (1, -7), "air"),
    (0.1, 0, 0, 1, -12, (1, -4), "land"),
    (0, 4, 0, 2, -4, (0, 0), ""),
    (0, 1, 0, 0, 2, (0, 0), ""),
)


def pose(mode: str, n: int, turned: int = 99, cloud: bool = False) -> Pose:
    """Picture `n` of what it does. `turned`: how many pictures ago it was done with a page.
    There are few different ones, so that each is painted once and then kept."""
    if mode == "cheer":
        up, down, lean, head, turn, arm, feet = CHEER[min(n, len(CHEER) - 1)]
        return Pose(up, down, lean, head, turn, arm, feet, (arm[0] + 2, arm[1] - 1), wave=n, sway=2)
    if mode == "read":
        if n < 2:
            return Pose(back=True, head=1, arm=(-3, 0), other=(0, 0))
        if n < 4:  # it had the book behind its back
            return Pose(back=True, arm=(-3, 0), other=(0, 0), book=(7, 5))
        if n < 5:
            return Pose(arm=(1, -3), other=(0, -3), book=(17, 5))
        page = turned + 1 if turned < 3 else 0
        return Pose(
            head=2, turn=-4, arm=(1, -1 if page else 1), other=(2, 1), book=(18, 9), page=page,
            wave=n // 2 % 12, blink=n % 24 == 20,
        )  # fmt: skip
    bubble = (n + 1 if n < 3 else 4 + n // 2 % 4) if cloud else 0
    if mode == "think":
        return Pose(
            head=-1, arm=(-2, -4 + (n % 12 < 2)), wave=n // 2 % 12, sway=4, blink=n % 24 == 18,
            cloud=bubble,
        )  # fmt: skip
    if mode == "dig":
        a = n % 6 * math.pi / 3
        x, y = round(math.cos(a) * 2), round(math.sin(a) * 3)
        return Pose(
            down=2 + n % 2, lean=4, head=3 + n % 2, arm=(1 + x, 3 + y), other=(2 - x, 3 - y),
            wave=n % 12, sway=4, cloud=bubble,
        )  # fmt: skip
    if mode == "eat":
        i, wave = n % 12, n % 12
        if i < 9:
            return Pose(head=1 + i % 2, arm=(0, -(i % 2)), nut=True, wave=wave)
        return Pose(head=-1, arm=(0, 2), nut=True, wave=wave, sniff=i % 2)  # it chews and looks up
    i = n % 40  # it waits, and moves little: each new picture takes a bit of work
    return Pose(
        down=int(i % 20 > 9), head=int(i % 20 > 9), blink=i in (13, 31), ear=-(i == 22),
        sniff=-(i in (26, 28)),
    )  # fmt: skip


def paint(p: Pose) -> np.ndarray:
    """The picture: HIGH x WIDE x 3. It is put together in half pixels."""
    grid = np.zeros((64, 96), np.uint8)

    def put(c: str, x: float, y: float) -> None:
        if c != ".":
            i, j = math.floor(2 * x + 0.5) + 24, math.floor(2 * y + 0.5) + 24
            grid[j : j + 2, i : i + 2] = NAMES.index(c)

    def draw(rows: tuple[str, ...], x: float, y: float) -> None:
        for j, row in enumerate(rows):
            for i, c in enumerate(row):
                put(c, x + i, y + j)

    def arm(at: tuple[int, int], behind: bool = False) -> None:
        for j in 12, 13, 14:
            for i, c in enumerate(BODY[j]):
                if i > 15 and (j > 12 or i < 20):
                    put("R" if behind and c == "r" else c, i + at[0] / 2, j + at[1] / 2)

    def book() -> None:
        if p.book:
            draw(BOOK, p.book[0], p.book[1] - 1)
        if p.book and p.page:  # its edge goes over the lines; higher, it would touch the face
            draw(("k", "k", "k", "k", "k"), p.book[0] + (6, 4, 2)[p.page - 1], p.book[1])

    grid[24 - 18 : 24 + 38, 24 - 22 : 24 + 40] = np.kron(tail(p), np.ones((2, 2), np.uint8))
    if p.back:
        book()
    if p.other:
        arm(p.other, behind=True)
    for j in range(8, len(BODY)):
        feet = p.feet and j > 16
        row = FEET[p.feet][j - 17] if feet else BODY[j]
        for i, c in enumerate(row):
            if 11 < j < 15 and i > 14:  # there is the arm in the drawing
                c = "b" if i < 17 else "k" if i == 17 else "."
            if feet or i >= LEFT[j - 8]:
                put(c, i, j)
    for j in range(1, 9):
        for i, c in enumerate(BODY[j]):
            if i > 10:
                x = i + p.ear / 2 * (j < 3 and i < 16)
                y = j + (p.head + p.sniff * (i > 20)) / 2
                put("R" if p.blink and c == "e" and j == 5 else c, 34 - x if p.back else x, y)
    if p.nut:
        draw(NUT, 17 + p.arm[0] / 2, 8 + p.arm[1] / 2)
    if not p.back:
        book()
    arm(p.arm)

    rows = list(grid)
    for j in (55, 51, 47, 45)[: max(0, p.down)]:  # the knees bend
        rows = [np.zeros_like(rows[0]), *rows[:j], *rows[j + 1 :]]
    for _ in range(-p.down):  # it stretches
        rows = [*rows[1:48], rows[47], *rows[48:]]
    rows = [np.roll(r, math.floor(p.lean * (64 - j) / 40 + 0.5)) for j, r in enumerate(rows)]
    whole = np.zeros((HIGH, WIDE), np.uint8)
    top = 2 - round(5 * p.up)
    small = np.stack(rows)[::2, 12 : 12 + 2 * WIDE : 2]
    whole[max(0, top) : top + 32] = small[max(0, -top) :]
    whole = whole[:, ::-1].copy()  # it is drawn looking to the right, but the conversation is left
    if p.cloud:
        whole[11, 10] = NAMES.index("I")
    if p.cloud > 1:
        whole[8:10, 11:13] = NAMES.index("I")
    if p.cloud > 2:
        whole[:7, 9:24] = [[NAMES.index(c) for c in row] for row in CLOUD]
        for dot in range(3):
            whole[3:5, 12 + 4 * dot : 14 + 4 * dot] = NAMES.index("c" if p.cloud - 4 > dot else "i")
    return RGB[whole]


def tail(p: Pose) -> np.ndarray:
    """A rope of short bones whose tip curls away from the back; x is -11 to 19, y -9 to 18."""
    n = np.arange(len(ANGLES))
    waves = np.sin(p.wave * math.pi / 6 - n * 0.55) * p.sway * n
    angles = np.radians(ANGLES + p.turn * np.minimum(1, (n + 1) / 4) + waves)
    bones = np.stack([np.cos(angles), -np.sin(angles)], 1) * LENGTHS[:, None]
    ends = np.array([8.2, 15]) + np.concatenate([[[0, 0]], np.cumsum(bones, 0)])
    y, x = np.mgrid[-9:19, -11:20] + 0.5
    to = np.stack([x, y], -1)[:, :, None] - ends[:-1]
    along = np.clip((to * bones).sum(-1) / LENGTHS**2, 0, 1)
    off = to - bones * along[..., None]
    thick = THICK[:-1] + (THICK[1:] - THICK[:-1]) * along
    far = np.hypot(off[..., 0], off[..., 1]) - thick  # from the edge; less than 0 is inside
    best = far.argmin(-1)[..., None]

    def there(a: Any) -> np.ndarray:
        return np.take_along_axis(a, best, -1)[..., 0]

    d, u = there(far), there(n + along)
    side = there((off[..., 1] * bones[:, 0] - off[..., 0] * bones[:, 1]) / LENGTHS / thick)
    middle = abs(side + 0.05)
    names = np.select(
        [d >= 0, d >= -0.95, (middle < 0.17) & (u > 2) & (u < 5.2), (middle < 0.4) & (u < 6.2),
         ((side < 0) & (d > -2.6)) | ((u > 4.6) & (d > -2.1))],
        [NAMES.index(c) for c in ".kkRo"], NAMES.index("r"),
    )  # fmt: skip
    return names.astype(np.uint8)
