"""The full-screen part. dotori is Korean for acorn: the experts of the model are the acorns, buried
on the SSD, and memory is the store for those used last."""

import asyncio
import math
import os
import shutil
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Any

import numpy as np
from rich.color import Color
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.geometry import Region
from textual.message import Message
from textual.screen import Screen
from textual.strip import Strip
from textual.theme import Theme
from textual.widget import Widget
from textual.widgets import Collapsible, Input, Markdown, OptionList, Static, TextArea
from textual.widgets.option_list import Option

from dotori import history, settings
from dotori.acorn import ACORN, COLOURS, FREE, INK, NEXT, NOW, PIXELS, SOFT, SOIL
from dotori.drawing import Drawing, Parts, page
from dotori.squirrel import A_SECOND, CHEER, HIGH, WIDE, Pose, paint, pose

LIGHT = COLOURS["h"]
SMALL = "▀", f"{COLOURS['c']} on {COLOURS['n']}"  # an acorn of one letter; the emoji is a chestnut


def acorn() -> Text:
    """The acorn of the README; a letter holds two pixels, one above the other."""
    picture = Text(no_wrap=True)
    for above, below in zip(PIXELS[::2], PIXELS[1::2], strict=True):
        for a, b in zip(above, below, strict=True):
            top, bottom = COLOURS.get(a), COLOURS.get(b)
            if top:
                picture.append("▀", f"{top} on {bottom}" if bottom else top)
            else:
                picture.append("▄" if bottom else " ", bottom or "")
        picture.append("\n")
    return picture


def store(values: dict[str, Any]) -> Text:
    """The memory of this Mac, a square for each GB (or more GB, on a large one), and what these
    settings take of it."""
    short, most = settings.memory(values)
    ram = settings.ram_gb()
    unit = max(1, math.ceil(ram / 32))
    text = Text()
    for n in range(round(ram / unit)):
        middle = (n + 0.5) * unit
        text.append("■ ", ACORN if middle < short else LIGHT if middle < most else FREE)
    text.append(f"  a square is {unit} GB\n", SOFT)
    text.append("■ ", ACORN).append(f"about {short:.1f} GB for a short question\n")
    text.append("■ ", LIGHT).append(f"up to {most:.1f} GB for {values['context']:,} tokens\n")
    text.append("■ ", FREE).append(f"for macOS and other programs, of {ram:.0f} GB")
    if settings.tight(values):
        text.append("\nThat is too much beside macOS and other programs: ", f"bold {LIGHT}")
        text.append("it can get very slow.", f"bold {LIGHT}")
    return text


class Told:
    """Something with parts that can be told what to say."""

    query_one: Any

    def tell(self, where: str, what: str | Text) -> None:
        part = self.query_one(where, Static)
        part.update(what if isinstance(what, Text) else Text(what))
        if where == "#note":
            part.display = bool(what)


class Burrow[Result](Told, App[Result]):
    """What the screens have in common."""

    ENABLE_COMMAND_PALETTE = False
    HORIZONTAL_BREAKPOINTS = [(0, "-narrow"), (76, "-wide")]
    VERTICAL_BREAKPOINTS = [(0, "-low"), (30, "-high")]
    CSS = f"""
    Screen {{ background: {SOIL}; color: {INK}; }}
    #title {{ padding: 1 2 0 2; color: {SOFT}; }}
    #store {{ padding: 1 2; height: auto; }}
    #body {{ height: 1fr; layout: horizontal; }}
    .-narrow #body {{ layout: vertical; }}
    OptionList, OptionList:focus {{
        background: {SOIL}; background-tint: {SOIL} 0%; border: none; padding: 0 1;
        height: 1fr; width: 1fr;
    }}
    OptionList > .option-list--option {{ color: {INK}; padding: 0 1; }}
    OptionList > .option-list--option-disabled {{ color: {LIGHT}; text-style: bold; }}
    OptionList > .option-list--option-highlighted,
    OptionList:focus > .option-list--option-highlighted {{
        background: {COLOURS["d"]}; color: {INK}; text-style: bold;
    }}
    .-wide #list, .-broad #list {{ width: 43; }}
    #side {{ width: 1fr; height: 1fr; padding: 0 2; border-left: solid {FREE}; }}
    .-narrow #side {{ width: 100%; height: auto; max-height: 60%; border-left: none; }}
    #edit, #edit:focus {{
        display: none; border: round {ACORN};
        background: {SOIL}; background-tint: {SOIL} 0%;
    }}
    #edit.open {{ display: block; }}
    #note {{ color: {LIGHT}; margin: 0 0 1 0; height: auto; }}
    #keys {{ padding: 1 2 0 2; height: 2; color: {SOFT}; }}
    .-low #title {{ padding: 0 2; }}
    .-low #keys {{ padding: 0 2; height: 1; }}
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_theme(
            Theme(
                "soil",
                primary=ACORN,
                secondary=NEXT,
                accent=LIGHT,
                foreground=INK,
                background=SOIL,
                surface=SOIL,
                panel=FREE,
            )
        )
        self.theme = "soil"

    def copy_to_clipboard(self, text: str) -> None:
        """Also for terminals that do not let a program copy, such as Apple's."""
        super().copy_to_clipboard(text)
        env = os.environ | {"LC_CTYPE": "UTF-8"}
        subprocess.run(["pbcopy"], input=text.encode(), env=env, check=False)


class Rows(OptionList):
    """A first click only shows what a row is about."""

    async def _on_click(self, event: events.Click) -> None:
        row = event.style.meta.get("option")
        if row is not None and row != self.highlighted:
            event.prevent_default()
            self.highlighted = row


class Settings(Told, Screen[None]):
    """The settings; `live` are those that a conversation takes over when it goes on."""

    BINDINGS = [
        Binding("left", "step(-1)"),
        Binding("right,space", "step(1)"),
        Binding("d", "default"),
        Binding("q,escape", "leave"),
    ]

    def __init__(self, live: Collection[str] = ()) -> None:
        super().__init__()
        self.live, self.leave = live, "q back" if live else "q quit"
        self.values, wrong = settings.load()
        self.folded = set(settings.FOLDED)
        self.warning = (
            f"The file: {'; '.join(wrong)}. The next change replaces it." if wrong else ""
        )

    def compose(self) -> ComposeResult:
        home = str(settings.path()).replace(str(Path.home()), "~")
        yield Static(
            Text.assemble(SMALL, (" dotori settings", f"bold {INK}"), f"   {home}"), id="title"
        )
        yield Static(id="store")
        with Container(id="body"):
            yield Rows(id="list")
            with VerticalScroll(id="side", can_focus=False):
                yield Input(id="edit", select_on_focus=False)
                yield Static(id="note")
                yield Static(id="about")
        yield Static(id="keys")

    def on_mount(self) -> None:
        self.list = self.query_one(Rows)
        self.edit = self.query_one(Input)
        self.fill()
        self.list.highlighted = 1  # below the first heading

    @property
    def here(self) -> str:
        """The setting that is chosen; the title of a group if that is."""
        return (self.list.highlighted_option and self.list.highlighted_option.id) or ""

    def row(self, name: str) -> Text:
        s, value = settings.SETTINGS[name], self.values[name]
        text = settings.shown(name, value)
        if name in ("model", "matrices") and value:
            text = Path(value).name
        row = Text(no_wrap=True, overflow="ellipsis")
        row.append("• ", LIGHT if value != s.default else FREE)
        return row.append(f"{s.label:22}").append(text, LIGHT if value != s.default else SOFT)

    def fill(self) -> None:
        rows: list[Option] = []
        for group, names in settings.GROUPS.items():
            changed = sum(self.values[n] != s.default for n, s in names.items())
            if group in settings.FOLDED:
                sign = "▸" if group in self.folded else "▾"
                more = f"{len(names)} settings" + (f", {changed} changed" if changed else "")
                rows.append(Option(Text(f"{sign} {group:22}{more}", LIGHT), id=group))
            else:
                rows.append(Option(Text(group), disabled=True))
            if group not in self.folded:
                rows += [Option(self.row(name), id=name) for name in names]
        here = self.here
        self.list.set_options(rows)
        if here:
            self.list.highlighted = self.list.get_option_index(here)

    def show(self) -> None:
        """What is chosen, and the memory with the value that is being typed."""
        name, values = self.here, self.values
        if self.edit.has_class("open"):
            try:
                values = values | {name: settings.check(name, self.edit.value)}
            except ValueError:
                pass  # not a value yet
        self.tell("#store", store(values))
        if name in settings.GROUPS:
            labels = [s.label for s in settings.GROUPS[name].values()]
            self.tell("#about", Text.assemble((name, "bold"), "\n\n" + "\n".join(labels)))
            self.tell("#keys", f"↑↓ choose   ⏎ open or close   {self.leave}")
            return
        s = settings.SETTINGS[name]
        text = Text.assemble((s.label, "bold"), f"\n\n{s.about[0].upper()}{s.about[1:]}.\n")
        if name in ("model", "matrices") and self.values[name]:
            text.append(f"\nNow {self.values[name]}")
        if s.choices:
            text.append(f"\nOne of {', '.join(s.choices)}")
        elif s.high:
            text.append(f"\nFrom {s.low:,} to {s.high:,}")
        text.append(f"\nDefault {settings.shown(name, s.default)}")
        flag = name.replace("_", "-")
        text.append(f"\n\n{name} in the file, --{flag} for one run", SOFT)
        self.tell("#about", text)
        if self.edit.has_class("open"):
            self.tell("#keys", "⏎ save   esc leave as it was   ^U clear")
        else:
            change = "←→ change" if s.choices else "⏎ change"
            self.tell("#keys", f"↑↓ choose   {change}   d default   {self.leave}")

    def change(self, value: Any) -> bool:
        name = self.here
        try:
            new = self.values | {name: settings.check(name, value)}
            settings.save(new)
        except ValueError as error:
            self.tell("#note", f"It {error}.")
            return False
        except OSError as error:
            self.tell("#note", f"Not saved: {error}")
            return False
        self.values = new
        self.list.replace_option_prompt(name, self.row(name))
        when = "answer" if name in self.live else "start"
        self.tell("#note", f"Saved. It counts from the next {when} on.")
        self.show()
        return True

    def close(self) -> None:
        self.edit.remove_class("open")
        self.list.disabled = False
        self.list.focus()
        self.show()

    def action_step(self, step: int) -> None:
        name = self.here
        if name in settings.SETTINGS and (choices := settings.SETTINGS[name].choices):
            self.change(choices[(choices.index(self.values[name]) + step) % len(choices)])

    def action_default(self) -> None:
        if self.here in settings.SETTINGS:
            self.change(settings.SETTINGS[self.here].default)

    def action_leave(self) -> None:
        if self.edit.has_class("open"):
            self.tell("#note", "")
            self.close()
        else:
            self.dismiss()

    def on_option_list_option_highlighted(self) -> None:
        self.tell("#note", self.warning)  # until the next move
        self.warning = ""
        self.show()

    def on_option_list_option_selected(self) -> None:
        name = self.here
        if name in settings.GROUPS:
            self.folded ^= {name}
            self.fill()
        elif settings.SETTINGS[name].choices:
            self.action_step(1)
        else:
            value = self.values[name]
            self.edit.password = name == "api_key"
            self.edit.value = "" if name == "api_key" or value is None else str(value)
            self.edit.cursor_position = len(self.edit.value)
            self.edit.add_class("open")
            self.list.disabled = True  # a click elsewhere must not change what is being typed
            self.edit.focus()
            self.tell("#note", "")
            self.show()

    def on_input_changed(self) -> None:
        self.show()

    def on_input_submitted(self) -> None:
        if self.change(self.edit.value):
            self.close()


class SettingsApp(Burrow[None]):
    """`dotori settings`."""

    def on_mount(self) -> None:
        self.push_screen(Settings(), lambda _: self.exit())


MANY = 6  # experts dug up for a word: from there on the squirrel digs. Turbo mode needs 2 to 7
LOOKS = 15  # a second, at what the model has done
SPARING = 3.0  # GB for experts: 1.5 GB less in all, answers were 12 to 16% slower than with 4.5
STEPS = {
    "The model": "The model takes 34 GB. Most of that are its 10,240 experts, the acorns: they "
    "stay buried on the SSD, and only those that are needed are dug up.",
    "Memory": "The experts used last stay in memory, the store. The larger it is, the less has to "
    "be dug up again. In brackets: what all of dotori takes.",
    "Length of a conversation": "How much the model remembers of a conversation, with its answers. "
    "1,000 tokens are about two pages of English.",
    "Thinking": "How long the model thinks before it answers. In a conversation /think changes it.",
    "Turbo mode": "On makes words come 1.7 to 1.8 times as fast, with all 8 experts. Extreme "
    "makes it 1.9 to 2.5 times with only 5, but then the model thinks longer, so it is best for "
    "short answers without thinking. In a conversation /turbo changes it.",
    "All set": "\n\n`dotori settings` changes this later. `dotori serve` is for other programs.",
}
LENGTHS = {16000: "a long chat", 64000: "about 120 pages", 128000: "about 250 pages"}
TURBO = "turbo", *settings.GROUPS["Turbo mode in detail"]
# need no new start
LIVE = (
    "think",
    "keep_thoughts",
    "squirrel",
    "context",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "floor",
    "repeats",
    *TURBO,
)
EFFORTS = {
    "off": "answers at once",
    "low": "a short thought first",
    "high": "longer, for harder questions",
    "xhigh": "as long as it likes; that can take minutes",
}


def downloaded() -> bool:
    from huggingface_hub import try_to_load_from_cache

    from dotori.cli import REPO

    return isinstance(try_to_load_from_cache(REPO, "experts.bin"), str)


def free_gb() -> float:
    """The room on the disk that a download goes to."""
    from huggingface_hub.constants import HF_HUB_CACHE

    folder = Path(HF_HUB_CACHE).absolute()
    while not folder.exists():
        folder = folder.parent
    return shutil.disk_usage(folder).free / 1e9


class Setup(Burrow[str]):
    """The first settings, one question after the other. Gives "start" or "saved"; None: the user
    left, and nothing was saved."""

    BINDINGS = [Binding("escape,left", "back"), Binding("q", "quit")]
    CSS = f"""{Burrow.CSS}
    #head {{ layout: horizontal; height: 9; padding: 1 2 0 2; }}
    #acorn {{ width: 19; }}
    #title {{ width: 1fr; padding: 2 0 0 0; }}
    .-low #head {{ height: 4; }}
    .-low #acorn {{ display: none; }}
    .-low #title {{ padding: 0; }}
    .-low #store {{ padding: 0 2; }}
    #about {{ padding: 1 2; height: auto; }}
    #list, #list:focus {{ height: auto; padding: 0 1; }}
    #edit, #edit:focus {{ margin: 0 2; }}
    #note {{ padding: 0 2; margin: 0; }}
    .-wide #list {{ width: 100%; }}
    #store {{ height: 1fr; }}
    """

    def __init__(self) -> None:
        super().__init__()
        self.values, _ = settings.load()
        self.step = 0
        self.ways: list[dict[str, Any] | str] = []  # what each choice sets, or else does
        if not settings.path().exists() and settings.tight(self.values):
            self.values["pool_gb"] = SPARING

    def compose(self) -> ComposeResult:
        with Container(id="head"):
            yield Static(acorn(), id="acorn")
            yield Static(id="title")
        yield Static(id="about")
        yield OptionList(id="list")
        yield Input(id="edit", placeholder="The folder; it can be dropped here")
        yield Static(id="note")
        yield Static(id="store")
        yield Static(id="keys")

    def on_mount(self) -> None:
        self.list, self.edit = self.query_one(OptionList), self.query_one(Input)
        self.ask()

    def choices(self) -> dict[str, dict[str, Any] | str]:
        v = self.values
        if self.step == 0:
            free = free_gb()
            get = f"Download it, once ({free:.0f} GB are free on this disk)"
            if downloaded():
                get = "Use the one that was downloaded before"
            elif free < 35:
                get = f"Download it: needs 35 GB, but only {free:.0f} GB are free on this disk"
            keep = {f"Use {v['model']}": {"model": v["model"]}} if v["model"] else {}
            way: dict[str, Any] | str = "full" if get.startswith("Download it:") else {"model": ""}
            return {**keep, get: way, "It is on this Mac: name the folder": "type"}
        if self.step == 1:
            fast = settings.SETTINGS["pool_gb"].default
            ways = {f"Fast: {fast} GB of experts": fast, f"Sparing: {SPARING} GB, slower": SPARING}
            return self.numbers("pool_gb", ways)
        if self.step == 2:
            return self.numbers("context", {f"{n:,} tokens, {x}": n for n, x in LENGTHS.items()})
        if self.step == 3:
            return {f"{how:6} {about}": {"think": how} for how, about in EFFORTS.items()}
        if self.step == 4:
            return {
                "On: faster, with all 8 experts": {"turbo": "on"},
                "Extreme: the fastest words, but longer thoughts": {"turbo": "extreme"},
                "Off: slower, probably best on battery": {"turbo": "off"},
            }
        return {"Save, and start to talk": "start", "Only save": "saved"}

    def numbers(self, name: str, ways: dict[str, Any]) -> dict[str, dict[str, Any] | str]:
        """The choices for a number, and what it is now if that is another one."""
        now = self.values[name]
        if now not in ways.values():
            ways = {f"As it is now: {settings.shown(name, now)}": now, **ways}
        most = {n: settings.memory(self.values | {name: n}) for n in ways.values()}
        end = "{0:.1f} to {1:.1f} GB" if name == "pool_gb" else "up to {1:.1f} GB"
        return {f"{words} ({end.format(*most[n])})": {name: n} for words, n in ways.items()}

    def ask(self) -> None:
        title, about = list(STEPS.items())[self.step]
        done = Text()
        for n in range(len(STEPS)):
            done.append(*(SMALL if n <= self.step else ("·", SOFT))).append(" ")
        self.tell("#title", done.append(f"\n\n{title}", f"bold {INK}"))
        if self.step == len(STEPS) - 1:
            names = ("model", "pool_gb", "context", "think", "turbo")
            rows = [(settings.SETTINGS[n].label, settings.shown(n, self.values[n])) for n in names]
            about = "\n".join(f"{label:22}{value}" for label, value in rows) + about
        self.tell("#about", about)
        self.tell("#note", "")
        choices = self.choices()
        self.ways = list(choices.values())
        self.list.set_options([Text(words) for words in choices])
        same = [isinstance(w, dict) and w.items() <= self.values.items() for w in self.ways]
        self.list.highlighted = same.index(True) if True in same else 0
        back = "esc back" if self.step else "esc quit"
        self.tell("#keys", f"↑↓ choose   ⏎ next   {back}")

    def on_option_list_option_highlighted(self) -> None:
        way = self.ways[self.list.highlighted or 0]
        values = self.values | (way if isinstance(way, dict) else {})
        self.tell("#store", store(values) if self.step else "")

    def on_option_list_option_selected(self) -> None:
        way = self.ways[self.list.highlighted or 0]
        if isinstance(way, dict):
            self.go_on(way)
        elif way == "type":
            self.list.disabled = True
            self.edit.add_class("open")
            self.edit.focus()
            self.tell("#keys", "⏎ next   esc back")
        elif way == "full":
            self.tell("#note", "Make room for it first, or name a folder that holds the model.")
        else:
            try:
                settings.save(self.values)
            except OSError as error:
                self.tell("#note", f"Not saved: {error}")
            else:
                self.exit(way)

    def go_on(self, new: dict[str, Any]) -> None:
        self.values |= new
        self.step += 1
        self.ask()

    def close(self) -> None:
        self.edit.remove_class("open")
        self.list.disabled = False
        self.list.focus()

    def on_input_submitted(self) -> None:
        try:
            folder = settings.check("model", self.edit.value or "?")
        except ValueError as error:
            return self.tell("#note", f"It {error}.")
        self.close()
        self.go_on({"model": folder})

    def action_back(self) -> None:
        if self.edit.has_class("open"):
            self.close()
            self.ask()
        elif self.step:
            self.step -= 1
            self.ask()
        else:
            self.exit()


class Question(TextArea):
    """Where the user writes. Enter sends it, and up in the first line brings earlier ones back."""

    BINDINGS = [Binding("ctrl+j,shift+enter,alt+enter", "new_line")]

    class Asked(Message):
        pass

    def __init__(self, **more: Any) -> None:
        super().__init__(**more)
        self.earlier: list[str] = []
        self.at = 0  # in `earlier`; its length: the new one, which `kept` holds meanwhile
        self.kept = ""

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Asked())

    def action_new_line(self) -> None:
        self.insert("\n")

    def sent(self) -> None:
        self.earlier.append(self.text)
        self.at, self.kept = len(self.earlier), ""
        self.text = ""

    def turn(self, step: int) -> None:
        if not 0 <= self.at + step <= len(self.earlier):
            return
        if self.at == len(self.earlier):
            self.kept = self.text
        self.at += step
        self.text = [*self.earlier, self.kept][self.at]
        self.move_cursor(self.document.end)

    def action_cursor_up(self, select: bool = False) -> None:
        if not select and self.wrapped_document.location_to_offset(self.cursor_location).y == 0:
            self.turn(-1)
        else:
            super().action_cursor_up(select)

    def action_cursor_down(self, select: bool = False) -> None:
        last = self.wrapped_document.location_to_offset(self.document.end).y
        here = self.wrapped_document.location_to_offset(self.cursor_location).y
        if not select and here == last:
            self.turn(1)
        else:
            super().action_cursor_down(select)

    def action_delete_right(self) -> None:
        if self.text:
            super().action_delete_right()
        else:  # Ctrl-D, as in a shell
            self.app.exit()

    def action_cursor_page_up(self) -> None:
        self.app.query_one("#log").scroll_page_up()

    def action_cursor_page_down(self) -> None:
        self.app.query_one("#log").scroll_page_down()


def ground(held: list[tuple[int, int]], new: set[tuple[int, int]], layers: int = 40) -> Text:
    """The store: a column for each layer of the model, as high as it has experts in memory, and
    bright where one has just been dug up."""
    count = Counter(layer for layer, _ in held)
    bright = {layer for layer, _ in new}
    top = max(count.values(), default=1)
    text = Text(no_wrap=True, overflow="ellipsis")
    for layer in range(layers):
        height = "▁▂▃▄▅▆▇█"[math.ceil(7 * count[layer] / top)]
        colour = NOW if layer in bright else ACORN if count[layer] else FREE
        text.append(height, colour)
    return text


@lru_cache(128)
def picture(p: Pose) -> tuple[np.ndarray, list[Strip]]:
    """The squirrel, kept: to paint it takes 2 ms, in which the model has to wait for Python."""
    pixels = paint(p)
    return pixels, strips(pixels)


@lru_cache(1024)
def colours(above: tuple[int, int, int], below: tuple[int, int, int]) -> Style:
    return Style(color=Color.from_rgb(*above), bgcolor=Color.from_rgb(*below))


def strips(pixels: np.ndarray) -> list[Strip]:
    """A picture as lines of letters that hold two pixels each, one above the other."""
    lines = []
    for above, below in zip(pixels[::2].tolist(), pixels[1::2].tolist(), strict=True):
        line = [
            Segment("▀", colours(tuple(a), tuple(b))) for a, b in zip(above, below, strict=True)
        ]
        lines.append(Strip(line, pixels.shape[1]).simplify())
    return lines


class Canvas(Widget):
    """A picture in the conversation."""

    def __init__(self) -> None:
        super().__init__()
        self.strips: list[Strip] = []

    def show(self, pixels: np.ndarray) -> None:
        self.strips = strips(pixels)
        self.styles.width, self.styles.height = pixels.shape[1], len(self.strips)
        self.refresh()

    def render_line(self, y: int) -> Strip:
        return self.strips[y] if y < len(self.strips) else Strip.blank(self.size.width)


class Sketch(Vertical):
    """A drawing of the model while it writes it: the picture, and the code below it."""

    EVERY = 0.2  # seconds

    def __init__(self) -> None:
        super().__init__()
        self.drawing, self.code, self.painted = Drawing(), "", 0.0
        self.canvas, self.lines = Canvas(), Static()
        self.box = Collapsible(self.lines, title="Drawing", collapsed=False)

    def compose(self) -> ComposeResult:
        yield self.canvas
        yield self.box

    async def write(self, new: str, room: tuple[int, int], end: bool = False) -> None:
        """`room`: letters and lines that the picture may take."""
        self.code += new
        self.drawing.feed(new)
        # while it is written only the end of it, not to push the picture away
        self.lines.update(Text(self.code if end else "\n".join(self.code[-600:].splitlines()[-4:])))
        if end or time.monotonic() - self.painted > self.EVERY:
            columns, rows = room
            pixels = await asyncio.to_thread(self.drawing.paint, columns, 2 * rows)
            self.painted = time.monotonic()
            if pixels is not None:
                self.canvas.show(pixels)
        if end:
            self.box.title = f"SVG, {len(self.code):,} letters (/open: in the browser)"
            self.box.collapsed = bool(self.canvas.strips)


class Choice(OptionList):
    """A question to the user in the conversation. `pick` gets the name of what they choose."""

    def __init__(self, title: str, options: dict[str, str], pick: Callable[[str], Any]) -> None:
        super().__init__(*(Option(Text(text), name) for name, text in options.items()))
        self.border_title, self.pick = title, pick


REPEATS = {
    "back": "Go back to before that and write on anew",
    "on": "Let it go on, it is meant to be so",
    "end": "End the answer here",
}


class Squirrel(Widget):
    """Sits beside the conversation and shows what the model is at. It has a timer of its own, which
    rests while there is no room for it; switched off, it is not made at all."""

    app: "Talk"

    def __init__(self) -> None:
        super().__init__()
        self.pixels = np.zeros((HIGH, WIDE, 3), np.uint8)
        self.strips: list[Strip] = []
        self.shown: Pose | None = None
        self.what, self.n = "sit", 0  # what it does, and for how many pictures
        self.unread, self.reading, self.turned = 0, 0, 99  # reading: for how many pictures
        self.digs, self.before = False, (0, 0)
        self.ticks, self.glad, self.worked = 0, 0, False

    def on_mount(self) -> None:
        self.timer = self.set_interval(1 / A_SECOND, self.move, pause=True)

    def on_show(self) -> None:
        self.timer.resume()

    def on_hide(self) -> None:
        self.timer.pause()

    def doing(self) -> str:
        talk, chat = self.app, self.app.chat
        if not talk.busy:
            if self.worked and talk.kind == "said" and not chat.stop:
                self.glad = len(CHEER)
            self.worked, self.glad = False, self.glad - 1
            return "cheer" if self.glad >= 0 else "sit"
        self.worked, self.glad = True, 0
        if not chat or talk.query(Choice):  # there it waits for the user
            return "sit"
        self.turned = 0 if chat.unread != self.unread else self.turned + 1
        self.unread = chat.unread
        self.reading = self.reading + 1 if chat.unread else 0
        if self.reading > A_SECOND:  # it does not fetch the book for a short question
            return "read"
        self.ticks += 1
        if self.ticks % (2 * A_SECOND) == 0:
            now = chat.engine.spent["missing"], chat.count
            missing, words = (n - b for n, b in zip(now, self.before, strict=True))
            self.digs, self.before = missing > MANY * words > 0, now
        if not talk.kind:
            return "sit"
        return "dig" if self.digs else "think" if talk.kind == "thought" else "eat"

    def move(self) -> None:
        what = self.doing()
        self.what, self.n = what, self.n + 1 if what == self.what else 0
        thinks = self.app.busy and self.app.kind == "thought"
        new = pose(what, self.n, self.turned, thinks)
        if new == self.shown:
            return
        before = self.pixels
        self.shown, (self.pixels, self.strips) = new, picture(new)
        if rows := (np.flatnonzero((self.pixels != before).any((1, 2))) // 2).tolist():
            self.refresh(Region(0, self.sky + rows[0], WIDE, rows[-1] - rows[0] + 1))

    @property
    def sky(self) -> int:
        """The empty lines above it."""
        return self.size.height - HIGH // 2

    def render_line(self, y: int) -> Strip:
        y -= self.sky
        if 0 <= y < len(self.strips):
            return self.strips[y]
        return Strip.blank(self.size.width, Style(bgcolor=SOIL))


class Talk(Burrow[None]):
    """A conversation. The model works in a thread of its own, which says in `news` what it has
    done; the screen looks there a few times a second, so that it does not hold up the model."""

    BINDINGS = [Binding("escape", "stop"), Binding("ctrl+q", "quit", priority=True)]
    HORIZONTAL_BREAKPOINTS = [*Burrow.HORIZONTAL_BREAKPOINTS, (110, "-broad")]
    CSS = f"""{Burrow.CSS}
    #status {{ padding: 0 2; height: 1; color: {SOFT}; }}
    #middle {{ height: 1fr; }}
    Squirrel {{ display: none; width: {WIDE}; height: 1fr; margin: 0 1; }}
    .-broad.-high Squirrel {{ display: block; }}
    #log {{ height: 1fr; padding: 0 2; scrollbar-size-vertical: 1; }}
    #hello {{ layout: horizontal; height: 9; margin: 1 0; }}
    #acorn {{ width: 19; }}
    #words {{ width: 1fr; }}
    .-low #hello {{ height: auto; }}
    .-low #acorn {{ display: none; }}
    .you {{ margin: 1 0 1 0; padding: 0 1; border-left: outer {ACORN}; height: auto; }}
    .note {{ margin: 0 0 1 0; color: {LIGHT}; }}
    .quiet {{ color: {SOFT}; margin: 0 0 1 0; }}
    Collapsible, Collapsible:focus-within {{
        background: {SOIL}; background-tint: {SOIL} 0%; border: none; padding: 0; margin: 0 0 1 0;
    }}
    CollapsibleTitle {{ color: {SOFT}; padding: 0; }}
    CollapsibleTitle:hover, CollapsibleTitle:focus {{ background: {FREE}; color: {INK}; }}
    Collapsible Contents {{ padding: 0 0 0 2; color: {SOFT}; }}
    Markdown {{ background: {SOIL}; padding: 0; margin: 0; }}
    Sketch {{ height: auto; }}
    Choice, Choice:focus {{
        height: auto; max-height: 12; margin: 0 0 1 0; border: round {ACORN}; background: {SOIL};
        border-title-color: {LIGHT};
    }}
    Canvas {{ height: 0; margin: 0 0 1 0; }}
    Question, Question:focus {{
        height: auto; max-height: 8; margin: 0 1; padding: 0 1;
        border: round {ACORN}; background: {SOIL}; background-tint: {SOIL} 0%;
        border-title-color: {SOIL}; border-title-background: {LIGHT}; border-title-style: bold;
    }}
    #ground {{ height: 1; padding: 0 2; }}
    #hints {{ height: 1; padding: 0 2; color: {SOFT}; }}
    """

    def __init__(self, args: Any, make: Callable[[], Any]) -> None:
        super().__init__()
        self.args, self.make = args, make
        self.chat: Any = None
        self.thread = ThreadPoolExecutor(1)
        self.news: SimpleQueue[tuple[str, str]] = SimpleQueue()
        self.failed: BaseException | None = None
        self.choice: SimpleQueue[str] = SimpleQueue()  # of the user, for `decide`
        self.record: list[str] = []  # what stays in the terminal afterwards
        self.busy = False  # with an answer
        self.answer: Markdown | None = None  # its text since the last drawing
        self.sketch: Sketch | None = None  # the drawing it is at
        self.held: set[tuple[int, int]] = set()
        self.turbo = "turbo mode off"  # what was said of it last
        self.ticks = 0
        self.drawn = 0.0, 0.0  # when something new was drawn, and what this thread had worked

    def compose(self) -> ComposeResult:
        yield Static(id="status")
        with Horizontal(id="middle"):
            with VerticalScroll(id="log", can_focus=False), Container(id="hello"):
                yield Static(acorn(), id="acorn")
                yield Static(id="words")
            if self.args.squirrel == "on":
                yield Squirrel()
        yield Question(
            placeholder="Ask, or: /continue /clear /save /picture /think /turbo /settings /exit"
        )
        yield Static(id="ground")
        yield Static("⏎ send   ^J new line   esc stop   ↑ last question   ^D quit", id="hints")

    def on_mount(self) -> None:
        self.log_, self.question = self.query_one("#log"), self.query_one(Question)
        self.tell(
            "#words",
            Text.assemble(
                ("dotori", f"bold {LIGHT}"),
                "\n\nA squirrel buries its acorns and digs up those it needs. Here the acorns are "
                "the 10,240 experts of Qwen4-35B-A3B, buried on the SSD.\n\n",
                ("The line at the bottom is the store in memory: a column for each of the 40 "
                 "layers, bright where an expert was just dug up.", SOFT),
            ),
        )  # fmt: skip
        self.log_.anchor()
        self.question.focus()
        self.thread.submit(self.open)
        self.look_at_all()
        self.set_interval(1 / LOOKS, self.look)

    # In the thread of the model:

    def open(self) -> None:
        try:
            self.chat = self.make()
            self.chat.decide = self.decide
        except BaseException as error:
            self.failed = error
            self.news.put(("failed", ""))

    def work(self, do: Callable[[], Iterable[tuple[str, str]]]) -> None:
        if not self.chat:
            return
        try:
            for piece in do():
                self.news.put(piece)
        except (OSError, ValueError) as error:
            self.news.put(("note", str(error)))
        except BaseException as error:
            self.failed = error
            self.news.put(("failed", ""))
        self.news.put(("end", ""))

    def decide(self) -> str:
        """Asks the user about an answer that repeats itself, and waits."""
        self.choice = SimpleQueue()
        self.news.put(("choice", ""))
        while not self.chat.stop:
            try:
                return self.choice.get(timeout=0.1)
            except Empty:
                pass
        return "end"

    def think(self, effort: str) -> Iterator[tuple[str, str]]:
        if effort:
            self.chat.think(effort)
        yield "note", f"Thinking: {self.chat.effort} ({', '.join(settings.THINK)})"

    def switch(self, turbo: str) -> Iterator[tuple[str, str]]:
        from dotori.cli import turbo_mode

        before = turbo_mode(self.chat.engine)
        if turbo:
            self.chat.switch(turbo)
        if turbo_mode(self.chat.engine) == before:  # `look` tells what is new
            yield "note", before

    def store(self, name: str) -> Iterator[tuple[str, str]]:
        from dotori.cli import store

        yield "note", store(self.chat, name)

    def ask(self, text: str) -> Iterator[tuple[str, str]]:
        from dotori.cli import dropped

        yield from self.chat.ask(*dropped(text))
        self.chat.save()

    def resume(self, file: Path) -> Iterator[tuple[str, str]]:
        self.chat.resume(file)
        yield "resumed", ""

    def adopt(self, new: dict[str, Any]) -> None:
        if self.chat:
            vars(self.args).update(new)
            self.chat.think(new.get("think", self.chat.effort))
            if not new.keys().isdisjoint(TURBO):
                self.chat.tune()

    # On the screen:

    def open_settings(self) -> None:
        screen = Settings(LIVE)
        before = screen.values

        async def back(_: None) -> None:
            new = {n: v for n, v in screen.values.items() if v != before[n]}
            if squirrel := new.pop("squirrel", ""):  # it comes or goes at once
                await self.query(Squirrel).remove()
                if squirrel == "on":
                    await self.query_one("#middle").mount(Squirrel())
            # only what was changed: the rest may have come from flags or /think
            self.thread.submit(self.adopt, {n: v for n, v in new.items() if n in LIVE})
            for when, live in ("answer", True), ("start", False):
                names = [n for n in new if (n in LIVE) == live]
                if names:
                    what = ", ".join(
                        f"{settings.SETTINGS[n].label}: {settings.shown(n, new[n])}" for n in names
                    )
                    note = Static(Text(f"From the next {when} on: {what}"), classes="note")
                    await self.log_.mount(note)

        self.push_screen(screen, back)

    async def on_question_asked(self) -> None:
        text = self.question.text.strip()
        if text == "/exit":
            return self.exit()
        if text in ("/settings", "/setting"):  # also during an answer, which goes on
            self.question.sent()
            return self.open_settings()
        if text == "/open":
            self.question.sent()
            return await self.browse()
        if not text or self.busy:  # what is written stays there
            return
        from dotori.cli import value_of

        self.question.sent()
        await self.chosen()
        if text == "/clear":
            self.thread.submit(lambda: self.chat and self.chat.clear())
            return await self.empty()
        if text == "/continue":
            return await self.offer()
        self.busy, self.said, self.thought, self.kind = True, "", "", ""
        self.parts, self.answer, self.sketch = Parts(), None, None
        self.asked = f"> {text}\n\n"
        self.record.append(self.asked)
        self.wait = Static(classes="quiet")
        await self.log_.mount(Static(Text(text), classes="you"), self.wait)
        self.log_.anchor()
        if (effort := value_of("/think", text)) is not None:
            self.thread.submit(self.work, lambda: self.think(effort))
        elif (turbo := value_of("/turbo", text)) is not None:
            self.thread.submit(self.work, lambda: self.switch(turbo))
        elif (name := value_of("/save", text)) is not None:
            self.thread.submit(self.work, lambda: self.store(name))
        else:
            self.thread.submit(self.work, lambda: self.ask(text))

    async def look(self) -> None:
        from dotori.cli import turbo_mode

        self.ticks += 1
        # The longer an answer, the longer it takes to draw: do it less often then, so that at most
        # a fifth of the time goes there and not to the model.
        since, spent = self.drawn
        if time.monotonic() - since < 5 * (time.thread_time() - spent):
            return
        pieces: list[tuple[str, str]] = []
        while not self.news.empty():
            kind, text = self.news.get()
            if pieces and pieces[-1][0] == kind:
                text = pieces.pop()[1] + text
            pieces.append((kind, text))
        for kind, text in pieces:
            if kind == "failed":
                return self.exit()
            if kind == "note":
                self.record[-1] += f"{text}\n\n"
                await self.log_.mount(Static(Text(text), classes="note"), before=self.wait)
            elif kind == "choice":
                title = "The answer seems to repeat itself (⏎ choose)"
                await self.log_.mount(
                    choice := Choice(title, REPEATS, self.choice.put), before=self.wait
                )
                if not self.question.text:  # else the user is writing; tab leads there too
                    choice.focus()
            elif kind == "resumed":
                await self.show()
            elif kind == "back":
                await self.back()
            elif kind == "end":
                await self.end()
            elif text:
                await self.add(kind, text)
        if pieces:
            self.drawn = time.monotonic(), time.thread_time()
        if self.chat and (turbo := turbo_mode(self.chat.engine)) != self.turbo:
            self.turbo = turbo
            note = Static(Text(turbo), classes="note")
            await self.log_.mount(note, before=self.wait if self.busy else None)
        if pieces or self.ticks % 4 == 0:
            self.look_at_all()

    async def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if isinstance(event.option_list, Choice):
            await self.chosen()
            if done := event.option_list.pick(str(event.option_id)):
                await done

    async def browse(self) -> None:
        """The last finished drawing, in the browser."""
        drawn = [s for s in self.query(Sketch) if s is not self.sketch]
        if drawn:
            file = page(drawn[-1].code)
            done = await asyncio.to_thread(subprocess.run, ["/usr/bin/open", file])
            told = f"The drawing: {file.with_suffix('.svg')}"
            if done.returncode:
                told += " (no browser could be opened)"
        else:
            told = "There is no drawing yet."
        before = self.wait if self.busy else None
        await self.log_.mount(Static(Text(told), classes="note"), before=before)

    async def empty(self) -> None:
        """For another conversation."""
        await self.log_.remove_children([w for w in self.log_.children if w.id != "hello"])

    async def offer(self) -> None:
        """The conversations on the disk, to go on with one."""
        before = {str(file): text for file, text in history.latest(self.chat and self.chat.file)}
        if not before:
            return await self.log_.mount(
                Static("There is no earlier conversation.", classes="note")
            )

        async def pick(file: str) -> None:
            self.busy, self.kind, self.wait = True, "", Static(classes="quiet")
            await self.log_.mount(self.wait)
            self.thread.submit(self.work, lambda: self.resume(Path(file)))

        title = "Go on with (⏎ choose, esc leave)"
        await self.log_.mount(choice := Choice(title, before, pick))
        self.log_.anchor()
        choice.focus()

    async def show(self) -> None:
        """All of a conversation that came from the disk."""
        await self.empty()
        self.wait = Static(classes="quiet")
        await self.log_.mount(self.wait)
        for m in self.chat.messages:
            text = history.text(m)
            if m["role"] == "user":
                self.record.append(f"> {text}\n\n")
                await self.log_.mount(Static(Text(text), classes="you"), before=self.wait)
                continue
            if thought := m.get("reasoning_content"):
                box = Collapsible(Static(Text(thought)), title="Thinking", collapsed=True)
                await self.log_.mount(box, before=self.wait)
            self.record[-1] += f"{text}\n\n"
            self.parts, self.answer, self.sketch = Parts(), None, None
            await self.say(text, end=True)
        self.log_.anchor()

    async def chosen(self) -> None:
        if gone := self.query(Choice):
            await gone.remove()
            self.question.focus()

    async def back(self) -> None:
        """The answer comes anew."""
        shown = list(self.log_.children)
        you = max(i for i, w in enumerate(shown) if w.has_class("you"))
        await self.log_.remove_children(
            [w for w in shown[you + 1 :] if w is not self.wait and not w.has_class("note")]
        )
        self.said, self.thought, self.kind = "", "", ""
        self.parts, self.answer, self.sketch = Parts(), None, None
        self.record[-1] = self.asked

    async def add(self, kind: str, text: str) -> None:
        if kind == "thought":
            if not self.kind:
                self.thoughts = Static()
                self.box = Collapsible(self.thoughts, title="Thinking", collapsed=False)
                await self.log_.mount(self.box, before=self.wait)
            self.thought += text
            self.thoughts.update(Text(self.thought[-2000:].strip()))  # all of it once it is folded
        else:
            if self.kind != "said":
                self.fold()
            self.said += text
            self.record[-1] += text
            await self.say(text)
        self.kind = kind

    async def say(self, text: str, end: bool = False) -> None:
        """A piece of the answer: text, or of a drawing."""
        for kind, new in self.parts.feed(text, end):
            if kind == "text":
                if not self.answer:
                    if not new.strip():
                        continue
                    self.answer = Markdown()
                    await self.log_.mount(self.answer, before=self.wait)
                await self.answer.append(new)
                continue
            self.answer = None
            if not self.sketch:
                self.sketch = Sketch()
                await self.log_.mount(self.sketch, before=self.wait)
            size = self.log_.scrollable_content_region
            room = max(1, size.width), max(4, size.height - 8)
            await self.sketch.write(new, room, end=kind == "done")
            if kind == "done":
                self.sketch = None

    def fold(self) -> None:
        if self.thought:
            self.thoughts.update(Text(self.thought.strip()))
            self.box.title = f"Thought for {self.chat.thoughts:,} tokens"
            self.box.collapsed = True

    async def end(self) -> None:
        self.busy = False
        await self.chosen()
        if self.kind == "said":
            await self.say("", end=True)
            self.record[-1] = self.record[-1].rstrip() + "\n\n"
        if self.kind:
            c = self.chat
            self.wait.update(Text(f"{c.count:,} tokens, {c.speed:.1f} a second"))
        else:
            await self.wait.remove()

    def look_at_all(self) -> None:
        """The numbers around the conversation."""
        from dotori.cli import memory_gb, turbo_name

        if not self.query("#status"):  # it is being closed
            return
        c = self.chat
        think = c.effort if c else self.args.think
        text = Text.assemble(SMALL, (" dotori", f"bold {INK}"), no_wrap=True, overflow="ellipsis")
        self.question.border_title = f"{turbo_name(c.engine)} on" if c and c.engine.turbo else ""
        text.append(f"   think {think} · {c.size if c else 0:,} / {self.args.context:,} ")
        self.tell("#status", text.append(f"tokens · {memory_gb():.1f} GB"))

        held = c.held() if c else []
        new = set(held) - self.held if self.busy else set()
        self.held = set(held)
        text = ground(held, new)
        text.append(f"  {len(held):,} acorns" if c else "  Opening the model", SOFT)
        if c and c.count:
            text.append(f" · {c.dug:.0f} dug up a word", SOFT)
        self.tell("#ground", text)

        if self.busy and not self.query(Choice):  # there it waits for the user
            what = "Digging"
            if c and c.unread:
                what = f"Reading, {c.unread:,} tokens to go"
            elif not c:
                what = "Opening the model"
            roll = self.ticks // 4 % 4
            text = Text.assemble(f"{what} {'· ' * roll}", SMALL, " ·" * (3 - roll))
            if self.kind and c.speed:  # before, it is that of the last answer
                text.append(f"  {c.speed:.1f} tokens/s")
            self.wait.update(text)

    async def action_stop(self) -> None:
        if not self.busy:
            await self.chosen()
        elif self.chat:
            self.chat.stop = True

    def action_help_quit(self) -> None:
        """Ctrl-C with nothing selected that it could copy."""
        if self.chat and self.busy:
            self.chat.stop = True

    def talk(self) -> None:
        """Runs it, and leaves the conversation in the terminal."""
        self.run()
        if self.chat:
            self.chat.stop = True
        self.thread.submit(lambda: self.chat and self.chat.engine.close())
        self.thread.shutdown()
        print("".join(self.record), end="", flush=True)
        if self.failed:
            raise self.failed
