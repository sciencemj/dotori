"""The full-screen part. dotori is Korean for acorn: the experts of the model are the acorns, buried
on the SSD, and memory is the store for those used last."""

import math
import os
import subprocess
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, VerticalScroll
from textual.theme import Theme
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from dotori import settings
from dotori.acorn import ACORN, COLOURS, FREE, INK, NEXT, PIXELS, SOFT, SOIL

LIGHT = COLOURS["h"]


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


class Burrow[Result](App[Result]):
    """What the screens have in common."""

    ENABLE_COMMAND_PALETTE = False
    HORIZONTAL_BREAKPOINTS = [(0, "-narrow"), (76, "-wide")]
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
    #side {{ width: 1fr; height: 1fr; padding: 0 2; border-left: solid {FREE}; }}
    .-narrow #side {{ width: 100%; height: auto; max-height: 40%; border-left: none; }}
    #edit, #edit:focus {{
        display: none; margin: 1 0 0 0; border: round {ACORN};
        background: {SOIL}; background-tint: {SOIL} 0%;
    }}
    #edit.open {{ display: block; }}
    #note {{ color: {LIGHT}; margin: 1 0 0 0; height: auto; }}
    #keys {{ padding: 1 2 0 2; height: 2; color: {SOFT}; }}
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

    def tell(self, where: str, what: str | Text) -> None:
        self.query_one(where, Static).update(what if isinstance(what, Text) else Text(what))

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


class Settings(Burrow[None]):
    BINDINGS = [
        Binding("left", "step(-1)"),
        Binding("right,space", "step(1)"),
        Binding("d", "default"),
        Binding("q,escape", "leave"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.values, wrong = settings.load()
        self.folded = {"Server", "Advanced"}
        self.warning = (
            f"The file: {'; '.join(wrong)}. The next change replaces it." if wrong else ""
        )

    def compose(self) -> ComposeResult:
        home = str(settings.path()).replace(str(Path.home()), "~")
        yield Static(Text.assemble(("🌰 dotori settings", f"bold {INK}"), f"   {home}"), id="title")
        yield Static(id="store")
        with Container(id="body"):
            yield Rows(id="list")
            with VerticalScroll(id="side", can_focus=False):
                yield Static(id="about")
                yield Input(id="edit", select_on_focus=False)
                yield Static(id="note")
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
        if name == "model" and value:
            text = Path(value).name
        row = Text(no_wrap=True, overflow="ellipsis")
        row.append("• ", LIGHT if value != s.default else FREE)
        return row.append(f"{s.label:22}").append(text, LIGHT if value != s.default else SOFT)

    def fill(self) -> None:
        rows: list[Option] = []
        for group, names in settings.GROUPS.items():
            changed = sum(self.values[n] != s.default for n, s in names.items())
            if group in ("Server", "Advanced"):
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
            self.tell("#keys", "↑↓ choose   ⏎ open or close   q quit")
            return
        s = settings.SETTINGS[name]
        text = Text.assemble((s.label, "bold"), f"\n\n{s.about[0].upper()}{s.about[1:]}.\n")
        if name == "model" and self.values[name]:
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
            self.tell("#keys", f"↑↓ choose   {change}   d default   q quit")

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
        self.tell("#note", "Saved. It counts from the next start on.")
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
            self.exit()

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
