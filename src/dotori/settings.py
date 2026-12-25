"""What can be set, the file that remembers it, and the screen that changes it."""

import curses
import json
import os
import tempfile
import textwrap
from contextlib import suppress
from dataclasses import dataclass
from ipaddress import IPv4Address
from pathlib import Path
from typing import Any

THINK = ("off", "low", "high", "xhigh")


@dataclass(frozen=True)
class Setting:
    default: Any  # None: a number that depends on the others, shown as "auto"
    about: str
    choices: tuple[str, ...] = ()
    low: float = 0
    high: float = 0


GROUPS = {
    "Model": {
        "model": Setting("", "folder of the model (else: download, 32 GB)"),
        "pool_gb": Setting(
            4.5,
            "memory for the experts used last, in GB. More is faster; the whole program takes "
            "about 2.7 GB on top, and more for long conversations",
            low=2,
            high=18,
        ),
        "context": Setting(
            64000,
            "longest conversation in tokens, with the answer. 1,000 tokens more take about 20 MB "
            "of memory",
            low=256,
            high=10**6,
        ),
        "kv_bits": Setting(
            "8",
            "how exactly a conversation is remembered. 16 takes 0.6 GB more after 56,000 tokens; "
            "in a test it did not answer better",
            ("8", "16"),
        ),
        "draft": Setting(
            "on",
            "guess up to three words ahead and check them at once: answers come about a third "
            "faster. Takes 0.5 GB of memory, and as much on the disk",
            ("on", "off"),
        ),
        "fast_gpu": Setting(
            "on",
            "keep the GPU at full speed: answers come about a fifth faster and take about twice "
            "the energy. Rests on battery",
            ("on", "off"),
        ),
    },
    "Answers": {
        "think": Setting("low", "how long to think before an answer", THINK),
        "max_tokens": Setting(8192, "longest answer in tokens, with thoughts", low=1, high=10**6),
        "temperature": Setting(
            None,
            "0 always takes the likeliest word, more is freer. auto: as Qwen recommends, 1.0, or "
            "0.7 without thinking",
            high=2,
        ),
        "top_p": Setting(
            None,
            "choose only among the likeliest words that add up to this. auto: as Qwen recommends, "
            "0.95, or 0.8 without thinking",
            low=0.01,
            high=1,
        ),
        "top_k": Setting(20, "choose only among this many words; 0: no limit", high=1000),
    },
    "Server": {
        "host": Setting(
            "127.0.0.1",
            "address to listen on. 127.0.0.1 is this Mac only; any other needs an api_key, and "
            "the network can read along (no encryption)",
        ),
        "port": Setting(8435, "port to listen on", low=1, high=65535),
        "api_key": Setting("", "clients must send this key; without one, every program here may"),
        "web_pictures": Setting(
            "off",
            "get the pictures whose web address a request names. Then whoever may use the server "
            "decides which public addresses this Mac visits",
            ("off", "on"),
        ),
    },
}
SETTINGS = {name: s for group in GROUPS.values() for name, s in group.items()}
# of 0.2.0; who still has it is told so, and all goes on
OLD = "max_prompt is no longer a setting and is ignored; context is the longest conversation"


def check(name: str, value: Any) -> Any:
    """The value as the setting `name` has it. A ValueError says what it must be."""
    s, text = SETTINGS[name], str(value).strip()
    if s.choices:
        if text not in s.choices:
            raise ValueError(f"must be one of: {', '.join(s.choices)}")
        return text
    if isinstance(s.default, str):
        if name == "model" and text:
            text = str(Path(text).expanduser().absolute())
            if not Path(text, "experts.bin").is_file():
                raise ValueError("must be a folder with the model (experts.bin)")
        if name == "host":
            try:
                text = str(IPv4Address("127.0.0.1" if text == "localhost" else text))
            except ValueError:
                raise ValueError("must be an address such as 127.0.0.1") from None
        if name == "api_key" and not all("!" <= c <= "~" for c in text):
            raise ValueError("must be letters, digits and signs without spaces")
        return text
    if s.default is None and text in ("", "None", "auto"):
        return None
    try:
        number = float(text) if s.default is None else type(s.default)(text)
    except ValueError:
        number = float("nan")
    if not s.low <= number <= s.high:
        kind = "whole number" if isinstance(s.default, int) else "number"
        raise ValueError(f"must be a {kind} from {s.low} to {s.high}")
    return number


def sampling(values: Any, thinking: bool) -> tuple[float, float]:
    """The temperature and top_p to use."""
    advice = (1.0, 0.95) if thinking else (0.7, 0.8)  # of Qwen's model card
    given = (values.temperature, values.top_p)
    return tuple(a if g is None else g for g, a in zip(given, advice, strict=True))


def memory(values: dict[str, Any]) -> tuple[float, float]:
    """About how many GB the whole program takes: for a short question, and at most, when a
    conversation is as long as `context`. Fits what was measured from 4,000 to 128,000 tokens,
    with answers in between, to about 0.1 GB; read in one go they took up to 0.4 GB less."""
    pool, draft = values["pool_gb"], values["draft"] == "on"
    token = 22e-6 if values["kv_bits"] == "8" else 33e-6
    return pool + 2 + 0.7 * draft, pool + 2.6 + 0.5 * draft + token * values["context"]


def path() -> Path:
    home = os.environ.get("XDG_CONFIG_HOME") or "~/.config"
    return Path(home).expanduser() / "dotori" / "settings.json"


def load() -> tuple[dict[str, Any], list[str]]:
    """All settings, and what is wrong in the file (those settings have their default)."""
    values, wrong = {name: s.default for name, s in SETTINGS.items()}, []
    try:
        saved = json.loads(path().read_text())
    except FileNotFoundError:
        return values, []
    except (OSError, ValueError) as error:
        return values, [f"cannot be read ({error})"]
    if not isinstance(saved, dict):
        return values, ["is not a JSON object"]
    for name, value in saved.items():
        try:
            if isinstance(value, dict | list | None):
                raise ValueError("must be a number or a text")
            values[name] = check(name, value)
        except KeyError:
            wrong.append(OLD if name == "max_prompt" else f"{name} is not a setting")
        except ValueError as error:
            wrong.append(f"{name} {error}")
    return values, wrong


def save(values: dict[str, Any]) -> None:
    """Only what differs from the default, in a file that only this user can read."""
    changed = {name: v for name, v in values.items() if v != SETTINGS[name].default}
    path().parent.mkdir(parents=True, exist_ok=True)
    fd, new = tempfile.mkstemp(dir=path().parent)  # with the rights 0600
    try:
        with open(fd, "w") as f:
            json.dump(changed, f, indent=2)
        os.replace(new, path())
    except BaseException:
        os.unlink(new)
        raise


def shown(name: str, value: Any) -> str:
    if value is None:
        return "auto"
    if value == "":
        return {"model": "download", "api_key": "none"}[name]
    return "set (hidden)" if name == "api_key" else str(value)


class Screen:
    """The settings screen without the terminal: keys go in, lines come out."""

    def __init__(self) -> None:
        self.values, wrong = load()
        self.names, self.at = list(SETTINGS), 0
        self.typed: str | None = None  # what is being typed as the new value
        self.note = f"The file {'; '.join(wrong)}. The next change replaces it." if wrong else ""

    def change(self, value: Any) -> bool:
        name = self.names[self.at]
        try:
            new = self.values | {name: check(name, value)}
            save(new)
        except ValueError as error:
            self.note = f"{name} {error}"
            return False
        except OSError as error:
            self.note = f"Not saved: {error}"
            return False
        self.values, self.note = new, "Saved. It counts from the next start on."
        return True

    def press(self, key: str) -> bool:
        """Takes one key: a character, or up, down, left, right, enter, back, esc.
        False: the user is done."""
        name = self.names[self.at]
        s, value = SETTINGS[name], self.values[name]
        if self.typed is not None:
            if key == "esc":
                self.typed, self.note = None, ""
            elif key == "enter":
                if self.change(self.typed):
                    self.typed = None
            elif key == "back":
                self.typed = self.typed[:-1]
            elif key == "\x15":  # Ctrl-U
                self.typed = ""
            elif len(key) == 1 and key.isprintable():
                self.typed += key
            return True
        self.note = ""
        if key in ("q", "esc"):
            return False
        if key in ("up", "down"):
            self.at = (self.at + (1 if key == "down" else -1)) % len(self.names)
        elif key == "d":
            self.change(s.default)
        elif s.choices and key in ("enter", " ", "left", "right"):
            step = -1 if key == "left" else 1
            self.change(s.choices[(s.choices.index(value) + step) % len(s.choices)])
        elif key == "enter":
            self.typed = "" if name == "api_key" or value is None else str(value)
        return True

    def lines(self, width: int, height: int) -> list[tuple[str, int]]:
        """The text of each line and how it looks."""
        rows: list[tuple[str, int]] = []
        for group, settings in GROUPS.items():
            rows += [("", 0), (f"  {group}", curses.A_BOLD)]
            for name, s in settings.items():
                here, value = name == self.names[self.at], self.values[name]
                if here:
                    row = len(rows)
                text = f"{shown(name, value):24} default: {shown(name, s.default)}"
                if here and self.typed is not None:
                    text = ("•" * len(self.typed) if name == "api_key" else self.typed) + "▏"
                    text = text[-max(1, width - 20) :]
                mark = "*" if value != s.default else " "
                rows.append((f"  {mark} {name:13} {text}", curses.A_REVERSE if here else 0))

        s = SETTINGS[self.names[self.at]]
        about = f"{self.names[self.at]}: {s.about}."
        if s.choices:
            keys = "↑↓ choose   ←→ change   d default   q quit"
            about += f" One of: {', '.join(s.choices)}."
        elif self.typed is None:
            keys = "↑↓ choose   ⏎ change   d default   q quit"
        else:
            keys = "⏎ save   esc leave as it was   ctrl-u clear"
        if s.high:
            about += f" From {s.low} to {s.high}."
        home = str(path()).replace(str(Path.home()), "~")
        values = self.values
        with suppress(ValueError):  # already while a number is typed
            if self.typed is not None:
                name = self.names[self.at]
                values = values | {name: check(name, self.typed)}
        short, most = memory(values)
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        need = f"Memory: about {short:.1f} GB for a short question, up to {most:.1f} GB for a "
        need += f"conversation of {values['context']:,} tokens. This Mac has {ram:.0f} GB."
        if tight := most > ram * 10 / 16:
            need += " That is too much beside macOS and other programs: it can get very slow."
        end = [("", 0)]
        end += [(t, curses.A_BOLD * tight) for t in textwrap.wrap(need, max(20, width - 3))]
        end += [("", 0), *((t, 0) for t in textwrap.wrap(about, max(20, width - 3)))]
        end += [(t, curses.A_BOLD) for t in textwrap.wrap(self.note, max(20, width - 3))]
        end += [("", 0), (keys, curses.A_DIM)]
        room = max(1, height - 1 - len(end))  # a low window shows the part around the cursor
        first = max(0, min(row - room // 2, len(rows) - room))
        end = [(f"  {text}", look) for text, look in end]
        return [(f"  dotori settings   {home}", 0), *rows[first : first + room], *end]


KEYS: dict[int | str, str] = {
    curses.KEY_UP: "up",
    curses.KEY_DOWN: "down",
    curses.KEY_LEFT: "left",
    curses.KEY_RIGHT: "right",
    curses.KEY_ENTER: "enter",
    "\n": "enter",
    "\r": "enter",
    curses.KEY_BACKSPACE: "back",
    "\x7f": "back",
    "\b": "back",
    "\x1b": "esc",
}


def show() -> None:
    """Opens the screen in this terminal until the user leaves it."""

    def run(window: Any) -> None:
        curses.curs_set(0)
        screen, going = Screen(), True
        while going:
            window.erase()
            height, width = window.getmaxyx()
            for y, (text, look) in enumerate(screen.lines(width, height)[:height]):
                with suppress(curses.error):  # wide letters may not fit in the last line
                    window.addnstr(y, 0, text, width - 1, look)
            key = window.get_wch()
            going = screen.press(KEYS.get(key, key if isinstance(key, str) else ""))

    curses.set_escdelay(25)  # else Esc takes a second
    try:
        curses.wrapper(run)
    except KeyboardInterrupt:
        pass
