"""What can be set, and the file that remembers it. The screen that changes it is in screens.py."""

import json
import os
import re
import tempfile
from dataclasses import dataclass
from ipaddress import IPv4Address
from pathlib import Path
from typing import Any

THINK = ("off", "low", "high", "xhigh")


@dataclass(frozen=True)
class Setting:
    default: Any  # None: a number that depends on the others, shown as "auto"
    label: str
    about: str
    choices: tuple[str, ...] = ()
    low: float = 0
    high: float = 0
    unit: str = ""


GROUPS = {
    "Model and memory": {
        "model": Setting("", "Model folder", "folder of the model (else: download, 34 GB)"),
        "matrices": Setting(
            "",
            "Calibrated matrices",
            "better versions of the matrices that every word uses; they take the place of those of "
            "the model. They come with the download. With a model folder of your own, name the "
            "file (.safetensors) here. off: the matrices of the model",
        ),
        "pool_gb": Setting(
            4.5,
            "Memory for experts",
            "memory for the experts used last, in GB. More is faster; the whole program takes "
            "about 2.7 GB on top, and more for long conversations",
            low=2,
            high=18,
            unit="GB",
        ),
        "context": Setting(
            64000,
            "Longest conversation",
            "longest conversation in tokens, with the answer. 1,000 tokens more take about 12 MB "
            "of memory",
            low=256,
            high=10**6,
            unit="tokens",
        ),
        "draft": Setting(
            "on",
            "Guess words ahead",
            "guess up to three words ahead and check them at once: answers come about a third "
            "faster. Takes 0.5 GB of memory, and as much on the disk",
            ("on", "off"),
        ),
        "fast_gpu": Setting(
            "on",
            "GPU at full speed",
            "keep the GPU at full speed: answers come about a fifth faster and take about twice "
            "the energy. Rests on battery. Turbo mode does not need it for the words of an answer",
            ("on", "off"),
        ),
        "turbo": Setting(
            "off",
            "Turbo mode",
            "make the words of an answer come faster, in the ways that `Turbo mode in detail` "
            "lists. extreme: also only 5 of 8 experts work on a word (with the calibrated "
            "matrices). That is the fastest for short answers, but the model ends its thoughts "
            "later, so with thinking an answer may take longer in all",
            ("on", "extreme", "off"),
        ),
    },
    "Turbo mode in detail": {
        "turbo_nonstop": Setting(
            "on",
            "GPU never stops",
            "in turbo mode: give the GPU all 40 layers at once, so that it does not stop at each "
            "to say which experts it needs. The answers stay the same",
            ("on", "off"),
        ),
        "turbo_nearby": Setting(
            "on",
            "Prefer what is here",
            "in turbo mode: experts that are in memory count a little more when they are chosen, "
            "so that fewer come from the SSD. An answer then depends a little on what was said "
            "before it",
            ("on", "off"),
        ),
        "turbo_short": Setting(
            "on",
            "Short list of guesses",
            "in turbo mode: guess the next words only among the most common ones and all Korean "
            "ones. The answers stay the same",
            ("on", "off"),
        ),
        "turbo_trims": Setting(
            "on",
            "Small savings",
            "in turbo mode: start the GPU sooner, and guess the experts of the next layer with "
            "smaller numbers. The answers stay the same",
            ("on", "off"),
        ),
    },
    "Answers": {
        "think": Setting("high", "Thinking", "how long to think before an answer", THINK),
        "keep_thoughts": Setting(
            "on",
            "Remember thoughts",
            "in a conversation: the model sees what it thought before its earlier answers, as Qwen "
            "recommends. That fills the conversation sooner; the oldest are then left out first",
            ("on", "off"),
        ),
        "squirrel": Setting(
            "on",
            "Squirrel",
            "in a conversation: a squirrel beside it shows what the model is at, if the window has "
            "at least 110 columns and 30 lines. off: it is not there at all and takes no work",
            ("on", "off"),
        ),
    },
    "Server": {
        "host": Setting(
            "127.0.0.1",
            "Address",
            "address to listen on. 127.0.0.1 is this Mac only; any other needs an api_key, and "
            "the network can read along (no encryption)",
        ),
        "port": Setting(8435, "Port", "port to listen on", low=1, high=65535),
        "api_key": Setting(
            "", "API key", "clients must send this key; without one, every program here may"
        ),
        "web_pictures": Setting(
            "off",
            "Pictures from the web",
            "get the pictures whose web address a request names. Then whoever may use the server "
            "decides which public addresses this Mac visits",
            ("off", "on"),
        ),
    },
    "Advanced": {
        "max_tokens": Setting(
            32768,
            "Longest answer",
            "longest answer in tokens, with thoughts",
            low=1,
            high=10**6,
            unit="tokens",
        ),
        "temperature": Setting(
            None,
            "Temperature",
            "0 always takes the likeliest word, more is freer. auto: as Qwen recommends, 1.0, or "
            "0.7 without thinking",
            high=2,
        ),
        "top_p": Setting(
            None,
            "Top p",
            "choose only among the likeliest words that add up to this. auto: as Qwen recommends, "
            "0.95, or 0.8 without thinking",
            low=0.01,
            high=1,
        ),
        "top_k": Setting(20, "Top k", "choose only among this many words; 0: no limit", high=1000),
        "floor": Setting(
            None,
            "Least likely word",
            "never choose a word less likely than this, unless all are. auto: 10 when you write "
            "Korean, where English words slip in otherwise, or else 0",
            high=100,
            unit="%",
        ),
        "repeats": Setting(
            "on",
            "Endless repetition",
            "notice when an answer only repeats itself. A conversation then asks what to do; the "
            "server ends the answer",
            ("on", "off"),
        ),
        "kv_bits": Setting(
            "8",
            "Exactness of memory",
            "how exactly a conversation is remembered. 16 takes 0.6 GB more after 56,000 tokens "
            "and did not answer better in a test. 4 takes 0.3 GB less after 64,000 tokens, "
            "but is little tested",
            ("4", "8", "16"),
            unit="bits",
        ),
    },
}
FOLDED = "Turbo mode in detail", "Server", "Advanced"  # on the screen, until they are opened
SETTINGS = {name: s for group in GROUPS.values() for name, s in group.items()}
# of 0.2.0 and 0.5.1; who still has one is told so, and all goes on
OLD = {
    "max_prompt": "max_prompt is no longer a setting and is ignored; context is the longest "
    "conversation",
    "turbo_experts": "turbo_experts is no longer a setting and is ignored; turbo is on (8 experts) "
    "or extreme (5)",
}


def check(name: str, value: Any) -> Any:
    """The value as the setting `name` has it. A ValueError says what it must be."""
    s, text = SETTINGS[name], str(value).strip()
    if s.choices:
        if text not in s.choices:
            raise ValueError(f"must be one of: {', '.join(s.choices)}")
        return text
    if isinstance(s.default, str):
        if name in ("model", "matrices") and text not in ("", "off"):
            if not Path(text).expanduser().exists():  # as a terminal writes a folder dropped there
                text = re.sub(r"\\(.)", r"\1", text.strip("'\""))
            text = str(Path(text).expanduser().absolute())
            if name == "matrices" and not (text.endswith(".safetensors") and Path(text).is_file()):
                raise ValueError("must be off or a file with matrices (.safetensors)")
            if name == "model" and not Path(text, "experts.bin").is_file():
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


def floor(values: Any, korean: bool) -> float:
    """How likely a word must be to be chosen, from 0 to 1."""
    # Of 5 to 30%, 10 left the fewest foreign words: with more, there is often no word that likely.
    return (10 * korean if values.floor is None else values.floor) / 100


def memory(values: dict[str, Any]) -> tuple[float, float]:
    """About how many GB the whole program takes: for a short question, and at most, when a
    conversation is as long as `context`. From 16,000 to 128,000 tokens, with answers in between, it
    was at most 0.1 GB more and 0.2 less with 8 bits; the same with 4 up to 64,000. 16 bits are
    calculated."""
    pool, draft = values["pool_gb"], values["draft"] == "on"
    token = {"4": 7.2e-6, "8": 12.4e-6, "16": 22e-6}[values["kv_bits"]]
    return pool + 2 + 0.7 * draft, pool + 2.8 + 0.5 * draft + token * values["context"]


def ram_gb() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30


def tight(values: dict[str, Any]) -> bool:
    """Whether so little memory would be left for macOS and other programs that all gets slow."""
    return memory(values)[1] > ram_gb() * 10 / 16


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
            wrong.append(OLD.get(name, f"{name} is not a setting"))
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
        return {"model": "download", "matrices": "download", "api_key": "none"}[name]
    if name == "api_key":
        return "set (hidden)"
    if unit := SETTINGS[name].unit:
        return f"{value if isinstance(value, str) else f'{value:,}'} {unit}"
    return str(value)
