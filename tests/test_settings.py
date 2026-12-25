"""The settings: their file, the flags, and the screen without a terminal."""

import builtins
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from dotori import cli, settings
from dotori.cli import arguments, dropped, get_sight, model_folder


@pytest.fixture(autouse=True)
def file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    return settings.path()


def write(file: Path, text: str) -> None:
    file.parent.mkdir(exist_ok=True)
    file.write_text(text)


def press(screen: settings.Screen, *keys: str) -> None:
    for key in keys:
        assert screen.press(key)


def go_to(screen: settings.Screen, name: str) -> None:
    while screen.names[screen.at] != name:
        press(screen, "down")


def test_only_changes_are_saved_and_only_the_user_can_read_them(file: Path):
    values, wrong = settings.load()
    assert wrong == [] and values["port"] == 8435 and values["host"] == "127.0.0.1"
    write(file, "{}")
    file.chmod(0o644)
    settings.save(values | {"port": 9000, "api_key": "secret"})
    assert json.loads(file.read_text()) == {"port": 9000, "api_key": "secret"}
    assert file.stat().st_mode & 0o777 == 0o600
    assert [f.name for f in file.parent.iterdir()] == [file.name]
    assert settings.load() == (values | {"port": 9000, "api_key": "secret"}, [])


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("port", 0),
        ("port", "80a"),
        ("port", "80.5"),
        ("temperature", "nan"),
        ("temperature", 2.1),
        ("pool_gb", 1),
        ("think", "medium"),
        ("fast_gpu", "maybe"),
        ("host", "example.com"),
        ("host", ""),
        ("api_key", "two words"),
        ("model", "/nowhere"),
    ],
)
def test_wrong_values_are_refused(name: str, value: object):
    with pytest.raises(ValueError, match="must be"):
        settings.check(name, value)


def test_values_are_read_as_what_they_are(tmp_path: Path):
    assert settings.check("port", " 9000 ") == 9000
    assert settings.check("temperature", "0") == 0
    assert settings.check("temperature", "auto") is settings.check("temperature", "") is None
    assert settings.check("host", "localhost") == "127.0.0.1"
    assert settings.check("model", "") == ""
    (tmp_path / "experts.bin").touch()
    assert settings.check("model", str(tmp_path)) == str(tmp_path)


@pytest.mark.parametrize("text", ["{", "[]", '{"port": 0}', '{"prot": 1}', '{"api_key": null}'])
def test_nothing_starts_with_a_broken_file_but_the_screen_opens(
    file: Path, text: str, capsys: pytest.CaptureFixture[str]
):
    write(file, text)
    with pytest.raises(SystemExit):
        arguments(["serve"])
    assert str(file) in capsys.readouterr().err
    assert arguments(["settings"]).command == "settings"
    screen = settings.Screen()
    assert "The file" in screen.note and screen.values["port"] == 8435
    assert file.read_text() == text


def test_the_longest_prompt_that_0_2_0_had_is_ignored_with_a_word(
    file: Path, capsys: pytest.CaptureFixture[str]
):
    write(file, '{"max_prompt": 30000, "port": 9000}')
    args = arguments(["serve"])
    assert (args.command, args.port, args.context) == ("serve", 9000, 64000)
    assert capsys.readouterr().err == f"{settings.OLD}\n"
    screen = settings.Screen()
    assert settings.OLD in screen.note
    go_to(screen, "port")
    assert screen.change("9001") and json.loads(file.read_text()) == {"port": 9001}
    arguments(["serve"])
    assert capsys.readouterr().err == ""

    assert arguments(["serve", "--max-prompt", "30000"]).context == 64000
    assert capsys.readouterr().err == f"{settings.OLD}\n"
    write(file, '{"max_prompt": 30000, "port": 0}')  # what else is wrong still counts
    with pytest.raises(SystemExit):
        arguments(["serve"])


def test_flags_go_before_the_file_and_the_file_before_the_defaults(file: Path):
    write(file, '{"think": "high", "port": 9000}')
    args = arguments(["--port", "9001", "serve"])
    assert (args.command, args.port, args.think, args.top_k) == ("serve", 9001, "high", 20)


def test_only_a_single_word_is_a_command():
    assert arguments([]).command == "chat"
    assert arguments(["serve", "me", "tea"]).command == "chat"
    assert arguments(["settings?"]).command == "chat"
    assert arguments(["settings"]).command == "settings"
    with pytest.raises(SystemExit):  # it would not be saved
        arguments(["settings", "--think", "off"])


def test_the_screen_changes_checks_and_saves(file: Path):
    screen = settings.Screen()
    go_to(screen, "think")
    press(screen, "right")
    assert json.loads(file.read_text()) == {"think": "high"}
    press(screen, "left", "left")
    assert screen.values["think"] == "off"
    press(screen, "d")
    assert json.loads(file.read_text()) == {}

    go_to(screen, "port")
    press(screen, "enter", "\x15", *"99999", "enter")
    assert "from 1 to 65535" in screen.note and screen.typed == "99999"
    press(screen, "back", "enter")
    assert screen.values["port"] == 9999 and screen.typed is None
    press(screen, "enter", "1", "esc")
    assert screen.values["port"] == 9999

    go_to(screen, "temperature")
    press(screen, "enter", *"0.5", "enter")
    assert screen.values["temperature"] == 0.5
    press(screen, "enter", "\x15", "enter")
    assert screen.values["temperature"] is None and "auto" in str(screen.lines(80, 40))
    assert not screen.press("q")


def test_the_screen_shows_all_but_the_key():
    screen = settings.Screen()
    go_to(screen, "api_key")
    press(screen, "enter", *"sk-quiet")
    assert "sk-quiet" not in str(screen.lines(80, 40)) and "••••••••" in str(screen.lines(80, 40))
    press(screen, "enter")
    text = "\n".join(line for line, _ in screen.lines(80, 40))
    assert screen.values["api_key"] == "sk-quiet"
    assert "sk-quiet" not in text and "set (hidden)" in text
    assert all(name in text for name in settings.SETTINGS)
    for at in range(len(screen.names)):  # a low window still shows the line that is chosen
        screen.at = at
        lines = [line for line, _ in screen.lines(60, 14)]
        assert len(lines) <= 14 and any(line[4:].startswith(screen.names[at]) for line in lines)


def test_pictures_come_with_a_question(tmp_path: Path):
    args = arguments(["--picture", "a.jpg", "--picture", "b.jpg", "What", "is it?"])
    assert args.picture == ["a.jpg", "b.jpg"] and args.command == "chat"
    for wrong in (["--picture", "a.jpg"], ["--picture", "a.jpg", "serve"]):
        with pytest.raises(SystemExit):
            arguments(wrong)

    assert dropped("What's /picture for?") == ([], "What's /picture for?")
    assert dropped(r"/picture /tmp/my\ cat.jpg what's it?") == (["/tmp/my cat.jpg"], "what's it?")
    assert dropped("/picture '/tmp/my cat.jpg'  Who?") == (["/tmp/my cat.jpg"], "Who?")
    assert dropped("/picture cat.jpg") == (["cat.jpg"], "")
    with pytest.raises(ValueError, match="FILE"):
        dropped("/picture ")

    (tmp_path / "vision.safetensors").touch()
    get_sight(args, tmp_path)
    args.model = str(tmp_path / "other")
    with pytest.raises(ValueError, match="needed for pictures"):
        get_sight(args, tmp_path / "other")


def test_only_what_is_used_is_downloaded(monkeypatch: pytest.MonkeyPatch):
    left_out: list[list[str]] = []

    def download(repo: str, ignore_patterns: list[str]) -> str:
        left_out.append(ignore_patterns)
        return "/somewhere"

    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(hub, "snapshot_download", download)
    for args in ([], ["--draft", "off"]):
        assert model_folder(arguments(args)) == Path("/somewhere")
    assert left_out == [["vision.safetensors"], ["vision.safetensors", "mtp.safetensors"]]


def test_the_screen_tells_the_memory_already_while_typing(monkeypatch: pytest.MonkeyPatch):
    def sysconf(name: str) -> int:
        return {"SC_PAGE_SIZE": 1 << 14, "SC_PHYS_PAGES": 1 << 20}[name]  # 16 GB

    monkeypatch.setattr(settings.os, "sysconf", sysconf)
    screen = settings.Screen()

    def text() -> str:
        return " ".join(line.strip() for line, _ in screen.lines(80, 50))

    assert "about 7.2 GB for a short question, up to 9.0 GB" in text()
    assert "of 64,000 tokens. This Mac has 16 GB." in text() and "very slow" not in text()
    go_to(screen, "context")
    press(screen, "enter", "\x15", *"120000")
    assert "up to 10.2 GB" in text() and "very slow" in text()
    press(screen, "\x15", "9")  # not a value yet
    assert "up to 9.0 GB" in text()
    press(screen, "\x15", *"8000", "enter")
    assert screen.values["context"] == 8000 and "up to 7.8 GB" in text()
    for name, key, most in (("draft", "right", "7.3"), ("kv_bits", "right", "7.4")):
        go_to(screen, name)
        press(screen, key)
        assert f"up to {most} GB" in text()


def test_a_conversation_can_change_how_long_it_thinks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    sampler = pytest.importorskip("mlx_lm.sample_utils")
    monkeypatch.setattr(sampler, "make_sampler", lambda t, p, top_k: (t, p, top_k))
    asked: list[tuple[str, object, str]] = []

    class Chat(cli.Chat):
        def __init__(self, args: SimpleNamespace):
            self.args = args
            self.think(args.think)

        def ask(self, files: list[str], question: str) -> None:
            asked.append((self.effort, self.pick, question))

    lines: Iterator[str] = iter(
        ["Hi", "/think off", "Why?", "/think", "/think hard", "/think  xhigh ", "/thinking?"]
    )

    def read(prompt: str) -> str:
        for line in lines:
            return line
        raise EOFError

    monkeypatch.setattr(cli, "Chat", Chat)
    monkeypatch.setattr(builtins, "input", read)
    monkeypatch.setattr(sys, "argv", ["dotori"])
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(cli.platform, "machine", lambda: "arm64")
    cli.main()
    thinks, not_ = (1.0, 0.95, 20), (0.7, 0.8, 20)
    assert asked == [("low", thinks, "Hi"), ("off", not_, "Why?"), ("xhigh", thinks, "/thinking?")]
    out = capsys.readouterr().out
    assert out.count("Thinking: off") == 2 and out.count("Thinking: xhigh") == 1
    assert "must be one of: off, low, high, xhigh" in out
