"""The settings: their file, the flags, and the screen without a terminal."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from textual.widgets import Static

from dotori import settings
from dotori.cli import arguments, dropped, get_sight, model_folder
from dotori.screens import LIGHT, Settings, SettingsApp, store


@pytest.fixture(autouse=True)
def file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    return settings.path()


def write(file: Path, text: str) -> None:
    file.parent.mkdir(exist_ok=True)
    file.write_text(text)


def on_screen(use: Callable[[Settings, Any], Awaitable[None]], size: tuple[int, int] = (90, 40)):
    """Opens the settings, without a terminal, for `use(screen, press)`."""

    async def run() -> None:
        app = SettingsApp()
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            screen: Any = app.screen

            async def press(*keys: str) -> None:
                await pilot.press(*keys)
                await pilot.pause()

            await use(screen, press)

    asyncio.run(run())


async def go_to(screen: Settings, press: Any, name: str) -> None:
    for _ in range(40):
        if screen.here == name:
            return
        await press("enter" if screen.here in screen.folded else "down")
    raise AssertionError(f"{name} is not there")


def say(screen: Settings, *parts: str) -> str:
    """What these parts of the screen say, in one line."""
    return " ".join(" ".join(str(screen.query_one(p, Static).render()).split()) for p in parts)


def changed(screen: Settings) -> list[str]:
    """The settings that are marked as not having their default."""
    return [name for name in settings.SETTINGS if screen.row(name).spans[0].style == LIGHT]


def rows(screen: Settings) -> list[str]:
    return [str(option.prompt) for option in screen.list.options]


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
        ("matrices", "/nowhere.safetensors"),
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

    async def use(screen: Settings, press: Any) -> None:
        assert "The file" in say(screen, "#note") and screen.values["port"] == 8435

    on_screen(use)
    assert file.read_text() == text


def test_the_experts_of_turbo_mode_that_0_5_1_had_are_ignored_with_a_word(
    file: Path, capsys: pytest.CaptureFixture[str]
):
    write(file, '{"turbo": "on", "turbo_experts": "6"}')
    assert arguments([]).turbo == "on"
    assert capsys.readouterr().err == f"{settings.OLD['turbo_experts']}\n"
    write(file, "{}")
    assert arguments(["--turbo", "extreme", "--turbo-experts", "8"]).turbo == "extreme"
    assert capsys.readouterr().err == f"{settings.OLD['turbo_experts']}\n"


def test_the_longest_prompt_that_0_2_0_had_is_ignored_with_a_word(
    file: Path, capsys: pytest.CaptureFixture[str]
):
    write(file, '{"max_prompt": 30000, "port": 9000}')
    args = arguments(["serve"])
    assert (args.command, args.port, args.context) == ("serve", 9000, 64000)
    assert capsys.readouterr().err == f"{settings.OLD['max_prompt']}\n"

    async def use(screen: Settings, press: Any) -> None:
        assert settings.OLD["max_prompt"] in say(screen, "#note")
        await go_to(screen, press, "port")
        assert screen.change("9001") and json.loads(file.read_text()) == {"port": 9001}

    on_screen(use)
    arguments(["serve"])
    assert capsys.readouterr().err == ""

    assert arguments(["serve", "--max-prompt", "30000"]).context == 64000
    assert capsys.readouterr().err == f"{settings.OLD['max_prompt']}\n"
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
    assert arguments(["setup"]).command == "setup"
    assert arguments(["setup", "help"]).command == "chat"
    with pytest.raises(SystemExit):  # it would not be saved
        arguments(["settings", "--think", "off"])


def test_the_screen_changes_checks_and_saves(file: Path):
    async def use(screen: Settings, press: Any) -> None:
        def saved() -> object:
            return json.loads(file.read_text())

        await go_to(screen, press, "think")
        await press("left")
        assert saved() == {"think": "low"} and "Saved" in say(screen, "#note")
        assert "low" in str(rows(screen)) and changed(screen) == ["think"]
        await press("left")
        assert screen.values["think"] == "off"
        await press("d")
        assert saved() == {} and changed(screen) == []

        await go_to(screen, press, "port")
        await press("enter", "ctrl+u", *"99999", "enter")
        assert "from 1 to 65535" in say(screen, "#note") and screen.edit.value == "99999"
        await press("backspace", "enter")
        assert screen.values["port"] == 9999 and not screen.edit.has_class("open")
        await press("enter", "1", "escape")
        assert screen.values["port"] == 9999 and screen.app.is_running

        await go_to(screen, press, "temperature")
        await press("enter", *"0.5", "enter")
        assert saved() == {"port": 9999, "temperature": 0.5}
        await press("enter", "ctrl+u", "enter")
        assert screen.values["temperature"] is None and "auto" in str(rows(screen))
        await press("q")
        assert not screen.app.is_running

    on_screen(use)


def test_letters_that_are_keys_can_be_typed_too(tmp_path: Path):
    folder = tmp_path / "d q"
    folder.mkdir()
    (folder / "experts.bin").touch()

    async def use(screen: Settings, press: Any) -> None:
        assert screen.here == "model"
        await press("enter")
        screen.edit.insert(f"{tmp_path}/", 0)
        await press(*"d q", "enter")
        assert screen.values["model"] == str(folder)
        assert str(folder) in say(screen, "#about").replace("\n", "")
        assert any("d q" in row for row in rows(screen))

    on_screen(use, (200, 40))


def test_the_screen_shows_all_but_the_key(file: Path):
    async def use(screen: Settings, press: Any) -> None:
        await go_to(screen, press, "api_key")
        await press("enter", *"sk-quiet")
        assert screen.edit.password and "sk-quiet" not in screen.app.export_screenshot()
        await press("enter")
        assert json.loads(file.read_text()) == {"api_key": "sk-quiet"}
        assert "sk-quiet" not in screen.app.export_screenshot()
        assert any("set (hidden)" in row for row in rows(screen))
        await press("enter")
        assert screen.edit.value == ""
        await press("escape")

        await go_to(screen, press, "kv_bits")
        shown = {option.id for option in screen.list.options}
        assert set(settings.SETTINGS) <= shown
        for name in settings.FOLDED:
            assert any(name in row for row in rows(screen))

    on_screen(use)


@pytest.mark.parametrize("size", [(60, 20), (90, 24), (200, 60)])
def test_the_row_that_is_chosen_can_be_seen(size: tuple[int, int]):
    async def use(screen: Settings, press: Any) -> None:
        for name in settings.SETTINGS:
            await go_to(screen, press, name)
            label = settings.SETTINGS[name].label.replace(" ", "&#160;")
            assert label in screen.app.export_screenshot()

    on_screen(use, size)


@pytest.mark.parametrize("size", [(60, 20), (80, 24)])
def test_what_is_typed_can_be_seen_in_a_small_window(size: tuple[int, int]):
    async def use(screen: Settings, press: Any) -> None:
        def picture() -> str:
            return screen.app.export_screenshot().replace("&#160;", " ")

        assert "64,000 tokens" in picture()  # in one line
        await go_to(screen, press, "context")
        await press("enter", "ctrl+u", *"9999999")  # also with the warning about the memory
        assert "9999999" in picture()
        await press("enter")
        assert "9999999" in picture() and "must be a whole number" in picture()

    on_screen(use, size)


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


def test_only_what_is_used_is_downloaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    left_out: list[list[str]] = []
    better: list[str] = []

    def download(repo: str, ignore_patterns: list[str]) -> str:
        left_out.append(ignore_patterns)
        return "/somewhere"

    def download_file(repo: str, name: str, revision: str) -> str:
        if better:
            raise FileNotFoundError("no network")
        better.append(f"{name} of {revision}")
        return "/cache/matrices.safetensors"

    def matrices(*given: str) -> str:
        args = arguments(list(given))
        folder = model_folder(args)
        assert folder == (tmp_path if args.model else Path("/somewhere"))
        return args.matrices

    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(hub, "snapshot_download", download)
    monkeypatch.setattr(hub, "hf_hub_download", download_file)
    assert matrices() == "/cache/matrices.safetensors" and "without" not in capsys.readouterr().err
    assert better == ["matrices.safetensors of matrices"]
    assert matrices("--draft", "off") == "" and "no network" in capsys.readouterr().err
    assert left_out == [["vision.safetensors"], ["vision.safetensors", "mtp.safetensors"]]

    (tmp_path / "experts.bin").touch()
    (file := tmp_path / "own.safetensors").touch()
    assert matrices("--matrices", "off") == "" and matrices("--matrices", str(file)) == str(file)
    folder = "--model", str(tmp_path)  # never with one of these: it may be another model
    assert matrices(*folder) == "" and matrices(*folder, "--matrices", str(file)) == str(file)
    assert capsys.readouterr().err == ""


def test_the_screen_tells_the_memory_already_while_typing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "ram_gb", lambda: 16.0)

    async def use(screen: Settings, press: Any) -> None:
        def store() -> str:
            return say(screen, "#store")

        assert store().startswith("■ " * 16 + "a square is 1 GB")
        assert "about 7.2 GB for a short question" in store() and "of 16 GB" in store()
        assert "up to 8.6 GB for 64,000 tokens" in store() and "very slow" not in store()
        await go_to(screen, press, "context")
        await press("enter", "ctrl+u", *"200000")
        assert "up to 10.3 GB" in store() and "very slow" in store()
        await press("ctrl+u", "9")  # not a value yet
        assert "up to 8.6 GB" in store()
        await press("ctrl+u", *"8000", "enter")
        assert screen.values["context"] == 8000 and "up to 7.9 GB" in store()
        for name, most in (("draft", "7.4"), ("kv_bits", "7.5")):
            await go_to(screen, press, name)
            await press("right")
            assert f"up to {most} GB" in store()

    on_screen(use)


@pytest.mark.parametrize(
    ("ram", "squares", "each"), [(8, 8, 1), (24, 24, 1), (64, 32, 2), (512, 32, 16)]
)
def test_the_memory_of_any_mac_fits(
    monkeypatch: pytest.MonkeyPatch, ram: int, squares: int, each: int
):
    monkeypatch.setattr(settings, "ram_gb", lambda: float(ram))
    bar = store(settings.load()[0]).plain.splitlines()[0]
    assert bar == "■ " * squares + f"  a square is {each} GB"
