"""The first settings, step by step, without a terminal; and when they are asked for."""

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from textual.widgets import Static

from dotori import cli, screens, settings
from dotori.screens import Setup


@pytest.fixture(autouse=True)
def file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(settings, "ram_gb", lambda: 16.0)
    monkeypatch.setattr(screens, "downloaded", lambda: False)
    monkeypatch.setattr(screens, "free_gb", lambda: 100.0)
    return settings.path()


def on_screen(
    use: Callable[[Setup, Any], Awaitable[None]], size: tuple[int, int] = (80, 24)
) -> Any:
    screen = Setup()

    async def run() -> None:
        async with screen.run_test(size=size) as pilot:
            await pilot.pause()

            async def press(*keys: str) -> None:
                await pilot.press(*keys)
                await pilot.pause()

            await use(screen, press)

    asyncio.run(run())
    return screen.return_value


def say(screen: Setup, part: str) -> str:
    return " ".join(str(screen.query_one(part, Static).render()).split())


def rows(screen: Setup) -> list[str]:
    return [str(option.prompt) for option in screen.list.options]


def test_enter_alone_takes_the_defaults(file: Path):
    async def use(screen: Setup, press: Any) -> None:
        assert "The model" in say(screen, "#title") and "100 GB are free" in rows(screen)[0]
        await press("enter")
        assert rows(screen) == [
            "Fast: 4.5 GB of experts (7.2 to 8.6 GB)",
            "Sparing: 3.0 GB, slower (5.7 to 7.1 GB)",
        ]
        assert "a square is 1 GB" in say(screen, "#store")
        await press("enter")
        assert screen.list.highlighted == 1 and "64,000 tokens" in rows(screen)[1]
        await press("enter")
        assert rows(screen)[1].startswith("low")
        await press("enter")
        assert "Turbo" in say(screen, "#title") and rows(screen)[0].startswith("On")
        await press("enter")
        about = say(screen, "#about")
        assert "Model folder download" in about and "Turbo mode on" in about
        assert not file.exists()
        await press("enter")

    assert on_screen(use) == "start"
    assert json.loads(file.read_text()) == {}


def test_what_was_chosen_is_saved_and_a_step_can_be_taken_back(file: Path):
    async def use(screen: Setup, press: Any) -> None:
        await press("enter", "down")
        assert "about 5.7 GB" in say(screen, "#store")  # already before it is chosen
        await press("enter", "up", "enter", "down", "enter", "down", "enter")
        about = say(screen, "#about")
        assert "3.0 GB" in about and "16,000 tokens" in about and "Thinking xhigh" in about
        assert "Turbo mode extreme" in about
        await press("escape", "escape")
        assert "Thinking" in say(screen, "#title") and screen.list.highlighted == 3
        await press("up", "up", "enter")
        assert screen.list.highlighted == 1  # as it was chosen
        await press("enter", "down", "enter")

    assert on_screen(use) == "saved"
    assert json.loads(file.read_text()) == {
        "pool_gb": 3.0,
        "context": 16000,
        "think": "low",
        "turbo": "extreme",
    }


def test_a_folder_can_be_dropped_and_must_hold_the_model(file: Path, tmp_path: Path):
    folder = tmp_path / "my model q"
    folder.mkdir()

    async def use(screen: Setup, press: Any) -> None:
        await press("down", "enter", "enter")
        assert "experts.bin" in say(screen, "#note")
        screen.edit.insert(str(folder).replace(" ", "\\ "), 0)
        await press("enter")
        assert "experts.bin" in say(screen, "#note") and "The model" in say(screen, "#title")
        (folder / "experts.bin").touch()
        await press("enter")
        assert screen.values["model"] == str(folder) and "Memory" in say(screen, "#title")
        await press("escape")
        assert rows(screen)[0] == f"Use {folder}" and screen.list.highlighted == 0
        await press("down", "down", "enter", "q")  # a letter here, not the key that ends
        assert screen.edit.value.endswith("q") and screen.is_running
        await press("escape", "q")

    assert on_screen(use) is None
    assert not file.exists()


def test_a_full_disk_is_told_before_the_download(file: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(screens, "free_gb", lambda: 20.0)

    async def use(screen: Setup, press: Any) -> None:
        assert "needs 35 GB, but only 20 GB" in rows(screen)[0]
        await press("enter")
        assert "Make room" in say(screen, "#note") and "The model" in say(screen, "#title")
        monkeypatch.setattr(screens, "downloaded", lambda: True)
        screen.ask()
        assert rows(screen)[0] == "Use the one that was downloaded before"
        await press("enter")
        assert "Memory" in say(screen, "#title")

    on_screen(use)


def test_a_small_mac_is_offered_less_and_own_values_stay(
    file: Path, monkeypatch: pytest.MonkeyPatch
):
    async def small(screen: Setup, press: Any) -> None:
        await press("enter")
        assert screen.list.highlighted == 1 and "Sparing" in rows(screen)[1]

    monkeypatch.setattr(settings, "ram_gb", lambda: 8.0)
    on_screen(small)

    settings.save(settings.load()[0] | {"pool_gb": 6.0, "top_k": 5})

    async def own(screen: Setup, press: Any) -> None:
        await press("enter")
        assert screen.list.highlighted == 0 and "As it is now: 6.0 GB" in rows(screen)[0]
        await press("enter", "enter", "enter", "enter", "enter")

    assert on_screen(own) == "start"
    assert json.loads(file.read_text()) == {"pool_gb": 6.0, "top_k": 5}


@pytest.mark.parametrize("size", [(80, 24), (60, 24), (140, 50)])
def test_every_step_fits(size: tuple[int, int]):
    async def use(screen: Setup, press: Any) -> None:
        for step in range(len(screens.STEPS)):
            assert screen.query_one("#store").size.height >= (5 if step else 1)
            for part in ("#title", "#about", "#list", "#store", "#keys"):
                region = screen.query_one(part).region
                assert region.bottom <= size[1] and region.height, part
            await press("enter")

    on_screen(use, size)


@pytest.mark.parametrize(
    ("given", "terminal", "known", "asked"),
    [
        ([], True, False, True),
        (["Hi", "there"], True, False, True),
        (["setup"], True, True, True),
        ([], True, True, False),  # there are settings
        ([], False, False, False),  # a script
        (["serve"], True, False, False),
        (["--model", "MODEL"], True, False, False),  # no download comes
    ],
)
def test_the_steps_come_before_the_first_download_only(
    given: list[str],
    terminal: bool,
    known: bool,
    asked: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    if known:
        settings.save(settings.load()[0])
    (tmp_path / "experts.bin").touch()
    did: list[Any] = []

    class Steps:
        def run(self) -> str:
            did.append("asked")
            settings.save(settings.load()[0] | {"think": "low"})
            return "start"

    def go_on(args: Any, *_: Any) -> None:
        did.append(args)
        raise KeyboardInterrupt

    monkeypatch.setattr(screens, "Setup", Steps)
    monkeypatch.setattr(cli, "model_folder", go_on)  # which would download
    monkeypatch.setitem(sys.modules, "dotori.server", SimpleNamespace(serve=go_on))
    monkeypatch.setattr(
        sys, "argv", ["dotori", *(g.replace("MODEL", str(tmp_path)) for g in given)]
    )
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(cli.platform, "machine", lambda: "arm64")
    for stream in (sys.stdin, sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: terminal)
    with pytest.raises(KeyboardInterrupt):
        cli.main()
    assert ("asked" in did) == asked and len(did) == 1 + asked
    assert did[-1].think == ("low" if asked else "high")  # what was just chosen counts
    assert did[-1].question == [g for g in given if g not in ("setup", "--model", "MODEL")]


def test_leaving_the_steps_downloads_nothing(
    file: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr(screens, "Setup", lambda: type("Left", (), {"run": lambda self: None})())
    monkeypatch.setattr(cli, "model_folder", lambda args: pytest.fail("it went on"))
    monkeypatch.setattr(sys, "argv", ["dotori"])
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(cli.platform, "machine", lambda: "arm64")
    for stream in (sys.stdin, sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: True)
    cli.main()
    assert "Nothing was saved or downloaded." in capsys.readouterr().out and not file.exists()
