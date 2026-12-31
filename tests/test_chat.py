"""A conversation: what is asked and answered, how it is printed, and its screen. The model is a
made-up one that says given words."""

import asyncio
import builtins
import signal
import sys
import threading
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from textual.widgets import Collapsible, Markdown, Static

from dotori import cli, history, screens, settings
from dotori.acorn import ACORN, NOW
from dotori.lm import Repeats
from dotori.pictures import Picture
from dotori.screens import Canvas, Settings, Sketch, Squirrel, Talk, ground
from dotori.squirrel import HIGH, WIDE, paint, pose


class State:
    def __init__(self) -> None:
        self.n = 0

    @contextmanager
    def lend(self) -> Iterator["State"]:
        yield self


class Engine:
    """Reads ten letters at a time and then says the next of `answers`, a word at a time."""

    step = 10

    def __init__(self, answers: Sequence[str]):
        self.answers, self.spent = iter(answers), Counter[str]()
        self.turbo: Any = None
        self.trouble, self.matrices = "", None
        self.read: list[int] = []  # how many letters each time
        self.closed = threading.Event()

    def state(self) -> State:
        return State()

    def read_all(self, ids: str, state: State, stop: Callable[[], bool]) -> None:
        self.read.append(len(ids))
        for i in range(0, len(ids), self.step):
            if stop():
                return
            state.n += len(ids[i : i + self.step])

    def stream(self, ids: str, state: State, most: int, *_: Any) -> Iterator[str]:
        for word in next(self.answers).split("_")[:most]:
            self.spent["missing"] += 5
            yield word

    def held(self) -> list[tuple[int, int]]:
        return [(0, 1), (0, 2), (3, 9)]

    def close(self) -> None:
        self.closed.set()


class Words:
    """A detokenizer: its tokens are words."""

    last_segment = ""

    def reset(self) -> None:
        self.last_segment = ""

    def add_token(self, word: str) -> None:
        self.last_segment = word

    def finalize(self) -> None:
        self.last_segment = ""


class Chat(cli.Chat):
    def __init__(self, *answers: str, think: str = "low", context: int = 1000, most: int = 100):
        self.args = SimpleNamespace(
            think=think,
            context=context,
            max_tokens=most,
            temperature=None,
            top_p=None,
            top_k=20,
            floor=None,
            repeats="on",
            keep_thoughts="off",
        )
        self.engine, self.tokenizer = Engine(answers), SimpleNamespace(detokenizer=Words())
        self.repeats: Any = Repeats({"</think>": "</think>"})  # type: ignore[dict-item]
        self.rule, self.messages, self.read, self.stop = None, [], [], False
        self.state, self.file = self.engine.state(), history.new()
        self.size = self.unread = self.count = self.thoughts = 0
        self.speed = self.dug = 0.0
        self.think(think)

    def tokens(self, ask: bool) -> Any:
        """A letter is a token."""
        text = self.effort
        for m in self.messages:
            thought = m.get("reasoning_content", "") if self.args.keep_thoughts == "on" else ""
            text += f"<{m['role'][0]}>" + (f"{thought}|" if thought else "") + m["content"]
        return text + "<a>" * ask


def test_korean_gets_a_floor(monkeypatch: pytest.MonkeyPatch):
    floors: list[float] = []
    monkeypatch.setattr("dotori.lm.chooser", lambda *how: floors.append(how[3]))
    chat = Chat("Yes", "네", "Yes", think="off")
    for question in ("Is it?", "그래?", "Sure?"):  # it goes on in the same conversation
        list(chat.ask([], question))
    chat.args.floor = 3.0
    chat.engine.answers = iter(["Yes"])
    list(chat.ask([], "Really?"))
    assert floors == [0, 0.1, 0.1, 0.03]


class Slow(Chat):
    def ask(self, files: list[str], question: str) -> Iterator[tuple[str, str]]:
        for piece in super().ask(files, question):
            time.sleep(0.01)
            yield piece


def test_the_thoughts_are_kept_apart_and_not_in_the_next_question():
    chat = Chat("Hm,_ easy._</think>\n\n_Yes_ it is.", "No.")
    pieces = [(kind, new) for kind, new in chat.ask([], "Is it?") if new]
    assert pieces == [
        ("thought", "Hm,"),
        ("thought", " easy."),
        ("said", "Yes"),
        ("said", " it is."),
    ]
    assert chat.messages[-1]["content"] == "Yes it is."
    assert (chat.count, chat.thoughts, chat.dug) == (
        5,
        3,
        5,
    )  # with the mark that ends the thoughts
    assert chat.size == len("low<u>Is it?<a>") + 2 and chat.unread == 0

    list(chat.ask([], "Sure?"))
    assert chat.engine.read == [len("low<u>Is it?"), len("<a>Yes it is.<u>Sure?")]  # only the new
    chat.think("off")
    chat.engine.answers = iter(["Fine."])
    assert list(chat.ask([], "Well?"))[0] == ("said", "Fine.")
    assert chat.engine.read[-1] == len("off<u>Is it?<a>Yes it is.<u>Sure?<a><u>Well?")  # all


def test_the_model_sees_its_earlier_thoughts_until_there_is_no_room():
    chat = Chat("Hm,_ easy._</think>_Yes.", "So_</think>_No.", "Ah_</think>_Maybe.", context=200)
    chat.args.keep_thoughts = "on"
    list(chat.ask([], "Is it?"))
    assert chat.messages[-1] == {
        "role": "assistant",
        "content": "Yes.",
        "reasoning_content": "Hm, easy.",
    }
    assert chat.size == len("low<u>Is it?<a>") + chat.count
    list(chat.ask([], "Sure?"))
    assert chat.engine.read[-1] == len("<a>Hm, easy.|Yes.<u>Sure?")
    list(chat.ask([], "x" * 100))  # less than the 50 of an answer would be left
    assert [m.get("reasoning_content") for m in chat.messages[1::2]] == [None, None, "Ah"]
    assert chat.engine.read[-1] == len("low<u>Is it?<a>Yes.<u>Sure?<a>No.<u>") + 100  # all anew


def test_what_repeated_is_not_among_the_thoughts_either():
    chat = Chat(f"Well{LOOP}", think="low", most=1000, context=9000)
    decided(chat, "end")
    assert chat.messages[-1] == {"role": "assistant", "content": "", "reasoning_content": "Well"}


def test_a_new_conversation_and_back_to_the_one_before(conversations: Path):
    svg = "Here:\n\n```svg\n<svg viewBox='0 0 9 9'></svg>\n```\n"
    chat = Chat("Hm_</think>_Yes", f"So_</think>_{svg}", "Red", "Blue", think="low")

    async def use(screen: Talk, pilot: Any) -> None:
        async def command(text: str) -> None:
            screen.question.insert(text)
            await pilot.press("enter")
            await pilot.pause()

        await command("/continue")
        assert "no earlier" in say(screen, ".note")
        await ask(screen, pilot, "Is it [so]?")
        await ask(screen, pilot, "Draw")
        first = chat.file
        await command("/clear")
        await until(lambda: chat.file != first)
        assert not chat.messages and not screen.query(".you") and not screen.query(Markdown)
        assert screen.query("#hello")
        await ask(screen, pilot, "A colour?")
        assert chat.engine.read[-1] == len("low<u>A colour?")

        await command("/continue")
        (choice,) = screen.query(screens.Choice)
        assert choice.option_count == 1 and "Is it [so]?" in str(
            choice.get_option_at_index(0).prompt
        )
        await pilot.press("escape")
        await pilot.pause()
        assert not screen.query(screens.Choice) and len(screen.query(".you")) == 1
        await command("/continue")
        await pilot.press("enter")
        await until(lambda: chat.file == first and not screen.busy)
        assert [str(w.render()) for w in screen.query(".you").results(Static)] == [
            "Is it [so]?",
            "Draw",
        ]
        assert screen.query_one(Markdown).source == "Yes" or len(screen.query(Markdown)) > 1
        assert len(screen.query(Sketch)) == 1 and screen.focused is screen.question
        assert chat.messages[1]["reasoning_content"] == "Hm"
        await ask(screen, pilot, "And now?")
        assert len(history.load(first)) == 6

    on_screen(lambda: chat, use)
    files = list(conversations.iterdir())
    assert len(files) == 2 and {f.stat().st_mode & 0o777 for f in files} == {0o600}


def test_a_drawing_opens_in_the_browser(monkeypatch: pytest.MonkeyPatch):
    opened: list[Path] = []
    real = screens.subprocess.run

    def run(command: list[Any], **more: Any) -> Any:
        if command[0] != "/usr/bin/open":  # what paints
            return real(command, **more)
        opened.append(command[1])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(screens.subprocess, "run", run)
    one, two = (f'<svg viewBox="0 0 {n} 9"><path d="M0 0"/></svg>' for n in (1, 2))
    chat = Chat(f"{one}\n\nand\n\n{two}\n", think="off")

    async def use(screen: Talk, pilot: Any) -> None:
        for question in ("/open", "Draw", "/open"):
            screen.question.insert(question)
            await pilot.press("enter")
            await until(lambda: not screen.busy and not screen.question.text)
            await pilot.pause(0.1)
        assert "no drawing yet" in say(screen, ".note") and len(chat.messages) == 2

    on_screen(lambda: chat, use)
    (page,) = opened
    assert '<img src="drawing.svg"' in page.read_text()
    svg = page.with_name("drawing.svg").read_text()
    assert 'viewBox="0 0 2 9"' in svg and 'xmlns="http://www.w3.org/2000/svg"' in svg


def test_the_code_of_the_last_answer_goes_into_a_new_file(tmp_path: Path):
    page = "<!DOCTYPE html>\n<p>\n  도토리\n</p>"
    chat = Chat(
        f"Here:\n\n```html\n{page}\n```\n\nOpen it:\n\n```bash\nopen a.html\n```",
        "1. So:\n   ````md\n   ```\n   a\n     b\n   ```\n   ````",
        "```js\nlet a =",
        "Only words.",
        think="off",
    )
    with pytest.raises(ValueError, match="no answer yet"):
        cli.store(chat, "a.html")
    for name, code, told in (
        ("a.html", page, "longest of 2"),
        ("'b c.md'", "```\na\n  b\n```", "the code: "),
        ("d.js", "let a =", "not complete"),
        ("e.txt", "Only words.", "whole answer"),
    ):
        list(chat.ask([], "Write"))
        quote = "'" * name.startswith("'")
        file = tmp_path / name.strip("'")
        said = cli.store(chat, f"{quote}{file}{quote}")
        assert told in said and said.endswith(str(file))
        assert file.read_text() == code + "\n"
    with pytest.raises(ValueError, match="there already"):
        cli.store(chat, str(tmp_path / "a.html"))
    assert (tmp_path / "a.html").read_text() == page + "\n"
    with pytest.raises(ValueError, match="/save FILE"):
        cli.store(chat, "")


def test_save_on_the_screen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    chat = Chat("```\nx\n```", think="off")

    async def use(screen: Talk, pilot: Any) -> None:
        for question in ("Write", "/save x.py", "/save no/x.py"):
            screen.question.insert(question)
            await pilot.press("enter")
            await until(lambda: not screen.busy and not screen.question.text)
            await pilot.pause(0.1)
        assert f"Saved the code: {tmp_path / 'x.py'}" in say(screen, ".note").replace("\n", "")
        assert "No such file" in say(screen, ".note") and len(chat.messages) == 2

    on_screen(lambda: chat, use)
    assert (tmp_path / "x.py").read_text() == "x\n"


def test_a_broken_file_does_not_hide_the_other_conversations(conversations: Path):
    pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    parts = [
        {"type": "image", "picture": Picture("k", pixels)},
        {"type": "text", "text": "What? " * 20},
    ]
    history.save(history.new(), [{"role": "user", "content": parts}])
    (conversations / "a.json").write_text("{")
    (conversations / "b.json").write_text('[{"role": "user"}]')
    ((file, text),) = history.latest()
    assert "  [picture] What? What?" in text and len(text) < 80 and text.endswith("…")
    assert history.latest(but=file) == []
    picture = history.load(file)[0]["content"][0]["picture"]
    assert picture.key == "k" and (picture.pixels == pixels).all()


LOOP = "_and_ so_ on" * 200


def decided(chat: Chat, *choices: str) -> list[tuple[str, str]]:
    """The answer, when the user chooses these."""
    left = iter(choices)
    chat.decide = lambda: next(left)
    return [(kind, new) for kind, new in chat.ask([], "Tell me") if new or kind == "back"]


def test_an_answer_that_repeats_itself_is_written_anew_from_before_that():
    chat = Chat(f"Hm_</think>_Once_ upon{LOOP}", " a_ time", think="low", most=1000, context=9000)
    pieces = decided(chat, "back")
    at = pieces.index(("back", ""))
    assert at < 400  # not all 600
    assert pieces[at + 1 :] == [
        ("thought", "Hm"),
        ("said", "Once"),
        ("said", " upon"),
        ("said", " a"),
        ("said", " time"),
    ]
    assert chat.messages[-1]["content"] == "Once upon a time"
    assert (chat.count, chat.thoughts) == (6, 2)
    assert chat.size == len("low<u>Tell me<a>") + 4
    assert chat.engine.read[-1] == len("<a>") + 3  # but for the last of the four tokens it keeps


def test_the_word_that_led_to_a_circle_is_not_chosen_there_again(monkeypatch: pytest.MonkeyPatch):
    refused: list[tuple[list[str], int]] = []
    monkeypatch.setattr(
        "dotori.lm.other_than", lambda words, said: refused.append(([*words], said))
    )
    again = LOOP.replace("_and", "_or").removeprefix("_")
    chat = Chat(f"One{LOOP}", again, " then", think="off", most=1000, context=9000)
    decided(chat, "back", "back")
    # the second time it goes back further, here to the beginning
    assert refused == [([], len("<a>")), (["and"], 1), (["One"], len("<a>"))]
    assert chat.messages[-1]["content"] == "then"


def test_an_answer_may_go_on_repeating_itself_or_end_without_that_in_the_conversation():
    chat = Chat(f"One{LOOP}", f"Two{LOOP}", f"Three{LOOP}", think="off", most=1000, context=9000)
    assert len(decided(chat, "on")) == chat.count == 601  # and it asks only once
    *_, note = decided(chat, "end")
    assert note[0] == "note" and "repeated itself" in note[1]
    assert chat.messages[-1]["content"] == "Two" and chat.count < 400
    chat.args.repeats = "off"
    assert len(decided(chat)) == 601


def test_the_screen_asks_what_to_do_with_an_answer_that_repeats_itself():
    chat = Chat(*[f"Once{LOOP}", " more"] * 2, f"Once{LOOP}", think="off", most=1000, context=9000)

    async def use(screen: Talk, pilot: Any) -> None:
        async def go() -> None:
            screen.question.insert("Go")
            await pilot.press("enter")
            await until(lambda: isinstance(screen.focused, screens.Choice))

        await go()
        await pilot.press("enter")
        await until(lambda: not screen.busy)
        assert [m.source for m in screen.query(Markdown)] == ["Once more"]
        assert screen.record == ["> Go\n\nOnce more\n\n"]
        assert not screen.query(screens.Choice) and screen.focused is screen.question

        chat.engine.answers = iter([f"Once{LOOP}"] * 2)
        await go()
        await pilot.press("down", "enter")
        await until(lambda: not screen.busy)
        assert chat.count == 601
        await go()
        await pilot.press("escape")  # as if it was to end
        await until(lambda: not screen.busy)
        assert chat.messages[-1]["content"] == "Once" and not screen.query(screens.Choice)

    on_screen(lambda: chat, use)


def test_the_program_can_be_left_while_the_screen_asks(monkeypatch: pytest.MonkeyPatch):
    screen = Talk(
        SimpleNamespace(think="off", context=1000, squirrel="off"),
        lambda: Chat(f"Once{LOOP}", think="off", most=1000, context=9000),
    )

    def run() -> None:
        async def use() -> None:
            async with screen.run_test() as pilot:
                screen.question.insert("Go")
                await pilot.press("enter")
                await until(lambda: screen.query(screens.Choice))

        asyncio.run(use())

    monkeypatch.setattr(screen, "run", run)
    screen.talk()
    assert screen.chat.engine.closed.is_set()


def test_the_terminal_asks_too(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr(builtins, "input", lambda _: "b")
    for tty in (True, False):
        monkeypatch.setattr(sys.stdin, "isatty", lambda tty=tty: tty)
        monkeypatch.setattr(sys.stdout, "isatty", lambda tty=tty: tty)
        chat = Chat(f"Once{LOOP}", " more", think="off", most=1000, context=9000)
        cli.say(chat, [], "Go")
        assert chat.messages[-1]["content"] == ("Once more" if tty else "Once")
        assert ("Once more" in capsys.readouterr().out) == tty


def test_an_answer_that_is_stopped_is_kept_as_far_as_it_came():
    chat = Chat("One_ two_ three", "Four", think="off")
    for _, new in chat.ask([], "Count"):
        chat.stop = new == " two"
    assert chat.messages[-1]["content"] == "One two"
    answer = chat.ask([], "On")
    next(answer)
    answer.close()  # as when the program is ended
    assert [m["content"] for m in chat.messages] == ["Count", "One two", "On", "Four"]


def test_a_question_that_is_stopped_while_it_is_read_is_left_out():
    chat = Chat("Yes", "No", think="off")
    question = "a long text " * 10
    heard: list[int] = []

    class Stop:  # another thread, after two pieces
        def __get__(self, chat: Any, _: Any) -> bool:
            heard.append(chat.unread)
            return len(heard) > 2

        def __set__(self, *_: Any) -> None:
            pass

    kind = type("Stopped", (Chat,), {"stop": Stop()})
    chat.__class__ = kind
    ((what, note),) = chat.ask([], question)
    assert what == "note" and "without this question" in note
    assert chat.messages == [] and chat.count == 0
    size = len(f"off<u>{question}")
    assert heard[:3] == [size, size - 10, size - 20]
    chat.__class__ = Chat
    chat.stop = False
    assert chat.read == f"off<u>{question}"[:20] and chat.state.n == 20
    assert [new for _, new in chat.ask([], question) if new] == ["Yes"]  # what was read counts
    assert chat.engine.read == [size, size - 20]


def test_too_long_a_question_changes_nothing():
    chat = Chat("Yes", context=100)
    with pytest.raises(ValueError, match="room for 100"):
        list(chat.ask([], "x" * 100))
    assert chat.messages == [] and [new for _, new in chat.ask([], "Hi") if new] == ["Yes"]


def test_an_answer_is_printed(capsys: pytest.CaptureFixture[str]):
    cli.say(Chat("Hm_</think>_Yes_ it is."), [], "Is it?")
    out = capsys.readouterr().out
    assert out.startswith("Hm\n\nYes it is.\n[4 tokens, ") and "GB of memory]" in out


def test_ctrl_c_ends_a_printed_answer_and_twice_the_program(capsys: pytest.CaptureFixture[str]):
    class Interrupted(Chat):
        def ask(self, files: list[str], question: str) -> Iterator[tuple[str, str]]:
            for piece in super().ask(files, question):
                yield piece
                if piece[1] == "One":
                    for _ in range(int(question)):
                        signal.raise_signal(signal.SIGINT)

    before = signal.getsignal(signal.SIGINT)
    chat = Interrupted("One_ two_ three", "One_ two", think="off")
    cli.say(chat, [], "1")
    assert capsys.readouterr().out.startswith("One\n[1 tokens, ")
    with pytest.raises(KeyboardInterrupt):
        cli.say(chat, [], "2")
    assert signal.getsignal(signal.SIGINT) is before


def test_a_script_can_ask_a_question_a_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    chats: list[Chat] = []
    asked: list[tuple[str, str]] = []

    class Noted(Chat):
        def __init__(self, args: Any, folder: Path):
            super().__init__()
            self.args.turbo = "on"
            self.engine.turbo = SimpleNamespace(experts=8)
            chats.append(self)

        def tune(self) -> None:
            self.engine.turbo = SimpleNamespace(experts=8) if self.args.turbo == "on" else None

        def ask(self, files: list[str], question: str) -> Iterator[tuple[str, str]]:
            asked.append((self.effort, question))
            yield "said", "Yes"

    lines = iter(
        [
            "/continue",
            "/clear",
            "Hi",
            "",
            "/think off",
            "Why?",
            "/think",
            "/think hard",
            "/think  xhigh ",
            "/th?",
            "/turbo off",
            "/turbo",
            "/turbo maybe",
            "/exit",
            "No",
        ]
    )

    def read(prompt: str) -> str:
        for line in lines:
            return line
        raise EOFError

    monkeypatch.setattr(cli, "Chat", Noted)
    monkeypatch.setattr(cli, "model_folder", lambda args: Path("/nowhere"))
    monkeypatch.setattr(builtins, "input", read)
    monkeypatch.setattr(sys, "argv", ["dotori"])
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(cli.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    cli.main()
    assert asked == [("low", "Hi"), ("off", "Why?"), ("xhigh", "/th?")] and len(chats) == 1
    out, told = capsys.readouterr()
    assert told == "turbo mode on\n"
    assert "on the screen only" in out and "A new conversation." in out
    assert out.count("Thinking: off") == 2 and out.count("Thinking: xhigh") == 1
    assert "must be one of: off, low, high, xhigh" in out
    assert out.count("turbo mode off") == 2 and "must be one of: on, extreme, off" in out


# The screen


def on_screen(
    make: Callable[[], Any],
    use: Callable[[Talk, Any], Awaitable[None]],
    size: tuple[int, int] = (90, 40),
) -> Talk:
    screen = Talk(SimpleNamespace(think="low", context=1000, squirrel="on"), make)

    async def run() -> None:
        async with screen.run_test(size=size) as pilot:
            await pilot.pause()
            await use(screen, pilot)

    asyncio.run(run())
    return screen


async def until(true: Callable[[], Any]) -> None:
    for _ in range(300):
        if true():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("it did not come")


async def ask(screen: Talk, pilot: Any, question: str) -> None:
    screen.question.insert(question)
    await pilot.press("enter")
    await until(lambda: screen.record and screen.question.text == "" and not screen.busy)


def say(screen: Talk, part: str) -> str:
    return " ".join(" ".join(str(s.render()).split()) for s in screen.query(part).results(Static))


def test_the_screen_shows_question_thoughts_and_answer():
    chat = Chat("Hm,_ easy._</think>\n\n_**Yes**_ it is.", "No.")

    async def use(screen: Talk, pilot: Any) -> None:
        await ask(screen, pilot, "이건 도토리야?")
        assert say(screen, ".you") == "이건 도토리야?"
        box = screen.query_one(Collapsible)
        assert box.collapsed and box.title == "Thought for 3 tokens"
        assert screen.query_one(Markdown).source == "**Yes** it is."
        assert "5 tokens" in say(screen, ".quiet") and "5 dug up a word" in say(screen, "#ground")
        assert f"think low · {chat.size} / 1,000 tokens" in say(screen, "#status")
        await ask(screen, pilot, "Sure?")
        # it ended within its thoughts: they stay open
        assert [box.collapsed for box in screen.query(Collapsible)] == [True, False]
        assert len(screen.query(Markdown)) == 1 and len(screen.query(".quiet")) == 2

    screen = on_screen(lambda: chat, use)
    assert "".join(screen.record) == (
        "> 이건 도토리야?\n\n**Yes** it is.\n\n> Sure?\n\n"  # the second one only thought
    )


def test_a_drawing_is_shown_while_it_is_written_and_its_code_folded():
    svg = '<svg viewBox="0 0 20 10">_<rect width="20" height="10" fill="red"/>_' + "<g/>_" * 20
    chat = Slow(f"</think>Look:\n```svg\n{svg}</svg>_\n```\n_That was it.", think="low")

    async def use(screen: Talk, pilot: Any) -> None:
        screen.question.insert("Draw")
        await pilot.press("enter")
        await until(lambda: screen.query(Sketch) and screen.query_one(Canvas).strips)
        assert screen.busy and not screen.query_one(Sketch).box.collapsed
        await until(lambda: not screen.busy)
        sketch = screen.query_one(Sketch)
        assert sketch.box.collapsed and sketch.code == svg.replace("_", "") + "</svg>"
        assert [m.source.strip() for m in screen.query(Markdown)] == ["Look:", "That was it."]
        colours = {str(s.style) for strip in screen.query_one(Canvas).strips for s in strip}
        assert colours == {"#ff0000 on #ff0000"}
        assert sketch.canvas.size.height == len(sketch.canvas.strips) > 3
        assert "```svg" in screen.record[-1]  # what stays in the terminal has the code

    on_screen(lambda: chat, use)


def test_keys_of_the_question():
    async def use(screen: Talk, pilot: Any) -> None:
        q = screen.question
        await pilot.press("enter")  # nothing to send
        assert not screen.record
        await pilot.press("a", "ctrl+j", "b")
        assert q.text == "a\nb"
        await ask(screen, pilot, "")
        await ask(screen, pilot, "second")
        assert [r.split("\n\n")[0] for r in screen.record] == ["> a\nb", "> second"]
        await pilot.press("n", "e", "w", "up")
        assert q.text == "second"
        await pilot.press("up")
        assert q.text == "a\nb"
        await pilot.press("up")  # within the text
        assert q.text == "a\nb" and q.cursor_location[0] == 0
        await pilot.press("up", "down", "down")
        assert q.text == "second"
        await pilot.press("down", "down")
        assert q.text == "new"
        await pilot.press("home", "ctrl+d")
        assert q.text == "ew" and screen.is_running
        q.text = ""
        await pilot.press("ctrl+d")
        await pilot.pause()
        assert not screen.is_running

    on_screen(lambda: Chat("Yes", "Yes", think="off"), use)


@pytest.mark.parametrize("key", ["escape", "ctrl+c"])
def test_an_answer_can_be_stopped_and_the_next_question_waits(key: str):
    chat = Slow("_word" * 100, "Yes", think="off")

    async def use(screen: Talk, pilot: Any) -> None:
        screen.question.insert("Go")
        await pilot.press("enter")
        await until(lambda: chat.count > 5)
        await until(lambda: "Digging" in say(screen, ".quiet"))
        await until(lambda: "tokens/s" in say(screen, ".quiet"))
        screen.question.insert("next")
        await pilot.press("enter")  # not now: it stays there
        assert screen.question.text == "next" and len(screen.record) == 1
        await pilot.press(key)
        await until(lambda: not screen.busy)
        assert 5 < chat.count < 100
        await pilot.press("enter")
        await until(lambda: len(screen.record) == 2 and not screen.busy)

    screen = on_screen(lambda: chat, use)
    assert screen.record[1] == "> next\n\nYes\n\n"


def test_commands_and_mistakes_are_answered_without_the_model():
    chat = Chat("Yes", context=100)

    async def use(screen: Talk, pilot: Any) -> None:
        for text, note in (
            ("/think", "Thinking: low"),
            ("/think high", "Thinking: high"),
            ("/think hard", "must be one of: off, low, high, xhigh"),
            ("/picture", "write /picture FILE question"),
            ("/picture /nowhere.jpg What?", "No such file"),
            ("x" * 100, "room for 100"),
        ):
            await ask(screen, pilot, text)
            assert note in str(list(screen.query(".note"))[-1].render())
        assert "think high" in say(screen, "#status") and chat.engine.read == []
        await ask(screen, pilot, "Hi")
        assert len(chat.engine.read) == 1

    on_screen(lambda: chat, use)


def test_a_question_can_be_asked_while_the_model_is_opened():
    ready = threading.Event()

    def make() -> Chat:
        ready.wait(5)
        return Chat("Yes", think="off")

    async def use(screen: Talk, pilot: Any) -> None:
        screen.question.insert("Hi")
        await pilot.press("enter")
        await until(lambda: "Opening the model" in say(screen, ".quiet"))
        ready.set()
        await until(lambda: not screen.busy)
        assert screen.query_one(Markdown).source == "Yes"

    on_screen(make, use)


@pytest.mark.parametrize("when", ["opening", "answering"])
def test_what_breaks_is_told_after_the_screen_has_gone(
    when: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    class Broken(Chat):
        def ask(self, files: list[str], question: str) -> Iterator[tuple[str, str]]:
            yield "said", "Ye"
            raise RuntimeError("no GPU")

    def make() -> Chat:
        if when == "opening":
            raise RuntimeError("no GPU")
        return Broken(think="off")

    screen = Talk(SimpleNamespace(think="low", context=1000, squirrel="on"), make)

    def run() -> None:
        async def use() -> None:
            async with screen.run_test() as pilot:
                screen.question.insert("Hi")
                await pilot.press("enter")
                await until(lambda: not screen.is_running)

        asyncio.run(use())

    monkeypatch.setattr(screen, "run", run)
    with pytest.raises(RuntimeError, match="no GPU"):
        screen.talk()
    if when == "answering":
        assert screen.chat.engine.closed.is_set() and "> Hi\n\nYe" in capsys.readouterr().out


@pytest.mark.parametrize("size", [(80, 24), (50, 16), (200, 60)])
def test_the_question_and_the_end_of_the_answer_can_be_seen(size: tuple[int, int]):
    chat = Chat("_".join(f"line {n}\n\n" for n in range(60)) + "_the end", think="off")

    async def use(screen: Talk, pilot: Any) -> None:
        await ask(screen, pilot, "Write")
        screen.question.insert("one\ntwo")
        await pilot.pause(0.2)
        picture = screen.export_screenshot().replace("&#160;", " ")
        for text in ("the end", "one", "two", "send", "dotori"):
            assert text in picture, text
        assert "3 acorns · 5 dug up a word" in say(screen, "#ground")
        await pilot.press("pageup")
        await pilot.pause(0.5)
        assert "the end" not in screen.export_screenshot().replace("&#160;", " ")

    on_screen(lambda: chat, use, size)


def test_the_store_is_high_where_many_experts_are_and_bright_where_one_came():
    held = [(0, e) for e in range(100)] + [(1, e) for e in range(50)] + [(2, 0)]
    text = ground(held, {(1, 7)}, layers=4)
    assert text.plain == "█▅▂▁"
    assert [str(s.style) for s in text.spans[:3]] == [ACORN, NOW, ACORN]
    assert ground([], set()).plain == "▁" * 40
    assert screens.acorn().plain.count("\n") == 8


def test_exit_ends_the_conversation_also_during_an_answer():
    chat = Slow("_word" * 100, think="off")

    async def use(screen: Talk, pilot: Any) -> None:
        screen.question.insert("Go")
        await pilot.press("enter")
        await until(lambda: chat.count > 5)
        screen.question.insert("/exit")
        await pilot.press("enter")
        await pilot.pause()
        assert not screen.is_running

    screen = on_screen(lambda: chat, use)
    assert len(screen.record) == 1 and "/exit" not in screen.record[0]


@pytest.mark.parametrize("command", ["/setting", "/settings"])
def test_the_settings_open_over_a_conversation_and_it_goes_on(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    chat = Slow("_word" * 60, "Yes", think="high")  # by a flag or /think; the file says low
    chat.args.temperature = 0.7

    async def use(screen: Talk, pilot: Any) -> None:
        screen.args = chat.args  # one and the same, as in cli.main
        screen.question.insert("Go")
        await pilot.press("enter")
        await until(lambda: chat.count > 5)
        screen.question.insert(command)
        await pilot.press("enter")
        await pilot.pause()
        top: Any = screen.screen
        assert isinstance(top, Settings) and "q back" in str(top.query_one("#keys").render())
        count = chat.count
        await until(lambda: chat.count > count + 5)  # the answer goes on meanwhile

        async def change(name: str, value: str) -> str:
            while top.here != name:
                await pilot.press("enter" if top.here in top.folded else "down")
            await pilot.press("enter", "ctrl+u", *value, "enter")
            await pilot.pause()
            return str(top.query_one("#note").render())

        assert "next start" in await change("pool_gb", "3")
        assert "next answer" in await change("context", "2000")
        await pilot.press("escape")
        await until(lambda: not screen.busy and chat.args.context == 2000)
        notes = " ".join(str(n.render()) for n in screen.query(".note").results(Static))
        assert "next answer on: " in notes and "2,000 tokens" in notes
        assert "next start on: " in notes and "3.0 GB" in notes
        # what was not changed there stays as it was in this conversation
        assert chat.effort == "high" and chat.args.temperature == 0.7
        assert not hasattr(chat.args, "pool_gb")
        assert screen.focused is screen.question and say(screen, ".you") == "Go"

        await ask(screen, pilot, command)
        await pilot.press("q")  # nothing changed: nothing is said
        await pilot.pause()
        assert len(screen.query(".note")) == 2
        await ask(screen, pilot, "Sure?")
        assert len(chat.messages) == 4

    on_screen(lambda: chat, use)


def test_think_changed_in_the_settings_counts_in_the_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    chat = Chat()

    async def use(screen: Talk, pilot: Any) -> None:
        screen.args = chat.args
        screen.question.insert("/settings")
        await pilot.press("enter")
        await pilot.pause()
        top: Any = screen.screen
        while top.here != "think":
            await pilot.press("down")
        await pilot.press("right", "escape")
        await until(lambda: chat.effort == "xhigh")

    on_screen(lambda: chat, use)


def test_the_screen_says_whether_turbo_mode_is_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    (tmp_path / "dotori").mkdir()
    (tmp_path / "dotori/settings.json").write_text('{"turbo": "on"}')
    chat = Chat("Yes", "Yes")
    chat.args.turbo = "on"
    engine = chat.engine
    engine.turbo = SimpleNamespace(experts=8)

    def tune() -> None:  # in the thread of the model
        experts = {"on": 8, "extreme": 5}.get(chat.args.turbo)
        engine.turbo = SimpleNamespace(experts=experts) if experts else None

    monkeypatch.setattr(chat, "tune", tune)

    async def use(screen: Talk, pilot: Any) -> None:
        screen.args = chat.args

        def notes() -> list[str]:
            return [str(n.render()) for n in screen.query(".note").results(Static)]

        async def switch() -> None:
            screen.question.insert("/settings")
            await pilot.press("enter")
            await pilot.pause()
            top: Any = screen.screen
            while top.here != "turbo":
                await pilot.press("down")
            await pilot.press("right", "escape")

        await until(lambda: notes() == ["turbo mode on"])
        await until(lambda: screen.question.border_title == "turbo mode on")
        await switch()
        await until(lambda: notes()[-1].startswith("extreme turbo mode on, with 8 experts"))
        engine.matrices = Path("better.safetensors")
        await until(lambda: notes()[-1] == "extreme turbo mode on")
        await until(lambda: screen.question.border_title == "extreme turbo mode on")
        await switch()
        await until(lambda: notes()[-1] == "turbo mode off")
        await until(lambda: not screen.question.border_title)
        screen.question.insert("/turbo off")
        await pilot.press("enter")
        await until(lambda: notes()[-1] == "turbo mode off" and not screen.question.border_title)
        for command, note in (
            ("/turbo", "turbo mode off"),
            ("/turbo off", "turbo mode off"),
            ("/turbo maybe", "must be one of: on, extreme, off"),
        ):
            before = len(notes())
            await ask(screen, pilot, command)
            await until(lambda before=before: len(notes()) == before + 1)
            assert notes()[-1] == note
        await ask(screen, pilot, "/turbo on")
        await until(lambda: notes()[-1] == "turbo mode on")
        assert engine.read == []  # none of it was a question
        engine.trouble = "it failed"
        await until(lambda: notes()[-1].endswith("stops at every layer: it failed"))

    on_screen(lambda: chat, use)


def doings(chat: Chat, question: str, size: tuple[int, int] = (120, 40)) -> list[str]:
    """What the squirrel does one after the other, from the question to after the answer."""
    seen: list[str] = []

    async def use(screen: Talk, pilot: Any) -> None:
        squirrel = screen.query_one(Squirrel)
        move = squirrel.move

        def look() -> None:
            move()
            if seen[-1:] != [squirrel.what]:
                seen.append(squirrel.what)

        squirrel.timer.stop()
        squirrel.timer = squirrel.set_interval(1 / 60, look)
        await ask(screen, pilot, question)
        await until(lambda: seen[-1:] == ["sit"])
        assert squirrel.region.bottom == screen.question.region.y  # it stands on the frame

    on_screen(lambda: chat, use, size)
    return seen


@pytest.mark.parametrize("missing, does", [(5, "eat"), (50, "dig")])
def test_the_squirrel_does_what_the_model_does(
    missing: int, does: str, monkeypatch: pytest.MonkeyPatch
):
    chat = Slow("_hm" * 60 + "</think>\n\n" + "_word" * 60)
    stream = chat.engine.stream

    def slow(*given: Any) -> Iterator[str]:
        for word in stream(*given):
            chat.engine.spent["missing"] += missing - 5
            yield word

    def read(ids: str, state: State, stop: Callable[[], bool]) -> None:
        for _ in range(20):
            time.sleep(0.02)
            chat.unread -= 1
        state.n += len(ids)

    monkeypatch.setattr(chat.engine, "stream", slow)
    monkeypatch.setattr(chat.engine, "read_all", read)
    seen = doings(chat, "A question")
    assert does in seen and seen[-2:] == ["cheer", "sit"]
    # while it digs for its thoughts, the bubble stays
    assert seen.index("read") < seen.index("think" if does == "eat" else "dig")
    assert ("dig" in seen) == (does == "dig")


def test_the_squirrel_needs_room_and_takes_no_work_without_it():
    async def use(screen: Talk, pilot: Any) -> None:
        squirrel = screen.query_one(Squirrel)
        moves = []
        squirrel.timer.stop()
        squirrel.timer = squirrel.set_interval(0.01, lambda: moves.append(1), pause=True)
        await pilot.pause(0.1)
        assert not squirrel.display and not moves
        await pilot.resize_terminal(120, 40)
        await until(lambda: moves)
        await pilot.resize_terminal(120, 24)
        await pilot.pause(0.1)
        count = len(moves)
        await pilot.pause(0.1)
        assert len(moves) == count

    on_screen(Chat, use, (90, 40))


def test_the_squirrel_comes_and_goes_with_its_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    made = []
    monkeypatch.setattr(Squirrel, "on_mount", lambda self: made.append(self))
    monkeypatch.setattr(Squirrel, "on_show", lambda self: None)
    monkeypatch.setattr(Squirrel, "on_hide", lambda self: None)
    settings.save(settings.load()[0] | {"squirrel": "off"})

    async def use(screen: Talk, pilot: Any) -> None:
        for there in False, True:
            assert len(made) == there and len(screen.query(Squirrel)) == there
            screen.question.insert("/settings")
            await pilot.press("enter")
            await pilot.pause()
            top: Any = screen.screen
            while top.here != "squirrel":
                await pilot.press("down")
            await pilot.press("right", "escape")
            await until(lambda there=there: len(screen.query(Squirrel)) != there)
        assert not screen.query(".note")

    screen = Talk(SimpleNamespace(think="low", context=1000, squirrel="off"), Chat)

    async def run() -> None:
        async with screen.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await use(screen, pilot)

    asyncio.run(run())


def test_every_pose_of_the_squirrel_can_be_drawn():
    for n in range(80):
        for what in "sit", "read", "think", "dig", "eat", "cheer":
            picture = paint(pose(what, n, turned=n % 5, cloud=what in ("think", "dig")))
            assert picture.shape == (HIGH, WIDE, 3)
