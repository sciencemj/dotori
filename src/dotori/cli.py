"""Talk to Qwen4-35B-A3B in the terminal:   dotori ["a question" | serve | pi | settings | setup]"""

import argparse
import os
import platform
import re
import shutil
import signal
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from ctypes import CDLL, c_uint64
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from dotori import history, settings

# The name it had before "-dotori-16GB-Mac"; Hugging Face leads from there to the new one. Files are
# kept under the name asked for: with the new one, who has the model would download it all again.
REPO = "sciencemj/Qwen4-35B-A3B-4bit-on-ssd"
SIGHT = "vision.safetensors"  # the part of the model that sees pictures
DRAFT = "mtp.safetensors"  # the part that guesses words
# Better versions of many of its matrices, and the branch of REPO that has them. In the main branch
# dotori 0.4.0 and older would download them too, without using them.
MATRICES = "matrices.safetensors", "matrices"
# what follows /picture: a file, as a terminal writes it when one is dropped there, and a question
PICTURE = re.compile(r"""('[^']+'|"[^"]+"|(?:\\.|[^\s\\])+)\s*(.*)""", re.DOTALL)
# a block of code in an answer: what is before it in its lines, the code, and its end if it has one
CODE = re.compile(
    r"^([ \t]*)(`{3,}|~{3,})[^`\n]*\n(.*?)(?:^[ \t]*\2[ \t]*$|(\Z))", re.DOTALL | re.MULTILINE
)
PI_CONTEXT = 128_000  # an agent reads many files: `context` with pi where the user has set none
GREY, PLAIN = ("\033[90m", "\033[0m") if sys.stdout.isatty() else ("", "")


def model_folder(args: Any) -> Path:
    """Downloads what is needed and not there yet. Then `args.matrices` is a file, or empty."""
    wanted, args.matrices = args.matrices, "" if args.matrices == "off" else args.matrices
    if args.model:
        # It may be another model with matrices of the same shapes: only the user can know.
        return Path(args.model)
    from huggingface_hub import hf_hub_download, snapshot_download

    # Pictures may never come: leave out what is for that.
    unused = [SIGHT] if args.draft == "on" else [SIGHT, DRAFT]
    folder = Path(snapshot_download(REPO, ignore_patterns=unused))
    if not wanted:
        try:
            args.matrices = hf_hub_download(REPO, MATRICES[0], revision=MATRICES[1])
        except OSError as error:  # no network, or no room: all works without them
            print(f"Going on without the calibrated matrices: {error}", file=sys.stderr)
    return folder


def get_sight(args: Any, folder: Path) -> None:
    """Downloads the part that sees (0.9 GB) if it is not there."""
    if (folder / SIGHT).is_file():
        return
    if args.model:
        raise ValueError(f"{folder} has no {SIGHT}, which is needed for pictures")
    from huggingface_hub import hf_hub_download

    hf_hub_download(REPO, SIGHT, revision=folder.name)


def memory_gb() -> float:
    """What this process takes now, as Activity Monitor counts it."""
    raw = (c_uint64 * 64)()
    CDLL(None).proc_pid_rusage(os.getpid(), 4, raw)
    return raw[9] / 1e9


def turbo_mode(engine: Any) -> str:
    """Whether it is on, for the user."""
    if not engine.turbo:
        return "turbo mode off"
    but = f", but the GPU stops at every layer: {engine.trouble}" if engine.trouble else ""
    if engine.turbo.experts < 8 and not engine.matrices:
        but += ", with 8 experts: fewer need the calibrated matrices"
    return f"{turbo_name(engine)} on{but}"


def turbo_name(engine: Any) -> str:
    return "extreme turbo mode" if engine.turbo.experts < 8 else "turbo mode"


class Chat:
    """A conversation. It must be used in the thread that made it: MLX wants that."""

    # What to do with an answer that only repeats itself: "back" to before that and write on anew,
    # "on" as it is, or "end" it. Whoever shows the answer may ask the user.
    decide: Callable[[], str] = staticmethod(lambda: "end")

    def __init__(self, args: Any, folder: Path):
        from mlx_lm.utils import load_tokenizer

        from dotori.engine import Engine
        from dotori.lm import Repeats, no_stray_chinese
        from dotori.turbo import turbo

        self.args, self.folder = args, folder
        self.engine = Engine(
            folder,
            args.pool_gb,
            fast_gpu=args.fast_gpu == "on",
            kv_bits=int(args.kv_bits),
            draft=args.draft == "on",
            turbo=turbo(args),
            matrices=args.matrices,
        )
        self.tokenizer = load_tokenizer(folder)
        vocab = self.tokenizer.get_vocab()
        self.rule, self.repeats = no_stray_chinese(vocab), Repeats(vocab)
        self.think(args.think)
        self.clear()
        # for whoever shows it: tokens of the conversation and those still to be read; of the last
        # answer the tokens, those of its thoughts, how many a second, and how many experts each
        # needed from the SSD
        self.size = self.unread = self.count = self.thoughts = 0
        self.speed = self.dug = 0.0

    def clear(self) -> None:
        """A new conversation. The one before stays on the disk."""
        self.file = history.new()
        self.messages: list[dict[str, Any]] = []
        self.read: list[Any] = []  # what `state` has read: the talk up to the last question
        self.state = self.engine.state()
        self.stop = False  # another thread may set it, to end an answer
        self.size = 0

    def resume(self, file: Path) -> None:
        """Goes on with a conversation from the disk. A ValueError or OSError says why not."""
        messages = history.load(file)
        self.clear()
        self.file, self.messages = file, messages
        if any(isinstance(m["content"], list) for m in messages):
            get_sight(self.args, self.folder)
        self.size = len(self.tokens(ask=False))

    def save(self) -> None:
        if self.messages:
            history.save(self.file, self.messages)

    def think(self, effort: str) -> None:
        """How long to think from the next answer on. The model is told so before all else, so it
        then reads the whole conversation again."""
        self.effort = settings.check("think", effort)

    def switch(self, turbo: str) -> None:
        """Turbo mode "on", "extreme" or "off", for this conversation."""
        self.args.turbo = settings.check("turbo", turbo)
        self.tune()

    def tune(self) -> None:
        """Turbo mode as `args` have it now, from the next answer on."""
        from dotori.turbo import turbo

        self.engine.tune(turbo(self.args))

    def tokens(self, ask: bool) -> list[Any]:
        from dotori.pictures import place

        ids = self.tokenizer.apply_chat_template(
            self.messages,
            add_generation_prompt=ask,
            enable_thinking=self.effort != "off",
            reasoning_effort=self.effort,
            preserve_thinking=self.args.keep_thoughts == "on",
        )
        parts = [p for m in self.messages if isinstance(m["content"], list) for p in m["content"]]
        shown = [p["picture"] for p in parts if p["type"] == "image"]
        return place(ids, shown, self.engine.picture_id) if shown else ids

    def ask(self, files: list[str], question: str) -> Iterator[tuple[str, str]]:
        """The answer to a question, about pictures if there are files or web addresses: pieces of
        text, each a "thought", "said" or a "note" to the user; after a "back" the whole answer
        comes anew. A ValueError or OSError says what is wrong with the question; it is then not
        part of the conversation."""
        from dotori import web
        from dotori.pictures import Picture

        self.stop = False
        shown = [
            Picture.open(
                web.get(file)
                if file.startswith(("http://", "https://"))
                else Path(file).expanduser().read_bytes()
            )
            for file in files
        ]
        if shown:
            if not self.args.model and not (self.folder / SIGHT).is_file():
                yield "note", "Getting the part of the model that sees (0.9 GB, once) ..."
            get_sight(self.args, self.folder)
        parts = [{"type": "image", "picture": picture} for picture in shown]
        yield from self.answer([*parts, {"type": "text", "text": question}] if parts else question)

    def answer(self, question: str | list[dict[str, Any]]) -> Iterator[tuple[str, str]]:
        from dotori.lm import asked_in_chinese, asked_in_korean, chooser, other_than

        self.messages.append({"role": "user", "content": question})
        try:
            whole = self.tokens(ask=True)
            # Room for an answer: leave out the oldest thoughts, and many at once, since all behind
            # them must then be read again.
            room = self.args.context - len(whole)
            if room < min(self.args.max_tokens, self.args.context // 4):
                for m in self.messages if self.args.keep_thoughts == "on" else []:
                    if m.pop("reasoning_content", None):
                        whole = self.tokens(ask=True)
                        if len(whole) <= self.args.context // 2:
                            break
            so_far = self.tokens(ask=False)
            if (room := self.args.context - len(whole)) <= 0:
                raise ValueError(
                    f"With this the conversation has {len(whole)} tokens; with the answer there is "
                    f"room for {self.args.context} (context in the settings). Ask something "
                    "shorter, or start anew."
                )
        except ValueError:
            self.messages.pop()
            raise
        if so_far[: len(self.read)] != self.read:
            self.read, self.state = [], self.engine.state()
        self.count = self.thoughts = 0
        self.speed = self.dug = 0.0
        self.size = len(whole)

        def stop() -> bool:
            self.unread = len(so_far) - self.state.n
            return self.stop

        self.engine.read_all(so_far[len(self.read) :], self.state, stop)
        self.read, self.unread = so_far[: self.state.n], 0
        if self.stop:
            self.messages.pop()
            yield (
                "note",
                "Stopped before an answer. The conversation goes on without this question.",
            )
            return

        text = self.tokenizer.detokenizer
        thinking, thought, said = False, "", ""

        def pieces(tokens: Iterable[int]) -> Iterator[tuple[str, str]]:
            nonlocal thinking, thought, said
            text.reset()
            thinking, thought, said, self.thoughts = self.effort != "off", "", "", 0
            for token in tokens:
                self.thoughts += thinking
                text.add_token(token)
                new = text.last_segment
                if thinking and "</think>" in new:
                    last, _, new = new.partition("</think>")
                    thinking, thought = False, thought + last
                    yield "thought", last
                if thinking:
                    thought += new
                else:
                    new = new if said else new.lstrip("\n")  # which follow the thoughts
                    said += new
                yield "thought" if thinking else "said", new
            text.finalize()
            if thinking:
                thought += text.last_segment
            else:
                said += text.last_segment
            yield "thought" if thinking else "said", text.last_segment

        how = settings.sampling(self.args, self.effort != "off")
        floor = settings.floor(self.args, asked_in_korean(self.messages))
        pick = chooser(*how, self.args.top_k, floor)
        rules = [] if asked_in_chinese(self.messages) else [self.rule]
        most = min(self.args.max_tokens, room)
        watch, choice = self.args.repeats == "on", ""
        made: list[int] = []  # the tokens of the answer
        # behind which tokens it was written anew, and the words that led to a circle there
        tried = defaultdict[tuple[int, ...], list[int]](list)

        def write() -> Iterator[int]:
            nonlocal watch, choice
            ids, choice = [*whole[len(so_far) :], *made], ""
            self.count, self.size = len(made), len(whole) + len(made)
            self.repeats.reset()
            for token in made:
                self.repeats.add(token)
                yield token
            # A state cannot go back, and an answer is read again as a part of the next prompt,
            # where it may look a little different: so it goes on from a lent one.
            with self.state.lend() as lent:
                if made:
                    self.engine.read_all(ids[:-1], lent, lambda: self.stop)
                    if self.stop:
                        return
                    ids = ids[-1:]
                other = other_than(tried[tuple(made)], len(ids))
                new, start, dug, before = 0, 0.0, self.engine.spent, 0
                for token in self.engine.stream(ids, lent, most - len(made), pick, [*rules, other]):
                    new, self.count, self.size = new + 1, self.count + 1, self.size + 1
                    if new == 1:
                        start, before = time.perf_counter(), dug["missing"]
                    else:
                        self.speed = (new - 1) / (time.perf_counter() - start)
                        self.dug = (dug["missing"] - before) / (new - 1)
                    made.append(token)
                    yield token
                    if self.stop:
                        return
                    if watch and self.repeats.add(token):
                        waited = time.perf_counter()
                        choice = self.decide()
                        if choice != "on":
                            return
                        watch, choice = False, ""
                        start += time.perf_counter() - waited

        furthest = 2 * most
        try:
            yield from pieces(write())
            while choice:
                begin = min(self.repeats.start, furthest // 2)
                word = made[begin]
                del made[begin:]
                if choice == "end":  # the next answer is not to go on with what it repeated
                    self.size = len(whole) + len(made)
                    for _ in pieces(made):
                        pass
                    yield "note", "Ended: the answer repeated itself. That part is not remembered."
                    break
                tried[tuple(made)].append(word)
                furthest = begin  # if it gets into a circle once more, go back twice as far
                yield "back", ""
                yield from pieces(write())
        finally:  # also when whoever reads this ends it
            if self.args.keep_thoughts != "on":
                self.size -= self.thoughts  # they are not part of the next prompt
            answer = {"role": "assistant", "content": said.strip()}
            if thought.strip():
                answer["reasoning_content"] = thought.strip()
            self.messages.append(answer)

    def held(self) -> list[tuple[int, int]]:
        """The experts in memory: layer and number. Another thread may ask."""
        return self.engine.held()


def say(chat: Chat, files: list[str], question: str) -> None:
    """Prints an answer while it comes. Ctrl-C ends it, and a second one ends the program."""

    def stop(*_: Any) -> None:
        if chat.stop:
            raise KeyboardInterrupt
        chat.stop = True

    def decide() -> str:
        print(f"{PLAIN}\n\nThe answer seems to repeat itself. ", end="")
        reply = input("[b]ack to before that and write anew, [g]o on, or [e]nd it? ")
        return {"b": "back", "g": "on"}.get(reply.strip().lower()[:1], "end")

    if sys.stdin.isatty() and sys.stdout.isatty():
        chat.decide = decide
    last, before = "", signal.signal(signal.SIGINT, stop)
    try:
        for kind, new in chat.ask(files, question):
            if kind == "note":
                print(f"{GREY}{new}{PLAIN}", file=sys.stderr)
            elif kind == "back":
                print(f"{PLAIN}\n\n{GREY}Once more:{PLAIN}\n")
                last = ""
            elif new:
                if kind != last:
                    print(GREY if kind == "thought" else f"{PLAIN}\n\n" if last else "", end="")
                last = kind
                print(new, end="", flush=True)
    finally:
        signal.signal(signal.SIGINT, before)
    if chat.count:
        speed = f"{chat.speed:.1f} tokens/s" if chat.count > 1 else ""
        print(f"{PLAIN}\n{GREY}[{chat.count} tokens, {speed}, ", end="")
        print(f"{memory_gb():.1f} GB of memory]{PLAIN}\n", flush=True)


def arguments(given: list[str] | None = None) -> Any:
    """The settings, from the flags first and then from the file, and what to do with them."""
    values, wrong = settings.load()
    own, rest = for_pi(sys.argv[1:] if given is None else given)
    if rest is not None and values["context"] == settings.SETTINGS["context"].default:
        values["context"] = PI_CONTEXT
    parser = argparse.ArgumentParser(
        prog="dotori",
        description="Qwen4-35B-A3B on a Mac in about 7.2 GB of memory.",
        epilog="The flags count for one run; `dotori settings` changes them for good.",
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="one question; without it, a conversation. The single word `serve` starts a server "
        "with an OpenAI-style API, `settings` opens the settings, and `setup` asks for the most "
        "important ones step by step. `pi` starts the coding agent pi with this model; what "
        "follows that word is for pi",
    )
    parser.add_argument(
        "--picture",
        action="append",
        default=[],
        metavar="FILE",
        help="a picture the question is about, or its web address; can be given several times",
    )
    for title, group in settings.GROUPS.items():
        flags = parser.add_argument_group(title.lower())
        for name, setting in group.items():

            def value(text: str, name: str = name) -> Any:
                try:
                    return settings.check(name, text)
                except ValueError as error:
                    raise argparse.ArgumentTypeError(str(error)) from None

            flags.add_argument(
                f"--{name.replace('_', '-')}",
                type=value,
                default=values[name],
                metavar="|".join(setting.choices) or ("N" if setting.high else name.upper()),
                help=setting.about,
            )
    for name in settings.OLD:
        parser.add_argument(f"--{name.replace('_', '-')}", help=argparse.SUPPRESS)
    args: Any = parser.parse_args(own)
    word = args.question[0] if len(args.question) == 1 else ""
    args.command = word if word in ("serve", "settings", "setup") else "chat"
    if rest is not None:
        args.command, args.rest = "pi", rest
    if args.picture and (args.command != "chat" or not args.question):
        parser.error("--picture needs a question; in a conversation write /picture FILE question")
    if args.command in ("settings", "setup"):
        if any(getattr(args, name) != value for name, value in values.items()):
            parser.error("a flag counts for one run; change it on the settings screen instead")
        return args
    for name, told in settings.OLD.items():
        if getattr(args, name) is not None or told in wrong:
            print(told, file=sys.stderr)
    # never start without, say, the API key that the file was meant to ask for
    if wrong := [w for w in wrong if w not in settings.OLD.values()]:
        parser.error(f"{settings.path()}: {'; '.join(wrong)}. `dotori settings` mends it")
    return args


def for_pi(given: list[str]) -> tuple[list[str], list[str] | None]:
    """What stands before the command `pi`, and what behind it; None: that is not the command."""
    at = 0
    while at < len(given) and given[at].startswith("-"):  # all flags but --help have a value
        at += 1 if "=" in given[at] or given[at] in ("-h", "--help") else 2
    return (given[:at], given[at + 1 :]) if given[at : at + 1] == ["pi"] else (given, None)


def value_of(command: str, line: str) -> str | None:
    """What stands behind /think, /turbo or /save, "" if nothing does; None: the line is not that
    command."""
    first, _, rest = line.partition(" ")
    return rest.strip() if first == command else None


def dropped(line: str) -> tuple[list[str], str]:
    """The picture and the question of `/picture FILE question`; another line is just a question."""
    command, _, rest = line.partition(" ")
    if command != "/picture":
        return [], line
    if not (found := PICTURE.match(rest.strip())):
        raise ValueError("write /picture FILE question")
    file, question = found.groups()
    return [unquoted(file)], question


def unquoted(file: str) -> str:
    """The name of a file as a terminal writes it."""
    return file[1:-1] if file[0] in "'\"" else re.sub(r"\\(.)", r"\1", file)


def store(chat: Chat, name: str) -> str:
    """Writes the code of the last answer, or all of an answer without code, into a new file. Gives
    what to tell the user. Never over another file: the name may be a slip."""
    if not name:
        raise ValueError("write /save FILE")
    if not chat.messages:
        raise ValueError("There is no answer yet.")
    text, file = chat.messages[-1]["content"], Path(unquoted(name)).expanduser().absolute()
    what, blocks = "the whole answer, which has no block of code", list(CODE.finditer(text))
    if blocks:
        block = max(blocks, key=lambda b: len(b[3]))
        text, what = re.sub(f"^{block[1]}", "", block[3], flags=re.MULTILINE), "the code"
        if len(blocks) > 1:
            what = f"the longest of {len(blocks)} blocks of code"
        if block[4] is not None:
            what += ", which is not complete: the answer ended within it"
    try:
        with file.open("x", encoding="utf-8") as f:
            f.write(text.rstrip("\n") + "\n")
    except FileExistsError:
        raise ValueError(f"{file} is there already. Choose another name.") from None
    return f"Saved {what}: {file}"


def main() -> None:
    args = arguments()
    on_screen = sys.stdin.isatty() and sys.stdout.isatty()
    if args.command in ("settings", "setup") and not on_screen:
        sys.exit(f"This needs a terminal. The file with the settings is {settings.path()}")
    if args.command == "settings":
        from dotori.screens import SettingsApp

        SettingsApp().run()
        return
    if (sys.platform, platform.machine()) != ("darwin", "arm64"):
        sys.exit("This needs a Mac with Apple Silicon.")

    if args.command == "pi" and not shutil.which("pi"):
        sys.exit("The coding agent pi is not installed: https://pi.dev says how.")
    if args.picture and not find_spec("PIL"):  # said before the model is downloaded and opened
        from dotori.pictures import NO_PILLOW

        sys.exit(NO_PILLOW)

    new = args.command in ("chat", "pi") and not args.model and not settings.path().exists()
    if args.command == "setup" or (new and on_screen):
        from dotori.screens import Setup

        done = Setup().run()
        if done != "start":
            saved = f"Saved in {settings.path()}. `dotori` starts a conversation."
            print(saved if done else "Nothing was saved or downloaded.")
            return
        args = arguments([] if args.command == "setup" else None)
    if args.command == "serve":
        from dotori.server import serve

        return serve(args)
    if args.command == "pi":
        from dotori.pi import run

        sys.exit(run(args))
    folder = model_folder(args)
    if on_screen and not args.question:
        from dotori.screens import Talk

        return Talk(args, lambda: Chat(args, folder)).talk()
    chat = Chat(args, folder)
    if chat.engine.turbo:
        print(f"{GREY}{turbo_mode(chat.engine)}{PLAIN}", file=sys.stderr)
    if args.question:
        try:
            return say(chat, args.picture, " ".join(args.question))
        except (OSError, ValueError) as error:
            sys.exit(str(error))
    while True:  # a script: a question a line
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return print()
        if question == "/exit":
            return
        if question:
            print()
            try:
                if (turbo := value_of("/turbo", question)) is not None:
                    if turbo:
                        chat.switch(turbo)
                    print(f"{GREY}{turbo_mode(chat.engine)}{PLAIN}\n")
                    continue
                if question == "/clear":
                    chat.clear()
                    print(f"{GREY}A new conversation.{PLAIN}\n")
                    continue
                if (name := value_of("/save", question)) is not None:
                    print(f"{GREY}{store(chat, name)}{PLAIN}\n")
                    continue
                if question == "/continue":
                    raise ValueError("/continue works on the screen only: start dotori by itself.")
                if (effort := value_of("/think", question)) is None:
                    say(chat, *dropped(question))
                    continue
                if effort:
                    chat.think(effort)
                print(f"{GREY}Thinking: {chat.effort} ({', '.join(settings.THINK)}){PLAIN}\n")
            except (OSError, ValueError) as error:
                print(f"{error}\n")


if __name__ == "__main__":
    main()
