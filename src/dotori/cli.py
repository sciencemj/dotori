"""Talk to Qwen4-35B-A3B in the terminal:   dotori ["a question" | serve | settings | setup]"""

import argparse
import os
import platform
import re
import sys
import time
from ctypes import CDLL, c_uint64
from pathlib import Path
from typing import Any

from dotori import settings

REPO = "sciencemj/Qwen4-35B-A3B-4bit-on-ssd"
SIGHT = "vision.safetensors"  # the part of the model that sees pictures
DRAFT = "mtp.safetensors"  # the part that guesses words
# what follows /picture: a file, as a terminal writes it when one is dropped there, and a question
PICTURE = re.compile(r"""('[^']+'|"[^"]+"|(?:\\.|[^\s\\])+)\s*(.*)""", re.DOTALL)
GREY, PLAIN = ("\033[90m", "\033[0m") if sys.stdout.isatty() else ("", "")


def model_folder(args: Any) -> Path:
    if args.model:
        return Path(args.model)
    from huggingface_hub import snapshot_download

    # Pictures may never come: leave out what is for that.
    unused = [SIGHT] if args.draft == "on" else [SIGHT, DRAFT]
    return Path(snapshot_download(REPO, ignore_patterns=unused))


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


class Chat:
    def __init__(self, args: Any):
        from mlx_lm.utils import load_tokenizer

        from dotori.engine import Engine
        from dotori.lm import no_stray_chinese

        self.args, self.folder = args, (folder := model_folder(args))
        self.engine = Engine(
            folder,
            args.pool_gb,
            fast_gpu=args.fast_gpu == "on",
            kv_bits=int(args.kv_bits),
            draft=args.draft == "on",
        )
        self.tokenizer = load_tokenizer(folder)
        self.rule = no_stray_chinese(self.tokenizer.get_vocab())
        self.limit = args.max_tokens
        self.think(args.think)
        self.messages: list[dict[str, Any]] = []
        self.read: list[Any] = []  # what `state` has read: the talk up to the last question
        self.state = self.engine.state()

    def think(self, effort: str) -> None:
        """How long to think from the next answer on. The model is told so before all else, so it
        then reads the whole conversation again."""
        from mlx_lm.sample_utils import make_sampler

        self.effort = settings.check("think", effort)
        how = settings.sampling(self.args, thinking=self.effort != "off")
        self.pick = make_sampler(*how, top_k=self.args.top_k)

    def tokens(self, ask: bool) -> list[Any]:
        from dotori.pictures import place

        ids = self.tokenizer.apply_chat_template(
            self.messages,
            add_generation_prompt=ask,
            enable_thinking=self.effort != "off",
            reasoning_effort=self.effort,
        )
        parts = [p for m in self.messages if isinstance(m["content"], list) for p in m["content"]]
        shown = [p["picture"] for p in parts if p["type"] == "image"]
        return place(ids, shown, self.engine.picture_id) if shown else ids

    def ask(self, files: list[str], question: str) -> None:
        """A question, about pictures if there are files or web addresses. A ValueError or OSError
        says what is wrong with them."""
        from dotori import web
        from dotori.pictures import Picture

        shown = [
            Picture.open(
                web.get(file)
                if file.startswith(("http://", "https://"))
                else Path(file).expanduser().read_bytes()
            )
            for file in files
        ]
        if shown:
            get_sight(self.args, self.folder)
        parts = [{"type": "image", "picture": picture} for picture in shown]
        self.answer([*parts, {"type": "text", "text": question}] if parts else question)

    def answer(self, question: str | list[dict[str, Any]]) -> None:
        from dotori.lm import asked_in_chinese

        self.messages.append({"role": "user", "content": question})
        try:
            so_far, whole = self.tokens(ask=False), self.tokens(ask=True)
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
        self.engine.read_all(so_far[len(self.read) :], self.state)
        self.read = so_far

        # A state cannot go back, and the thoughts of an answer are left out of the next prompt:
        # so the answer goes on from a lent one.
        text = self.tokenizer.detokenizer
        text.reset()
        thinking, said, count, start = self.effort != "off", "", 0, time.perf_counter()
        print(GREY if thinking else "", end="", flush=True)
        rules = [] if asked_in_chinese(self.messages) else [self.rule]
        try:
            with self.state.lend() as lent:
                ids = whole[len(so_far) :]
                most = min(self.limit, room)
                for token in self.engine.stream(ids, lent, most, self.pick, rules):
                    count += 1
                    if count == 1:
                        start = time.perf_counter()
                    text.add_token(token)
                    new = text.last_segment
                    if thinking and "</think>" in new:
                        before, _, new = new.partition("</think>")
                        thinking = False
                        print(f"{before}{PLAIN}\n", flush=True)
                    if not thinking:
                        said += new
                    print(new, end="", flush=True)
        except KeyboardInterrupt:
            pass
        text.finalize()
        said += "" if thinking else text.last_segment
        took = time.perf_counter() - start
        speed = f"{(count - 1) / took:.1f} tokens/s" if count > 1 else ""
        print(f"{text.last_segment}{PLAIN}\n{GREY}[{count} tokens, {speed}, ", end="")
        print(f"{memory_gb():.1f} GB of memory]{PLAIN}\n", flush=True)
        self.messages.append({"role": "assistant", "content": said.strip()})


def arguments(given: list[str] | None = None) -> Any:
    """The settings, from the flags first and then from the file, and what to do with them."""
    values, wrong = settings.load()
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
        "important ones step by step",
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
    parser.add_argument("--max-prompt", help=argparse.SUPPRESS)  # see settings.OLD
    args: Any = parser.parse_args(given)
    word = args.question[0] if len(args.question) == 1 else ""
    args.command = word if word in ("serve", "settings", "setup") else "chat"
    if args.picture and (args.command != "chat" or not args.question):
        parser.error("--picture needs a question; in a conversation write /picture FILE question")
    if args.command in ("settings", "setup"):
        if any(getattr(args, name) != value for name, value in values.items()):
            parser.error("a flag counts for one run; change it on the settings screen instead")
        return args
    if args.max_prompt is not None or settings.OLD in wrong:
        print(settings.OLD, file=sys.stderr)
    # never start without, say, the API key that the file was meant to ask for
    if wrong := [w for w in wrong if w != settings.OLD]:
        parser.error(f"{settings.path()}: {'; '.join(wrong)}. `dotori settings` mends it")
    return args


def dropped(line: str) -> tuple[list[str], str]:
    """The picture and the question of `/picture FILE question`; another line is just a question."""
    command, _, rest = line.partition(" ")
    if command != "/picture":
        return [], line
    if not (found := PICTURE.match(rest.strip())):
        raise ValueError("write /picture FILE question")
    file, question = found.groups()
    file = file[1:-1] if file[0] in "'\"" else re.sub(r"\\(.)", r"\1", file)
    return [file], question


def main() -> None:
    args = arguments()
    on_screen = sys.stdin.isatty() and sys.stdout.isatty()
    if args.command in ("settings", "setup") and not on_screen:
        sys.exit(f"This needs a terminal. The file with the settings is {settings.path()}")
    if args.command == "settings":
        from dotori.screens import Settings

        Settings().run()
        return
    if (sys.platform, platform.machine()) != ("darwin", "arm64"):
        sys.exit("This needs a Mac with Apple Silicon.")

    new = args.command == "chat" and not args.model and not settings.path().exists()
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
    chat = Chat(args)
    if args.question:
        try:
            return chat.ask(args.picture, " ".join(args.question))
        except (OSError, ValueError) as error:
            sys.exit(str(error))
    print(
        f"{GREY}Ctrl-C stops an answer, Ctrl-D ends. "
        f"/picture FILE question asks about a picture.\n"
        f"/think {'|'.join(settings.THINK)} changes how long it thinks (now {chat.effort})."
        f"{PLAIN}\n"
    )
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return print()
        if question:
            print()
            command, _, rest = question.partition(" ")
            try:
                if command != "/think":
                    chat.ask(*dropped(question))
                    continue
                if rest:
                    chat.think(rest)
                print(f"{GREY}Thinking: {chat.effort} ({', '.join(settings.THINK)}){PLAIN}\n")
            except (OSError, ValueError) as error:
                print(f"{error}\n")


if __name__ == "__main__":
    main()
