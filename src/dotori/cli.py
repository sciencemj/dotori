"""Talk to Qwen4-35B-A3B in the terminal:   dotori ["a question" | serve | settings]"""

import argparse
import copy
import os
import platform
import sys
import time
from ctypes import CDLL, c_uint64
from pathlib import Path
from typing import Any

from dotori import settings

REPO = "sciencemj/Qwen4-35B-A3B-4bit-on-ssd"
GREY, PLAIN = ("\033[90m", "\033[0m") if sys.stdout.isatty() else ("", "")


def model_folder(args: Any) -> Path:
    if args.model:
        return Path(args.model)
    from huggingface_hub import snapshot_download

    # The engine cannot read pictures or draft words yet: leave out the weights for that.
    return Path(snapshot_download(REPO, ignore_patterns=["vision.safetensors", "mtp.safetensors"]))


def memory_gb() -> float:
    """What this process takes now, as Activity Monitor counts it."""
    raw = (c_uint64 * 64)()
    CDLL(None).proc_pid_rusage(os.getpid(), 4, raw)
    return raw[9] / 1e9


class Chat:
    def __init__(self, args: Any):
        from mlx_lm.sample_utils import make_sampler
        from mlx_lm.utils import load_tokenizer

        from dotori.engine import Engine
        from dotori.lm import no_stray_chinese

        folder = model_folder(args)
        self.engine = Engine(folder, args.pool_gb, fast_gpu=args.fast_gpu == "on")
        self.tokenizer = load_tokenizer(folder)
        self.rule = no_stray_chinese(self.tokenizer.get_vocab())
        self.effort, self.limit = args.think, args.max_tokens
        self.pick = make_sampler(
            *settings.sampling(args, thinking=args.think != "off"), top_k=args.top_k
        )
        self.messages: list[dict[str, str]] = []
        self.read: list[int] = []  # what `state` has read: the talk up to the last question
        self.state = self.engine.state()

    def tokens(self, ask: bool) -> list[int]:
        return self.tokenizer.apply_chat_template(
            self.messages,
            add_generation_prompt=ask,
            enable_thinking=self.effort != "off",
            reasoning_effort=self.effort,
        )

    def answer(self, question: str) -> None:
        from dotori.lm import asked_in_chinese

        self.messages.append({"role": "user", "content": question})
        so_far, whole = self.tokens(ask=False), self.tokens(ask=True)
        if so_far[: len(self.read)] != self.read:
            self.read, self.state = [], self.engine.state()
        for i in range(len(self.read), len(so_far), self.engine.step):
            piece = so_far[i : min(i + self.engine.step, len(so_far))]
            self.engine.read(piece, self.state, answer=False)
        self.read = so_far

        # A state cannot go back, and the thoughts of an answer are left out of the next prompt:
        # so the answer goes on from a copy.
        text = self.tokenizer.detokenizer
        text.reset()
        thinking, said, count, start = self.effort != "off", "", 0, time.perf_counter()
        print(GREY if thinking else "", end="", flush=True)
        try:
            words = self.engine.stream(
                whole[len(so_far) :],
                copy.deepcopy(self.state),
                self.limit,
                self.pick,
                [] if asked_in_chinese(self.messages) else [self.rule],
            )
            for token in words:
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
        description="Qwen4-35B-A3B on a Mac in about 6.5 GB of memory.",
        epilog="The flags count for one run; `dotori settings` changes them for good.",
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="one question; without it, a conversation. The single word `serve` starts a server "
        "with an OpenAI-style API, and `settings` opens the settings",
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
    args: Any = parser.parse_args(given)
    word = args.question[0] if len(args.question) == 1 else ""
    args.command = word if word in ("serve", "settings") else "chat"
    if args.command == "settings":
        if any(getattr(args, name) != value for name, value in values.items()):
            parser.error("a flag counts for one run; change it on the settings screen instead")
    elif wrong:  # never start without, say, the API key that the file was meant to ask for
        parser.error(f"{settings.path()}: {'; '.join(wrong)}. `dotori settings` mends it")
    return args


def main() -> None:
    args = arguments()
    if args.command == "settings":
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            sys.exit(f"The settings screen needs a terminal. The file is {settings.path()}")
        return settings.show()
    if (sys.platform, platform.machine()) != ("darwin", "arm64"):
        sys.exit("This needs a Mac with Apple Silicon.")

    if args.command == "serve":
        from dotori.server import serve

        return serve(args)
    chat = Chat(args)
    if args.question:
        return chat.answer(" ".join(args.question))
    print(f"{GREY}Ctrl-C stops an answer, Ctrl-D ends.{PLAIN}\n")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return print()
        if question:
            print()
            chat.answer(question)


if __name__ == "__main__":
    main()
