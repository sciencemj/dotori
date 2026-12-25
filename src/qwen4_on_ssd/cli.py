"""Talk to Qwen4-35B-A3B in the terminal:   qwen4-on-ssd ["a question"]"""

import argparse
import copy
import os
import platform
import sys
import time
from ctypes import CDLL, c_uint64
from pathlib import Path
from typing import Any

REPO = "sciencemj/Qwen4-35B-A3B-4bit-on-ssd"
GREY, PLAIN = ("\033[90m", "\033[0m") if sys.stdout.isatty() else ("", "")


def download() -> Path:
    from huggingface_hub import snapshot_download

    # The engine cannot read pictures or draft words yet: leave out the weights for that.
    return Path(snapshot_download(REPO, ignore_patterns=["vision.safetensors", "mtp.safetensors"]))


def peak_gb() -> float:
    """The most memory this process ever took, as Activity Monitor counts it."""
    raw = (c_uint64 * 64)()
    CDLL(None).proc_pid_rusage(os.getpid(), 4, raw)
    return raw[30] / 1e9


class Chat:
    def __init__(self, folder: Path, effort: str, limit: int):
        from mlx_lm.sample_utils import make_sampler
        from mlx_lm.utils import load_tokenizer

        from qwen4_on_ssd.engine import Engine

        self.engine, self.tokenizer = Engine(folder), load_tokenizer(folder)
        self.effort, self.limit = effort, limit
        self.pick = make_sampler(temp=1.0, top_p=0.95, top_k=20)  # as Qwen recommends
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
                whole[len(so_far) :], copy.deepcopy(self.state), self.limit, self.pick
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
        print(f"at most {peak_gb():.1f} GB of memory]{PLAIN}\n", flush=True)
        self.messages.append({"role": "assistant", "content": said.strip()})


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="qwen4-on-ssd", description="Qwen4-35B-A3B on a Mac in about 6.5 GB of memory."
    )
    parser.add_argument("question", nargs="*", help="one question; without it, a conversation")
    parser.add_argument("--model", type=Path, help="folder of the model (else: download, 31 GB)")
    parser.add_argument("--think", choices=["off", "low", "high", "xhigh"], default="low")
    parser.add_argument("--max-tokens", type=int, default=8192, help="longest answer")
    args: Any = parser.parse_args()
    if (sys.platform, platform.machine()) != ("darwin", "arm64"):
        sys.exit("This needs a Mac with Apple Silicon.")

    chat = Chat(args.model or download(), args.think, args.max_tokens)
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
