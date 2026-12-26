"""Guesses the next words, for the model to check several at once (multi-token prediction).

The model was trained with one more layer. From what the model had in mind before a word, and that
word, it guesses the word after it: right 7 to 9 times out of 10. Reading two words at once takes
the model 1.35 times as long as one, and reading four twice as long. What is said does not depend
on the guesses: a wrong one is taken back."""

# pyright: reportMissingImports=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from dotori.model import EPS, FEW, Qwen4, times

# How likely all guesses together must be right, for one more to be checked. Best of 0 to 0.8 for
# sampled answers in a chat, about code, with tools and with thoughts.
SURE = 0.7


class Draft:
    def __init__(self, path: Path, model: Qwen4, embed: Any, matrices: Path | None = None):
        """`matrices`: see `Engine`."""
        self.model, self.embed = model, embed
        weights = dict(mx.load(str(path)))
        if matrices:
            better = mx.load(str(matrices)).items()
            weights |= {k: v for k, v in better if k.startswith("mtp.")}
        weights = {k.removeprefix("mtp."): v for k, v in weights.items()}
        # In this file, as Qwen published them, the norms are what is to be added to 1.
        self.norms = [weights.pop(f"pre_fc_norm_{k}.weight") + 1 for k in ("embedding", "hidden")]
        self.enter = [
            [weights.pop(f"fc_{k}.{p}") for p in ("weight", "scales", "biases")]
            for k in ("embedding", "hidden")
        ]
        self.bank = [
            weights.pop(f"layers.0.mlp.experts.{k}.{p}")
            for k in ("gate_up_proj", "down_proj")
            for p in ("weight", "scales", "biases")
        ]
        for name in [k for k in weights if "norm.weight" in k]:
            weights[name] = weights[name] + 1
        self.L = model.layer(weights, "layers.0.", attention=True)
        self.end = [model.mixer(weights, "hyper_connection_mixer"), model.end[1]]
        if weights:
            raise ValueError(f"unexpected weights: {sorted(weights)[:4]}")
        mx.eval(self.norms, self.enter, self.bank, self.L, self.end)
        self.begin, self.look, self.attend = (
            mx.compile(f) for f in (self._begin, model.look, model.attend)
        )
        self.shorten(None)
        self.start()

    def shorten(self, words: np.ndarray | None) -> None:
        """From now on guesses are among these words only: scoring all 248,320 takes most of the
        time of a guess. It needs a copy of their rows, 55 MB for 47,701. None: all words again."""
        end = self.model.end[1]
        if words is not None:
            mx.eval(end := [a[mx.array(words)] for a in end])
        self.words, self.end = words, [self.end[0], end]
        self.close = mx.compile(self._close)

    def start(self) -> None:
        """For a new answer. What was said before it is not read: that would make the guesses only
        a little better."""
        self.held: list[Any] = [None, None, None, None, 0, None]
        self.n, self.mark = 0, (None, 0)

    def _begin(self, x: mx.array, hidden: mx.array) -> mx.array:
        m = self.model
        x = times(mx.fast.rms_norm(x, self.norms[0], EPS), self.enter[0])
        h = mx.fast.rms_norm(hidden, self.norms[1], EPS)
        h = times(h.reshape(*x.shape[:-1], m.streams, m.d), self.enter[1])
        return (x[..., None, :] + h).reshape(hidden.shape)

    def _close(self, c: list[mx.array]) -> list[mx.array]:
        h = self.model.finish(c)[:, -1:]
        out = times(self.model.mix(self.end[0], h)[0], self.end[1]).astype(mx.float32)
        best = mx.argmax(out, axis=-1, keepdims=True)
        sure = mx.exp(mx.take_along_axis(out, best, axis=-1) - mx.logsumexp(out))
        return [best, sure, h]

    def read(self, tokens: list[int], hidden: mx.array, n: int) -> tuple[int, float, mx.array]:
        """After `n` words read `tokens`, before each of which the model had `hidden` in mind. Gives
        the likeliest next word, how likely it is, and what to go on from."""
        m = self.model
        x = self.begin(self.embed.start(np.array(tokens)[:, None])(), hidden)
        *asked, open_, h, back = self.look([x], self.L, mx.array(n))
        y = m.recall(self.L, self.held, n, *asked)
        ids, h, back, shared, x, share, _ = self.attend(self.L, self.L, y, open_, h, back)
        best, sure, h = self.close([h, back, shared, x, share, ids, *self.bank])
        mx.eval(best, sure, h, [a for a in self.held[:4] if a is not None])
        word = best.item()
        return word if self.words is None else int(self.words[word]), sure.item(), h

    def guess(self, tokens: list[int], hidden: mx.array) -> list[int]:
        """The words that probably follow `tokens`, which are said."""
        s = self.held
        s[2], s[4] = self.mark  # forgets the guesses of last time; see `Qwen4.recall`
        n, all_, out = self.n, 1.0, list[int]()
        self.n += len(tokens)
        while len(out) < FEW - 1:
            word, sure, hidden = self.read(tokens, hidden, n)
            if not out:
                self.mark = s[2], s[4]
            if (all_ := all_ * sure) < SURE:
                break
            out.append(word)
            n, tokens = n + len(tokens), [word]
        return out
