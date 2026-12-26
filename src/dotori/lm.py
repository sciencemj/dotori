"""What connects the engine to mlx-lm, and what it needs from there: mlx-lm can generate with it as
with a model of its own, and its kind of logits processors work in `Engine.stream`.

    model = Model(Engine(folder))
    for out in mlx_lm.stream_generate(model, load_tokenizer(folder), ids): ..."""

import math
import re
from collections.abc import Callable
from typing import Any

import mlx.core as mx

from dotori.engine import Engine
from dotori.model import State

type Processor = Callable[[mx.array, mx.array], mx.array]

CHINESE = re.compile("[\u3040-\u30ff\u3400-\u9fff]")  # Chinese characters and Japanese kana
# The same in the vocabulary, which has a letter for each byte: also tokens that hold only the first
# bytes of a character.
BYTES = re.compile("[ä-é]|ã[ģĤĥ]")
KOREAN = re.compile("[\u3131-\u318e\uac00-\ud7a3]")
MARGIN = 2.0  # measured: words that slip in are ahead by 1.6 at most, wanted ones by 2.4 or more


class Cache:
    """What the engine remembers of one text, as an mlx-lm prompt cache of one layer. It can be
    copied (`copy.deepcopy`), but not cut back."""

    def __init__(self, held: State):
        self.held = held

    @property
    def state(self) -> list[Any]:
        """Evaluate this before another thread uses the cache: MLX computes a lazy array only in the
        thread that made it."""
        return [self.held.words, self.held.layers]


class Model:
    """The engine, called the way mlx-lm calls its models."""

    def __init__(self, engine: Engine):
        self.engine = engine

    def __call__(self, inputs: mx.array, cache: list[Cache], **_: Any) -> mx.array | None:
        """mlx-lm wants an answer only where it gives a single token."""
        tokens = inputs[0].tolist()
        return self.engine.read(tokens, cache[0].held, answer=len(tokens) == 1)

    def make_cache(self) -> list[Cache]:
        return [Cache(self.engine.state())]


def no_stray_chinese(vocab: dict[str, int], margin: float = MARGIN) -> Processor:
    """Keeps Chinese words out of answers in other languages, where Qwen slips them in. Chinese or
    Japanese may only begin where the likeliest such token is ahead of every other by `margin` (in
    logits): a word that slips in is about as likely as the right one, while a translation or the
    characters of a name, when asked for, are far ahead. Once begun it goes on freely.
    Leave it out when the user writes Chinese or Japanese (`asked_in_chinese`)."""
    ids = [i for piece, i in vocab.items() if BYTES.search(piece)]
    chinese: list[mx.array] = []

    def process(tokens: mx.array, logits: mx.array) -> mx.array:
        if not chinese:
            chinese.append(mx.zeros(logits.shape[-1], mx.bool_))
            chinese[0][mx.array(ids)] = True
        (those,) = chinese
        ahead = mx.where(those, logits, -mx.inf).max() - mx.where(those, -mx.inf, logits).max()
        stray = ~those[tokens[-1]] & (ahead < margin)
        return mx.where(stray & those, -mx.inf, logits)

    return process


def chooser(
    temperature: float, top_p: float, top_k: int, floor: float = 0
) -> Callable[[mx.array], mx.array]:
    """mlx-lm's sampler, but words less likely than `floor` (0 to 1) are not chosen. Where no word
    is that likely, it chooses among all, as without a floor."""
    from mlx_lm.sample_utils import make_sampler

    pick = make_sampler(temperature, top_p, top_k=top_k)
    if not floor:
        return pick

    def choose(logprobs: mx.array) -> mx.array:
        likely = mx.where(logprobs < math.log(floor), -mx.inf, logprobs)
        return pick(mx.where(likely.max(axis=-1, keepdims=True) > -mx.inf, likely, logprobs))

    return choose


def asked_in_chinese(messages: list[dict[str, Any]]) -> bool:
    """Whether the user wrote any Chinese or Japanese."""
    return wrote(CHINESE, messages)


def asked_in_korean(messages: list[dict[str, Any]]) -> bool:
    return wrote(KOREAN, messages)


def wrote(letters: re.Pattern[str], messages: list[dict[str, Any]]) -> bool:
    return any(m["role"] == "user" and letters.search(str(m["content"])) for m in messages)
