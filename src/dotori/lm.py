"""What connects the engine to mlx-lm, and what it needs from there: mlx-lm can generate with it as
with a model of its own, and its kind of logits processors work in `Engine.stream`.

    model = Model(Engine(folder))
    for out in mlx_lm.stream_generate(model, load_tokenizer(folder), ids): ..."""

import math
import re
from collections import Counter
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


class Repeats:
    """Notices when an answer turns in a circle, saying the same again and again. Works with the
    tokens of `Engine.stream` as with those of mlx-lm:

        repeats = Repeats(tokenizer.get_vocab())
        for token in engine.stream(ids):
            if repeats.add(token):  # end the answer, ask the user, or write anew from
                ...                 # its first `repeats.start` tokens

    It does not count what stood in the thoughts, which the answer may repeat. Tables or data of
    many equal lines look the same to it, so it may be wrong."""

    LENGTH = 8  # tokens that count as repeated where they stood in the answer three times before
    TEXT = 256, 0.6  # so many tokens, and the part of them that must be repeated
    CODE = 1024, 0.9  # in code and tool calls, which may repeat themselves much more

    def __init__(self, vocab: dict[str, int]):
        self.thought, self.call, self.called = (
            vocab.get(mark, -1) for mark in ("</think>", "<tool_call>", "</tool_call>")
        )
        self.fences = [vocab[mark] for mark in ("```", "Ġ```") if mark in vocab]
        self.reset()

    def reset(self) -> None:
        """Before another answer."""
        self.before = 0  # tokens of the answer before `said`
        self.clear()

    def clear(self) -> None:
        self.said: list[int] = []  # since the thoughts, or the thoughts
        self.times = Counter[tuple[int, ...]]()
        self.old: list[bool] = []  # which tokens were repeated
        self.code = False

    def add(self, token: int) -> bool:
        """The next token of the answer. True: it turns in a circle."""
        self.said.append(token)
        if token == self.thought:
            self.before += len(self.said)
            self.clear()
            return False
        if token in self.fences or token in (self.call, self.called):
            self.code = token == self.call if token not in self.fences else not self.code
            self.old.clear()  # what may be repeated in code does not count behind it
        last = tuple(self.said[-self.LENGTH :])
        self.old.append(self.times[last] > 2)
        self.times[last] += 1
        many, part = self.CODE if self.code else self.TEXT
        return sum(self.old[-many:]) > part * many

    @property
    def start(self) -> int:
        """How many tokens the answer had before the first of what it now repeats. Behind that
        there may be other text; but written anew from later on, answers got into it again."""
        n, many = self.LENGTH, (self.CODE if self.code else self.TEXT)[0]
        now = {
            tuple(self.said[i : i + n])
            for i in range(max(0, len(self.said) - many), len(self.said))
        }
        often = {words for words in now if self.times[words] > 3}
        places = (i for i in range(len(self.said)) if tuple(self.said[i : i + n]) in often)
        return self.before + next(places, len(self.said))


def other_than(words: list[int], said: int) -> Processor:
    """Keeps `words` from being chosen right behind the first `said` tokens."""

    def process(tokens: mx.array, logits: mx.array) -> mx.array:
        if tokens.size != said or not words:
            return logits
        refused = mx.zeros(logits.shape[-1], mx.bool_)
        refused[mx.array(words)] = True
        return mx.where(refused, -mx.inf, logits)

    return process


# The K highest of x (rows, n) and where they are, the highest first. A SIMD group looks at 32 at
# once and skips those below its own K-th, nearly all; one thread puts the lists of all together.
# Of equal ones at the end any may be taken.
LIKELIEST: Any = mx.fast.metal_kernel(
    name="qwen4_likeliest",
    input_names=["x"],
    output_names=["ids", "best"],
    source="""
        const uint n = x_shape[1], me = thread_position_in_threadgroup.x, lane = me % 32;
        const uint group = me / 32, groups = threads_per_threadgroup.x / 32;
        const uint row = threadgroup_position_in_grid.y;
        threadgroup float high[8 * K];
        threadgroup uint who[8 * K];
        float v[K];
        uint w[K];
        for (uint i = 0; i < K; i++) {
            v[i] = -INFINITY;
            w[i] = 0;
        }
        for (uint i = group * 32; i < n; i += groups * 32) {
            const uint at = i + lane;
            float a = at < n ? float(x[row * n + at]) : -INFINITY;
            while (simd_any(a > v[K - 1])) {
                const float most = simd_max(a);
                const uint from = simd_min(a == most ? lane : 32u);
                uint p = K - 1;
                for (; p > 0 && v[p - 1] < most; p--) {
                    v[p] = v[p - 1];
                    w[p] = w[p - 1];
                }
                v[p] = most;
                w[p] = i + from;
                if (lane == from) a = -INFINITY;
            }
        }
        for (uint i = 0; lane == 0 && i < K; i++) {
            high[group * K + i] = v[i];
            who[group * K + i] = w[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; me == 0 && i < K; i++) {
            uint b = 0;
            for (uint j = 1; j < groups * K; j++) if (high[j] > high[b]) b = j;
            best[row * K + i] = high[b];
            ids[row * K + i] = who[b];
            high[b] = -INFINITY;
        }
    """,
)
MOST = 64  # so many LIKELIEST finds fast


def likeliest(x: mx.array, k: int) -> tuple[mx.array, mx.array]:
    return LIKELIEST(
        inputs=[x],
        template=[("K", k)],
        grid=(256, x.shape[0], 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(x.shape[0], k)] * 2,
        output_dtypes=[mx.uint32, mx.float32],
    )


def kernel_sampler(temperature: float, top_p: float, top_k: int) -> Callable[[mx.array], mx.array]:
    """mlx-lm's sampler with the same chances for each word, for a `top_k` up to MOST. That one
    sorts the whole vocabulary twice for each word."""

    def pick(logprobs: mx.array) -> mx.array:
        ids, best = likeliest(logprobs, top_k)
        if 0 < top_p < 1:
            chances = mx.exp(best)
            above = mx.cumsum(chances, axis=-1, inclusive=False)
            whole = mx.exp(logprobs.astype(mx.float32)).sum(axis=-1, keepdims=True)
            # those as likely as the last one stay too
            last = mx.where(above < top_p * whole, best, mx.inf).min(axis=-1, keepdims=True)
            best = mx.where(best < last, -mx.inf, best)
        at = mx.random.categorical(best * (1 / temperature))
        return mx.take_along_axis(ids, at[..., None], axis=-1)[..., 0]

    return pick


def chooser(
    temperature: float, top_p: float, top_k: int, floor: float = 0
) -> Callable[[mx.array], mx.array]:
    """mlx-lm's sampler, but words less likely than `floor` (0 to 1) are not chosen. Where no word
    is that likely, it chooses among all, as without a floor."""
    from mlx_lm.sample_utils import make_sampler

    quick = temperature and 0 < top_k <= MOST and mx.metal.is_available()
    pick = (kernel_sampler if quick else make_sampler)(temperature, top_p, top_k=top_k)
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
