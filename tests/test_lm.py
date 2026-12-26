"""What connects the engine to mlx-lm, on the tiny model of test_engine.py."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any

import pytest

mx = pytest.importorskip("mlx.core")

import numpy as np  # noqa: E402
from mlx_lm.generate import generate_step  # noqa: E402
from test_engine import tiny  # noqa: E402

from dotori import lm  # noqa: E402
from dotori.engine import Engine  # noqa: E402


def test_chinese_begins_only_where_it_is_clearly_meant():
    # 中 国 (half a character) あ 。
    pieces = ["ìķ", "Ġthe", "ä¸Ń", "åĽ½", "é", "ãģĤ", "ãĢĤ"]
    process = lm.no_stray_chinese({piece: i for i, piece in enumerate(pieces)}, 2.0)

    def left(last: int, *logits: float) -> list[int]:
        out = process(mx.array([0, last]), mx.array([logits]))
        return [i for i, v in enumerate(out[0].tolist()) if v > -np.inf]

    everything = list(range(7))
    assert left(0, 5, 1, 6.9, 0, 0, 0, 0) == [0, 1, 6]  # not even half a character
    assert left(0, 5, 1, 0, 0, 0, 7.1, 0) == everything
    assert left(2, 5, 1, 0, 3, 0, 0, 0) == everything  # in the middle of a word
    assert left(6, 5, 1, 0, 3, 0, 0, 0) == [0, 1, 6]


def test_an_answer_that_turns_in_a_circle_is_noticed():
    vocab = {"</think>": 1, "<tool_call>": 2, "</tool_call>": 3, "```": 4}
    repeats = lm.Repeats(vocab)

    def noticed(*tokens: int) -> int | None:
        """After how many tokens."""
        repeats.reset()
        return next((n for n, t in enumerate(tokens, 1) if repeats.add(t)), None)

    text = [*range(10, 110)]
    circle = [*range(200, 230)]
    assert noticed(*text, *circle * 20) == 100 + 90 + 7 + 154  # the fourth time, then 0.6 * 256
    assert repeats.start == 100
    assert noticed(*text, 1, *text, *circle * 20) and repeats.start == 201
    assert noticed(*text * 3) is None
    assert noticed(*text * 3, 1, *text) is None  # drafts in the thoughts
    assert noticed(*circle * 20, 1) and repeats.start == 0
    for begin, end in ((4, 4), (2, 3)):  # code may do so for longer
        assert noticed(begin, *circle * 20, end) is None
        assert noticed(begin, *circle * 60) and repeats.start == 1
    assert noticed(4, *circle, 4, *circle * 20) is not None  # behind the code
    assert noticed(*[7] * 300) and repeats.start == 0


def test_a_word_is_not_chosen_again_at_one_place():
    process = lm.other_than([2, 0], 3)
    logits = mx.zeros((1, 4))
    assert process(mx.array([9, 9, 9]), logits).tolist() == [[-np.inf, 0, -np.inf, 0]]
    assert process(mx.array([9, 9, 9, 1]), logits).tolist() == [[0] * 4]
    assert lm.other_than([], 3)(mx.array([9, 9, 9]), logits).tolist() == [[0] * 4]


def test_words_under_the_floor_are_chosen_only_where_all_are():
    def chosen(floor: float, *likely: float) -> set[int]:
        pick = lm.chooser(1.0, 0.95, 0, floor)
        return {pick(mx.log(mx.array([likely]))).item() for _ in range(200)}

    mx.random.seed(0)
    assert chosen(0, 0.5, 0.3, 0.12, 0.08) == {0, 1, 2, 3}
    assert chosen(0.1, 0.5, 0.3, 0.12, 0.08) == {0, 1, 2}
    assert chosen(0.4, 0.3, 0.3, 0.2, 0.2) == {0, 1, 2, 3}  # none is that likely
    assert lm.chooser(0, 0.95, 0, 0.1)(mx.log(mx.array([[0.2, 0.8]]))).item() == 1


def test_mlx_lm_gets_the_same_words_from_it_in_any_thread(tmp_path: Path):
    """Each call may come in another thread, and goes on from a copy."""
    tiny(tmp_path)
    text = np.random.default_rng(2).integers(1, 256, 60).tolist()

    def elsewhere(work: Callable[[], Any]) -> Any:
        with ThreadPoolExecutor(1) as thread:
            return thread.submit(work).result()

    engine = elsewhere(lambda: Engine(tmp_path, pool_gb=0.001))
    model: Any = lm.Model(engine)

    def begin() -> Any:
        cache = model.make_cache()
        model(mx.array(text[:40])[None], cache=cache)
        mx.eval([layer.state for layer in cache])
        return cache

    def go_on() -> list[int]:
        steps = generate_step(mx.array(text[40:]), model, prompt_cache=deepcopy(read), max_tokens=9)
        return [int(token) for token, _ in steps]

    read = elsewhere(begin)

    def directly() -> list[int]:
        state = engine.state()
        for piece in (text[:40], text[40:-1]):  # in the same pieces: the same rounding
            engine.read(piece, state, answer=False)
        # `pick`: from the log-probabilities like mlx-lm, whose rounding makes ties
        likeliest = partial(mx.argmax, axis=-1)
        return list(engine.stream(text[-1:], state, count=9, pick=likeliest))

    engine.ends = set[int]()
    words = elsewhere(directly)
    assert elsewhere(go_on) == words and elsewhere(go_on) == words
    engine.close()
    model.engine = elsewhere(lambda: Engine(tmp_path, pool_gb=0.001))
    assert elsewhere(go_on) == words  # another engine goes on with what was read
    model.engine.close()
