"""The kernels that choose the blocks a question reads, against a sort on the CPU.

After a change in them run it for longer, and with Metal's own checks, which see what is written
outside of a buffer:
    DOTORI_SECONDS=20 uv run pytest tests/test_blocks.py
    MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 uv run pytest -s ..."""

# See test_engine.py.
# pyright: reportMissingImports=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import os
import time
from typing import Any

import pytest

mx: Any = pytest.importorskip("mlx.core")
np: Any = pytest.importorskip("numpy")
if not mx.metal.is_available():
    pytest.skip("needs a GPU that MLX can use", allow_module_level=True)

from dotori import blocks  # noqa: E402

HEADS, D, R, MANY = 4, 128, 4, 512
SECONDS = float(os.environ.get("DOTORI_SECONDS", "1"))


def best(x: Any, first: int) -> Any:
    """What `pick` must say about the scores x, by a sort that keeps the order of equal ones."""
    want = np.full((len(x), MANY + 1), x.shape[1] + 1)
    for i, row in enumerate(x):
        want[i, MANY] = (first + i + 1) // R
        found = np.sort(np.argsort(-row[: want[i, MANY]], kind="stable")[:MANY])
        want[i, : len(found)] = found
    return want


@pytest.mark.parametrize("B", [512, 600, 5003, 16384, 31743])
def test_the_highest_scores_are_picked(B: int):
    rng = np.random.default_rng(B)
    x = rng.normal(size=(8, B)).astype(np.float32)
    tiny = 100 + np.float32(7.6e-6) * rng.integers(0, 50, x.shape).astype(np.float32)
    one = x.copy()
    one[:, 7] = 1e30
    rows = [x, np.round(x), np.maximum(x - 2, 0), np.ones_like(x), tiny, one, np.sort(x), -x * x]
    for scores in rows:
        for first in (100, B * R // 2, B * R - 4):  # the first has fewer blocks than it may read
            said = np.array(blocks.pick(mx.array(scores), first, MANY, R))
            assert (said == best(scores, first)).all()


def test_an_infinite_score_harms_no_other_question():
    x = np.random.default_rng(0).normal(size=(8, 4096)).astype(np.float32)
    want = np.array(blocks.pick(mx.array(x), 20000, MANY, R))
    x[3, 5] = np.inf
    said = np.array(blocks.pick(mx.array(x), 20000, MANY, R))
    assert np.flatnonzero((said != want).any(axis=1)).tolist() in ([], [3])


@pytest.mark.parametrize("nax", [False, True])
def test_any_number_of_questions_gets_its_best_blocks(monkeypatch: pytest.MonkeyPatch, nax: bool):
    if nax and not blocks.NAX:
        pytest.skip("needs an M5")
    monkeypatch.setattr(blocks, "NAX", nax)
    mx.random.seed(3)
    B, first = 5003, 4 * 5003 - 2048
    keys = mx.random.normal((B, D), dtype=mx.bfloat16)
    asked = mx.random.normal((HEADS, 2048, D), dtype=mx.bfloat16)
    exact = np.maximum(
        np.array(asked.astype(mx.float32)).astype(float) @ np.array(keys.astype(mx.float32)).T, 0
    ).sum(axis=0)
    for Q in (1, 4, 5, 31, 32, 33, 511, 512, 513, 520, 543, 544, 1030, 2048):
        # where SCORE once wrote in front of its output; the chosen blocks were right all the same
        around = [mx.full((n,), 7.0) for n in (512, 5000, 65536, 300000) for _ in range(6)]
        mx.eval(around)
        said = np.array(blocks.choose(asked[:, :Q], keys, first, MANY, R))
        assert all(mx.all(a == 7).item() for a in around)
        for i, row in enumerate(said):
            past = (first + i + 1) // R
            assert row[MANY] == past and (np.diff(row[:MANY].astype(int)) > 0).all()
            left = np.delete(exact[i, :past], row[:MANY])
            assert exact[i, row[:MANY]].min() > left.max() - 1e-5 * left.max()


@pytest.mark.parametrize("B", [2048, 4096])
def test_the_same_scores_give_the_same_blocks_each_time(B: int):
    """A race between the threads was wrong once in some thousand questions with so many blocks, and
    was not seen at all with 16,384."""
    x, first = np.random.default_rng(1).normal(size=(2048, B)).astype(np.float32), B * R - 2048
    scores, want = mx.array(x), mx.array(best(x, first).astype(np.uint32))
    end, wrong = time.monotonic() + SECONDS, 0
    while time.monotonic() < end:
        wrong += mx.any(blocks.pick(scores, first, MANY, R) != want, axis=1).sum().item()
    assert wrong == 0
