"""Qwen4 with its experts on the SSD, on a tiny model with random weights.

MLX runs only on Apple Silicon, so CI on Linux skips this file.

A text read at once must give the same as the same text read token by token. The two ways share
little: other places for the experts (desk or pool), other attention (mask or gathered rows),
compiled or not, guesses or read-ahead."""

# On Linux, where CI checks the types too, MLX and numpy are not installed.
# pyright: reportMissingImports=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import gc
import json
import os
import struct
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import closing
from copy import deepcopy
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

os.environ["MLX_ENABLE_TF32"] = "0"  # else an M5 rounds float32 products to 10 bits
mx: Any = pytest.importorskip("mlx.core")
np: Any = pytest.importorskip("numpy")
if not mx.metal.is_available():
    pytest.skip("needs a GPU that MLX can use", allow_module_level=True)

from dotori import blocks  # noqa: E402
from dotori import engine as qwen4_engine  # noqa: E402
from dotori import model as qwen4_model  # noqa: E402
from dotori import pack as qwen4_pack  # noqa: E402

D, HIDDEN, EXPERTS, LAYERS, STREAMS = 128, 64, 16, 8, 2
WIDE = STREAMS * D
CONFIG: dict[str, Any] = {
    "hidden_size": D,
    "moe_intermediate_size": HIDDEN,
    "num_experts": EXPERTS,
    "num_experts_per_tok": 2,
    "num_hidden_layers": LAYERS,
    "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2,
    "ple_layer_ids": [2],
    "hc_count": STREAMS,
    "hc_lowrank": 64,
    "linear_key_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "output_gate_type": "sigmoid",
    "linear_num_key_heads": 1,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 32,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 64,
    "indexer_n_heads": 5,
    "indexer_head_dim": 64,
    "indexer_compress_ratio": 4,
    "indexer_budget": 32,
    "partial_rotary_factor": 0.5,
    "rope_parameters": {"rope_theta": 10000},
    "eos_token_id": 0,
    "vocab_size": 256,
    "ngram_size": 3,
    "heads_per_ngram": 2,
}


def quantized(rows: int, width: int) -> list[Any]:
    values = (mx.random.normal((rows, width)) * width**-0.5).astype(mx.bfloat16)
    return mx.quantize(values, group_size=64, bits=4)


def tiny(folder: Path) -> None:
    """A checkpoint as pack.py leaves it."""
    mx.random.seed(5)
    w: dict[str, Any] = {}

    def table(name: str, rows: int, width: int) -> None:
        for kind, part in zip(("weight", "scales", "biases"), quantized(rows, width), strict=True):
            w[f"{name}.{kind}"] = part

    def vector(name: str, *shape: int, scale: float = 0.1, at: float = 1.0) -> None:
        w[f"{name}"] = (at + scale * mx.random.normal(shape)).astype(mx.bfloat16)

    def mixer(name: str) -> None:
        vector(f"{name}.hc_norm.weight", WIDE)
        table(f"{name}.input_mix_weight_down", 64 + STREAMS, WIDE)
        table(f"{name}.input_mix_weight_up", WIDE, 64)

    def attention(at: str) -> None:
        for name, rows in (("q_proj", 256), ("k_proj", 64), ("v_proj", 64)):
            table(f"{at}.{name}", rows, D)
        table(f"{at}.indexer.index_qk_proj", 384, D)
        table(f"{at}.o_proj", D, 128)
        for name in ("q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm"):
            vector(f"{at}.{name}.weight", 64)

    def recurrent(at: str) -> None:
        for name, rows in (("qkv", 384), ("z", 128), ("b", 4), ("a", 4)):
            table(f"{at}.in_proj_{name}", rows, D)
        table(f"{at}.out_proj", D, 128)
        vector(f"{at}.conv1d.weight", 384, 4, 1, at=0.3)
        vector(f"{at}.A_log", 4, at=0)
        vector(f"{at}.dt_bias", 4, at=-3)
        vector(f"{at}.norm.weight", 32)

    table("model.embed_tokens", 256, D)
    table("lm_head", 256, D)
    mixer("model.hyper_connection")
    for i, kind in enumerate(CONFIG["layer_types"]):
        at = f"model.layers.{i}"
        mixer(f"{at}.attn_hyper_connection")
        mixer(f"{at}.mlp_hyper_connection")
        if kind == "full_attention":
            attention(f"{at}.self_attn")
        else:
            recurrent(f"{at}.linear_attn")
        vector(f"{at}.mlp.gate.weight", EXPERTS, D, scale=1, at=0)
        table(f"{at}.mlp.shared_expert.gate_proj", HIDDEN, D)
        table(f"{at}.mlp.shared_expert.up_proj", HIDDEN, D)
        table(f"{at}.mlp.shared_expert.down_proj", D, HIDDEN)
        table(f"{at}.mlp.shared_expert_gate", 1, D)
    groups = "model.layers.1.ple"
    for h in range(4):
        table(f"{groups}.ple_embedding.ngram_embedding.{h}", 97 + 2 * h, 64)
    table(f"{groups}.key_proj", WIDE, 256)
    table(f"{groups}.value_proj", D, 256)
    for name in ("norm_key", "norm_query", "norm_conv"):
        vector(f"{groups}.{name}.weight", WIDE)
    vector(f"{groups}.conv1d.weight", WIDE, 4, 1, at=0.3)
    mx.save_safetensors(str(folder / "model-1.safetensors"), w)
    (folder / "config.json").write_text(json.dumps({"text_config": CONFIG}))
    with (folder / "experts.bin").open("wb") as f:
        for _ in range(LAYERS * EXPERTS):
            for shape in ((HIDDEN, D), (HIDDEN, D), (D, HIDDEN)):
                for part in quantized(*shape):
                    f.write(np.array(part.view(mx.uint8)).tobytes())


@pytest.fixture(params=[8, 16])
def engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[qwen4_engine.Engine]:
    tiny(tmp_path)
    monkeypatch.setattr(qwen4_engine, "AHEAD", 128)
    monkeypatch.setattr(blocks, "STEP", 40)
    expert = 3 * (HIDDEN * D // 2 + 4 * HIDDEN * D // 64)
    # Of 128 experts 70 fit, so they come and go.
    made = qwen4_engine.Engine(tmp_path, pool_gb=70 * expert / 1e9, step=150, kv_bits=request.param)
    for table in (made.embed, made.words):
        # float32 from here on: no rounding for a mistake to hide behind
        def start(rows: Any, begin: Callable[[Any], Any] = table.start) -> Callable[[], Any]:
            finish = begin(rows)
            return lambda: finish().astype(mx.float32)

        monkeypatch.setattr(table, "start", start)
    yield made
    made.close()


def test_reading_at_once_or_one_by_one_and_guessing_or_not_say_the_same(
    engine: qwen4_engine.Engine, monkeypatch: pytest.MonkeyPatch
):
    text = np.random.default_rng(1).integers(1, 256, 330).tolist()
    whole, single = engine.state(), engine.state()
    # two desks, attention over a choice of blocks, and the pool
    for piece in (text[:150], text[150:300], text[300:329]):
        engine.read(piece, whole, answer=False)
    for token in text[:329]:
        engine.read([token], single, answer=False)
    answers: list[Any] = [engine.read(text[329:], state) for state in (whole, single)]
    a, b = (np.array(answer.astype(mx.float32)) for answer in answers)
    assert np.abs(a - b).max() < 1e-3 * a.std()
    assert engine.spent["missing"] > LAYERS * EXPERTS  # some had to leave and come back

    words = list(engine.stream(text, count=20))
    engine.guess = False
    assert list(engine.stream(text, count=20)) == words

    seen: list[list[int]] = []

    def not_the_first(tokens: mx.array, logits: mx.array) -> mx.array:
        seen.append(tokens.tolist())
        logits[:, words[0]] = -mx.inf
        return logits

    others = list(engine.stream(text, count=3, processors=[not_the_first]))
    assert words[0] not in others
    assert seen == [text, text + others[:1], text + others[:2]]

    monkeypatch.setattr(qwen4_engine, "plugged_in", lambda: False)
    assert list(engine.stream(text, count=20)) == words
    assert engine.keeper and not engine.keeper.on.is_set()

    state = engine.state()
    assert len(list(engine.stream(text[:200], state, count=1))) == 1
    assert state.n == 200


@pytest.mark.parametrize("read", [20, 61, 250, 1500])
def test_after_an_answer_a_text_goes_on_as_if_there_had_been_none(
    engine: qwen4_engine.Engine, read: int
):
    """The answer writes behind the keys and values of the text. Below 32 tokens it is the first to
    choose blocks; 61 ends within a block; from 250 the answer needs more room."""
    engine.ends = set()
    text = np.random.default_rng(2).integers(1, 256, read + 40).tolist()
    engine.read(text[:read], state := engine.state(), answer=False)
    plain = deepcopy(state)
    wanted = list(engine.stream(text[read : read + 1], deepcopy(state), count=30))

    with state.lend() as lent:
        assert list(engine.stream(text[read : read + 1], lent, count=30)) == wanted
    assert lent.n == read + 30 and state.n == read
    # one that is stopped, and one that fails
    with state.lend() as lent, closing(engine.stream(text[:1], lent, count=30)) as words:
        assert len([next(words) for _ in range(9)]) == 9
    with pytest.raises(OSError), state.lend() as lent:
        engine.read(text[:7], lent, answer=False)
        raise OSError

    engine.read(text[read:-1], state, answer=False)
    engine.read(text[read:-1], plain, answer=False)
    a, b = (np.array(engine.read(text[-1:], s).astype(mx.float32)) for s in (state, plain))
    assert (a == b).all()


@pytest.mark.parametrize("read", [3, 29, 61, 255])
def test_the_last_few_tokens_can_be_taken_back(engine: qwen4_engine.Engine, read: int):
    """29: the few cross the 32 tokens from which blocks are chosen; 61 and 255 fill a block."""
    text = np.random.default_rng(7).integers(1, 256, read + 9).tolist()

    def say(state: Any) -> Any:
        return np.array(engine.read(text[-1:], state).astype(mx.float32))

    for few in (2, 3, 4):
        for back in range(few):
            engine.read(text[:read], state := engine.state(), answer=False)
            plain = deepcopy(state)
            kept = few - back
            wrong = [9] * back
            engine.read([*text[read : read + kept], *wrong], state, answer=False)
            state.undo(back)
            assert (state.n, state.at) == (read + kept, read + kept)
            for token in text[read : read + kept]:
                engine.read([token], plain, answer=False)
            assert state.last == plain.last
            for s in (state, plain):
                engine.read(text[read + kept : read + 8], s, answer=False)
            a, b = say(state), say(plain)
            assert np.abs(a - b).max() < 1e-3 * a.std()


def test_a_long_text_is_read_ahead_and_says_the_same(engine: qwen4_engine.Engine):
    text = np.random.default_rng(6).integers(1, 256, 500).tolist()
    started: list[int] = []
    start = engine.words.start

    def count(rows: Any) -> Any:
        started.append(len(rows))
        return start(rows)

    engine.words.start = count  # type: ignore[method-assign]
    engine.read_all(text[:-1], ahead := engine.state())
    assert started == [150, 150, 150, 49]  # each once
    alone = engine.state()
    for i in range(0, 499, 150):
        engine.read(text[i : min(i + 150, 499)], alone, answer=False)
    # another text than the one that was announced
    engine.read(text[:150], other := engine.state(), answer=False, coming=text[150:300])
    engine.read(text[200:350], other, answer=False)
    engine.read(text[:150], plain := engine.state(), answer=False)
    engine.read(text[200:350], plain, answer=False)
    for a, b in ((ahead, alone), (other, plain)):
        one, two = (np.array(engine.read(text[-1:], s).astype(mx.float32)) for s in (a, b))
        assert (one == two).all()
    engine.read_all(text, stopped := engine.state(), lambda: stopped.n >= 300)
    assert stopped.n == 300


def remembered(state: Any) -> int:
    """Bytes of the keys and values."""
    return sum(a.nbytes for s in state.layers.values() if len(s) > 2 for x in s[:2] for a in x)


@pytest.mark.parametrize("bits", [16, 8, 4])
def test_a_long_text_in_pieces_does_not_change_a_bit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bits: int
):
    tiny(tmp_path)
    engine = qwen4_engine.Engine(tmp_path, pool_gb=0.001, kv_bits=bits)
    text = np.random.default_rng(4).integers(1, 256, 4300).tolist()

    def say() -> Any:
        state = engine.state()
        # blocks are chosen by 512 questions at a time, the last time by more; then by all
        cuts = (0, 2048, 3641, 4282, 4299, 4300)
        return [
            np.array(engine.read(text[a:b], state).astype(mx.float32)) for a, b in pairwise(cuts)
        ]

    pieces = say()
    monkeypatch.setattr(blocks, "STEP", 1 << 20)
    assert all((a == b).all() for a, b in zip(pieces, say(), strict=True))
    engine.close()


@pytest.mark.parametrize("bits", [16, 8, 4])
@pytest.mark.parametrize("S", [300, 4, 3, 1])  # up to FEW are read by other kernels
def test_each_question_of_a_long_text_reads_just_its_own_blocks(bits: int, S: int):
    """Against the same in float32 with a mask, in the shapes of the real model."""
    m, n = object.__new__(qwen4_engine.Qwen4), 700
    m.kv_bits, m.heads, m.kv, m.hd, m.block, m.budget = bits, 16, 2, 256, 4, 256
    mx.random.seed(S)  # rarely two blocks fit equally well, and either is right
    m.ih, m.id, m.rope = 4, 128, {"dims": 64, "traditional": False, "base": 1e7}

    def some(*shape: int) -> Any:
        return mx.random.normal(shape, dtype=mx.bfloat16)

    s, L = [None, None, None, None, 0, None], {"back": [None] * 4 + [mx.ones(128, mx.bfloat16)]}
    for at, count in ((0, n), (n, S)):  # the first questions have fewer blocks than they may read
        q, k, v = some(1, 16, count, 256), some(1, 2, count, 256), some(1, 2, count, 256)
        # above 0, or many blocks would fit equally badly, and any of them would be right
        iq, ik = mx.abs(some(1, 4, count, 128)), mx.abs(some(1, count, 128))
        said = m.recall(L, s, at, q, k, v, iq, ik).astype(mx.float32)
        end, blocks = at + count, (at + count) // 4
        fit = mx.maximum(iq.astype(mx.float32) @ s[3][:, None, :blocks].astype(mx.float32).mT, 0)
        order, there = np.array(fit.sum(axis=1)[0]), np.zeros((count, end), bool)
        for i in range(count):
            past = (at + i + 1) // 4
            for b in [*np.argsort(-order[i, :past])[:64], past]:
                there[i, b * 4 : min(b * 4 + 4, at + i + 1)] = True
        k, v = (mx.repeat(m.kept(x, slice(end)).astype(mx.float32), 8, axis=1) for x in s[:2])
        score = q.astype(mx.float32) @ k.mT / 16
        want = mx.softmax(mx.where(mx.array(there), score, -mx.inf), axis=-1) @ v
        assert mx.abs(said - want).max() < 0.01 * mx.abs(want).max()
        assert mx.abs(said - want).mean() < 0.005 * mx.abs(want).mean()


@pytest.mark.parametrize("bits", [16, 8, 4])
def test_few_questions_get_the_same_answer_each_time(bits: int):
    """A race between threads would show only once in a while: see tests/test_blocks.py."""
    mx.random.seed(5)
    d, n, S, M = 256, 2100, 3, 513
    m = object.__new__(qwen4_engine.Qwen4)
    m.kv_bits = bits
    k, v = (m.keep(None, 0, mx.random.normal((1, 2, n, d), dtype=mx.bfloat16)) for _ in range(2))
    q = mx.random.normal((1, 16, S, d), dtype=mx.bfloat16)
    best = mx.broadcast_to(mx.arange(M, dtype=mx.uint32), (S, M))
    want = qwen4_model.read_few(q, k, v, best, n - S, bits)
    assert mx.isfinite(want).all()
    end, wrong = time.monotonic() + float(os.environ.get("DOTORI_SECONDS", "1")), 0
    while time.monotonic() < end:
        wrong += mx.any(qwen4_model.read_few(q, k, v, best, n - S, bits) != want).item()
    assert wrong == 0


def test_adding_up_the_experts_answers_rounds_as_mlx_does(engine: qwen4_engine.Engine):
    S, top, d = 300, 8, 512
    rows = np.random.default_rng(6).permutation(S * top).astype(np.uint32)
    x = mx.random.normal((S * top, 1, d), dtype=mx.bfloat16)
    share = mx.softmax(mx.random.normal((1, S, top)), axis=-1)
    apart = x[mx.array(rows)].reshape(1, S, top, d) * share[..., None]
    want = apart.sum(axis=-2).astype(x.dtype)
    assert (engine.model.weigh(x, mx.array(rows), share) == want).all()


def test_a_long_text_does_not_read_again_what_the_pool_kept(
    engine: qwen4_engine.Engine, monkeypatch: pytest.MonkeyPatch
):
    pool, reads, real = engine.pool, [0], os.preadv

    def count(*a: Any) -> int:
        reads[0] += 1
        return real(*a)

    monkeypatch.setattr(os, "preadv", count)
    text = np.random.default_rng(7).integers(1, 256, 150 * 6).tolist()
    each = (pool.slots - 2 * pool.experts) // pool.layers
    assert each
    state = engine.state()
    for i in range(0, len(text), 150):
        engine.read(text[i : i + 150], state, answer=False)
        kept = [layer for layer, _ in pool.where]
        assert all(kept.count(layer) == each for layer in range(pool.layers))
    before = [*pool.where]
    reads[0] = 0
    engine.read(text[:150], state, answer=False)
    assert reads[0] <= pool.layers * pool.experts - len(before)


def test_with_half_the_bits_a_text_takes_about_half_the_memory(engine: qwen4_engine.Engine):
    text = np.random.default_rng(5).integers(1, 256, 1024).tolist()
    said: list[Any] = []
    bytes_: list[int] = []
    for engine.model.kv_bits in (16, 8, 4):
        state = engine.state()
        for i in range(0, 1023, 150):
            engine.read(text[i : min(i + 150, 1023)], state, answer=False)
        said.append(np.array(engine.read(text[-1:], state).astype(mx.float32)).ravel())
        bytes_.append(remembered(state))
    assert bytes_[1] < 0.6 * bytes_[0] and bytes_[2] < 0.6 * bytes_[1]
    exact, eight, four = said
    assert 0.999 < np.corrcoef(exact, eight)[0, 1] < 1
    assert 0.98 < np.corrcoef(exact, four)[0, 1] < 1


def test_an_answer_needs_no_second_copy_of_a_long_text(engine: qwen4_engine.Engine):
    engine.ends = set()
    text = np.random.default_rng(3).integers(1, 256, 6140).tolist()
    state = engine.state()
    for i in range(0, 6140, 150):
        engine.read(text[i : i + 150], state, answer=False)
    held = remembered(state)
    copied = sum(a.nbytes for s in state.layers.values() if len(s) == 2 for a in s)
    for _ in range(2):  # there is room up to 6144; the second answer finds that of the first
        before = mx.get_active_memory()
        with state.lend() as lent:
            assert len(list(engine.stream(text[:1], lent, count=9))) == 9
            assert mx.get_active_memory() - before < copied + held / 4
        del lent
    copy = deepcopy(state)  # what this would notice
    assert len(list(engine.stream(text[:1], copy, count=9))) == 9
    assert mx.get_active_memory() - before > copied + held / 2


def test_a_closed_engine_gives_its_threads_and_its_memory_back(tmp_path: Path):
    tiny(tmp_path)
    mx.clear_cache()
    threads, memory, limit = threading.active_count(), mx.get_active_memory(), mx.set_cache_limit(9)
    engine = qwen4_engine.Engine(tmp_path, pool_gb=0.001)
    assert len(list(engine.stream(list(range(1, 40)), count=5))) == 5
    pool = engine.pool.slots * engine.pool.bytes
    assert mx.get_active_memory() > memory + pool

    engine.close()
    assert threading.active_count() == threads
    assert mx.set_cache_limit(limit) == 9
    del engine
    gc.collect()
    assert mx.get_active_memory() < memory + pool / 10


def test_packing_keeps_every_byte_and_gives_the_space_back(tmp_path: Path):
    layers, experts = 2, 256
    kinds = {
        "weight": ("U32", (16, 32), np.uint32),
        "scales": ("BF16", (16, 512), np.uint16),
        "biases": ("BF16", (16, 512), np.uint16),
    }
    random, blob = np.random.default_rng(0), b""
    header: dict[str, Any] = {}
    data: dict[tuple[int, str], Any] = {}
    for layer in range(layers):
        for part in qwen4_pack.PARTS:
            dtype, shape, kind = kinds[part.split(".")[1]]
            data[layer, part] = random.integers(0, 60000, (experts, *shape)).astype(kind)
            raw = data[layer, part].tobytes()
            header[f"model.layers.{layer}.mlp.switch_mlp.{part}"] = {
                "dtype": dtype,
                "shape": [experts, *shape],
                "data_offsets": [len(blob), len(blob) + len(raw)],
            }
            blob += raw
    rest = bytes(range(36))
    header["body"] = {
        "dtype": "U32",
        "shape": [9],
        "data_offsets": [len(blob), len(blob) + len(rest)],
    }
    text = json.dumps(header).encode()
    original = tmp_path / "model-1.safetensors"
    original.write_bytes(struct.pack("<Q", len(text)) + text + blob + rest)
    blocks = original.stat().st_blocks

    qwen4_pack.pack(tmp_path)

    want = b"".join(
        data[layer, part][e].tobytes()
        for layer in range(layers)
        for e in range(experts)
        for part in qwen4_pack.PARTS
    )
    assert (tmp_path / "experts.bin").read_bytes() == want
    assert original.read_bytes()[-len(rest) :] == rest
    assert original.stat().st_blocks < blocks / 10

    with pytest.raises(SystemExit):  # the original no longer has the bytes
        qwen4_pack.pack(tmp_path)
    assert (tmp_path / "experts.bin").read_bytes() == want


def test_only_clear_guesses_are_read_ahead(engine: qwen4_engine.Engine):
    """2 of 16 experts are chosen; what counts is how far ahead of the third they are."""
    scores = np.zeros((1, 3, EXPERTS), np.float32)
    scores[0, 0, [3, 5]] = 1, 2  # both clear
    scores[0, 1, [7, 9, 11]] = 1, 0.95, 0.94  # the third is close: neither
    scores[0, 2, [3, 13, 1]] = 2, 1, 0.95  # one clear, one close to the third
    engine.expect(4, mx.array(scores))
    engine.pool.wait_all()
    assert {e for layer, e in engine.pool.where if layer == 4} == {3, 5}
