"""Guessing words, on the tiny model of test_engine.py with a tiny drafting layer.

`uv run --group compare pytest` also compares with mlx-vlm, which shares no code with this."""

# pyright: reportMissingImports=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

mx: Any = pytest.importorskip("mlx.core")
np: Any = pytest.importorskip("numpy")

from test_engine import CONFIG, EXPERTS, HIDDEN, WIDE, D, engine, quantized  # noqa: E402, F401

from dotori import draft as drafting  # noqa: E402
from dotori.draft import Draft  # noqa: E402
from dotori.engine import Engine  # noqa: E402


@pytest.fixture
def guessing(engine: Engine, tmp_path: Path) -> Engine:  # noqa: F811
    """With a layer as Qwen published it: norms as what is to be added to 1, and the mixers in
    more pieces than in the model's own files."""
    w = dict[str, Any]()
    for name, value in mx.load(str(tmp_path / "model-1.safetensors")).items():
        if name.startswith("model.layers.3."):
            name = name.replace("model.layers.3.", "layers.0.")
        elif name.startswith("model.hyper_connection."):
            name = name.replace("model.hyper_connection.", "hyper_connection_mixer.")
        else:
            continue
        if "norm.weight" in name:
            value = value - 1
        if ".input_mix_weight_down." in name:
            value, back = value[:64], value[64:]
            if "mixer" not in name:
                w[name.replace("input_mix_weight_down", "block_inject_weight")] = back
        w[name] = value
    mx.random.seed(8)
    parts = ("weight", "scales", "biases")
    for name in ("fc_embedding", "fc_hidden"):
        w |= {f"{name}.{k}": v for k, v in zip(parts, quantized(D, D), strict=True)}
    for name, rows, width in (("gate_up_proj", 2 * HIDDEN, D), ("down_proj", D, HIDDEN)):
        every = [quantized(rows, width) for _ in range(EXPERTS)]
        for k, v in zip(parts, zip(*every, strict=True), strict=True):
            w[f"layers.0.mlp.experts.{name}.{k}"] = mx.stack(v)
    for name, width in (("embedding", D), ("hidden", WIDE)):
        around_1 = (1 + 0.1 * mx.random.normal((width,))).astype(mx.bfloat16)
        w[f"pre_fc_norm_{name}.weight"] = around_1 - 1
    engine.extra = tmp_path / "mtp.safetensors"
    mx.save_safetensors(str(engine.extra), {f"mtp.{k}": v for k, v in w.items()})
    engine.ends = set()
    return engine


def random(count: int, seed: int = 1) -> list[int]:
    return np.random.default_rng(seed).integers(1, 256, count).tolist()


def plainly(engine: Engine, *args: Any, **more: Any) -> list[int]:  # noqa: F811
    """What it says without guesses."""
    extra, draft, engine.extra, engine.draft = engine.extra, engine.draft, None, None
    try:
        return list(engine.stream(*args, **more))
    finally:
        engine.extra, engine.draft = extra, draft


def oracle(words: list[int], right: Callable[[int], bool]) -> Callable[..., list[int]]:
    """Guesses the three next of `words`, those at the places that are not `right` wrongly."""
    said = 0

    def guess(tokens: list[int], hidden: Any) -> list[int]:
        nonlocal said
        assert words[said : said + len(tokens)] == tokens and hidden.shape == (1, len(tokens), WIDE)
        said += len(tokens)
        places = range(said, min(said + 3, len(words)))
        return [words[i] if right(i) else words[i] % 255 + 1 for i in places]

    return guess


@pytest.mark.parametrize("read", [3, 250])
@pytest.mark.parametrize("wrong", [1, 2, 5, 99])
def test_right_or_wrong_guesses_do_not_change_what_is_said(
    guessing: Engine, monkeypatch: pytest.MonkeyPatch, read: int, wrong: int
):
    """Every so many-th guess is wrong. From 3 words the answer crosses the 32 tokens from which
    blocks are chosen."""
    text = random(read)
    seen: list[list[int]] = []

    def not_twice(tokens: Any, logits: Any) -> Any:
        """Depends on what was said before, as a rule against repetition does."""
        seen.append(tokens.tolist())
        logits[:, tokens[-20:]] -= 1
        return logits

    rules = {"processors": [not_twice]}
    words = plainly(guessing, text, count=45, **rules)
    list(guessing.stream(text, count=1))
    assert guessing.draft
    for count in (45, 44, 43, 1):
        guess = oracle(words, lambda i: i % wrong != 0)
        monkeypatch.setattr(guessing.draft, "guess", guess)
        seen.clear()
        said = list(guessing.stream(text, state := guessing.state(), count, **rules))
        assert said == words[:count] and state.n == read + count - 1
        assert all([*text, *words][: len(s)] == s for s in seen if len(s) <= read + 1)
    # it goes on from there, also when nobody wants the rest of a guess
    for stop in (7, 8, 9, 10):
        monkeypatch.setattr(guessing.draft, "guess", oracle(words, lambda i: True))
        with closing(guessing.stream(text, state := guessing.state(), 45, **rules)) as answer:
            assert [next(answer) for _ in range(stop)] == words[:stop]
        assert state.n == read + stop - 1
        assert state.last == [*text, *words][state.n - 2 : state.n]
        for word in words[stop - 1 : stop + 5]:
            out = guessing.read([word], state)
        plain = guessing.state()
        guessing.read_all([*text, *words[: stop + 4]], plain)
        a, b = (
            np.array(x.astype(mx.float32)) for x in (out, guessing.read([words[stop + 4]], plain))
        )
        assert np.abs(a - b).max() < 1e-3 * a.std()


def test_the_last_word_may_come_within_a_guess(guessing: Engine, monkeypatch: pytest.MonkeyPatch):
    text = random(40)
    words = plainly(guessing, text, count=30)
    list(guessing.stream(text, count=1))
    assert guessing.draft
    end = next(i for i, w in enumerate(words) if i > 4 and w not in words[:i])
    for early in range(4):  # another place in the guess each time
        guess = oracle(words, lambda i, early=early: i > early)
        monkeypatch.setattr(guessing.draft, "guess", guess)
        guessing.ends = {words[end]}
        assert list(guessing.stream(text, state := guessing.state(), 30)) == words[:end]
        assert state.n == 40 + end


def test_its_own_guesses_change_nothing_either(guessing: Engine, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(drafting, "SURE", 0)  # else the random layer would never dare
    text = random(60)
    assert list(guessing.stream(text, count=60)) == plainly(guessing, text, count=60)
    assert guessing.draft and guessing.draft.n == 58  # nothing is guessed for the last two


def test_it_forgets_what_it_guessed(guessing: Engine, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(drafting, "SURE", 0)
    list(guessing.stream(random(5), count=1))
    assert guessing.extra and guessing.draft
    fresh = Draft(guessing.extra, guessing.model, guessing.embed)
    text, hidden = random(70, seed=3), mx.random.normal((1, 70, WIDE))
    at = 0
    guessing.draft.start()
    for said in [1, 2, 3, 4] * 7:
        guesses = guessing.draft.guess(text[at : at + said], hidden[:, at : at + said])
        at += said
        fresh.start()
        for i in range(at):  # without a guess in between
            word, sure, h = fresh.read([text[i]], hidden[:, i : i + 1], i)
        assert guesses[0] == word and len(guesses) == 3
    a, b = guessing.draft.held, fresh.held
    assert at == 70 and guessing.draft.mark[1] == b[4] == 17
    assert np.abs(np.array(a[3][:, :17] - b[3][:, :17]).astype(np.float32)).max() < 1e-3


def test_without_the_file_or_when_not_wanted_there_is_none(guessing: Engine, tmp_path: Path):
    assert guessing.draft is None  # not before the first answer
    for wanted in (True, False):
        other = Engine(tmp_path, pool_gb=0.001, draft=wanted)
        assert len(list(other.stream(random(9), count=5))) <= 5
        assert (other.draft is not None) == wanted
        other.close()


def test_mlx_vlm_guesses_the_same(guessing: Engine):
    pytest.importorskip("mlx_vlm")
    from mlx.utils import tree_flatten
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp import Qwen4ExpMTPDraftModel
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import Qwen4ExpMTPConfig

    text_config = CONFIG | {
        "model_type": "qwen4_moe_text",
        "indexer_kv_heads": 1,
        "shared_expert_intermediate_size": HIDDEN,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000,
            "partial_rotary_factor": 0.5,
            "mrope_section": [6, 5, 5],
            "mrope_interleaved": True,
        },
    }
    other: Any = Qwen4ExpMTPDraftModel(Qwen4ExpMTPConfig.from_dict({"text_config": text_config}))
    assert guessing.extra
    packed, weights = mx.load(str(guessing.extra)), dict[str, Any]()
    for name, value in packed.items():
        stem, _, kind = name.rpartition(".")
        if f"{stem}.scales" not in packed:
            weights[name] = value.astype(mx.float32)
        elif kind == "weight":
            parts = (packed[f"{stem}.{k}"].astype(mx.float32) for k in ("scales", "biases"))
            weights[name] = mx.dequantize(value, *parts, group_size=64, bits=4)
    weights = other.sanitize(weights)
    assert {name for name, _ in tree_flatten(other.parameters())} == set(weights)
    other.load_weights(list(weights.items()))

    guessing.model.kv_bits = 16  # as there
    mine = Draft(guessing.extra, guessing.model, guessing.embed)
    text, hidden = random(70, seed=4), mx.random.normal((1, 70, WIDE))
    cache = other.make_cache()
    for i, token in enumerate(text):
        here = hidden[:, i : i + 1]
        x = guessing.embed.start(np.array([[token]]))()
        other._next_position = i
        _, want = other._forward_hidden(x.reshape(1, 1, D), here, mx.array([[token]]), cache)
        got = mine.read([token], here, i)[2]
        assert np.abs(np.array(got - want)).max() < 1e-3 * np.array(want).std(), i


def test_better_matrices_take_the_place_of_those_in_the_folder(
    guessing: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The same as if they stood in the folder; that stays as it is."""
    names = [
        "model.embed_tokens",
        "lm_head",
        "model.layers.0.mlp.shared_expert.up_proj",
        "model.layers.3.self_attn.q_proj",
        "mtp.fc_hidden",
    ]
    files = {
        n: dict(mx.load(str(tmp_path / n))) for n in ("model-1.safetensors", "mtp.safetensors")
    }
    better = dict[str, Any]()
    for name in names:
        old = files["mtp.safetensors" if name.startswith("mtp.") else "model-1.safetensors"]
        (rows, _), width = old[f"{name}.weight"].shape, 8 * old[f"{name}.weight"].shape[1]
        parts = zip(("weight", "scales", "biases"), quantized(rows, width), strict=True)
        better |= {f"{name}.{kind}": part for kind, part in parts}
    mx.save_safetensors(str(tmp_path / "better.safetensors"), better)
    whole = tmp_path / "whole"
    whole.mkdir()
    for name in ("config.json", "experts.bin"):
        (whole / name).symlink_to(tmp_path / name)
    for name, old in files.items():
        mx.save_safetensors(str(whole / name), {k: better.get(k, v) for k, v in old.items()})

    monkeypatch.setattr(drafting, "SURE", 0)
    text, said, guesses = random(60), [], []
    size = guessing.pool.slots * guessing.pool.bytes / 1e9
    for folder, matrices in (
        (whole, None),
        (tmp_path, tmp_path / "better.safetensors"),
        (tmp_path, None),
    ):
        with closing(Engine(folder, size, matrices=matrices)) as made:
            said.append(np.array(made.read(text, made.state()).astype(mx.float32)))
            made.ends = set()
            list(made.stream(text, count=5))
            assert made.draft
            made.draft.start()
            hidden = mx.ones((1, 1, WIDE), mx.bfloat16)
            guesses.append(np.array(made.draft.read([5], hidden, 0)[2].astype(mx.float32)))
    assert (said[0] == said[1]).all() and (guesses[0] == guesses[1]).all()
    assert (said[0] != said[2]).any() and (guesses[0] != guesses[2]).any()

    for wrong in (
        {"lm_hat.weight": better["lm_head.weight"]},
        {"lm_head.weight": mx.zeros((2, 2))},
    ):
        mx.save_safetensors(str(tmp_path / "wrong.safetensors"), wrong)
        with pytest.raises(ValueError, match="not for this model: see lm_h"):
            Engine(tmp_path, size, matrices=tmp_path / "wrong.safetensors")
