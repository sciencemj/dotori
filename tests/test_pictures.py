"""Pictures, on the tiny model of test_engine.py with a tiny part that sees.

`uv run --group compare pytest` also compares with mlx-vlm, which shares no code with this."""

import io
import subprocess
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

mx: Any = pytest.importorskip("mlx.core")
np: Any = pytest.importorskip("numpy")
Image: Any = pytest.importorskip("PIL.Image")

from test_engine import CONFIG, EXPERTS, HIDDEN, LAYERS, D, engine  # noqa: E402, F401

from dotori import lm, pictures  # noqa: E402
from dotori.cli import Chat  # noqa: E402
from dotori.engine import Engine  # noqa: E402
from dotori.pictures import Picture, Spot, place, positions, see  # noqa: E402

MARK, START = 255, 253
SIGHT: dict[str, Any] = {
    "model_type": "qwen4_moe_vision",
    "depth": 2,
    "hidden_size": 144,
    "num_heads": 2,
    "intermediate_size": 96,
    "out_hidden_size": D,
    "in_channels": 3,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "num_position_embeddings": 144,
    "deepstack_visual_indexes": [],
}


def photo(width: int, height: int, seed: int = 0) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "PNG")
    return out.getvalue()


def eyes(folder: Path) -> None:
    """The part of the checkpoint that sees."""
    mx.random.seed(6)
    d, wide, w = SIGHT["hidden_size"], 4 * SIGHT["hidden_size"], dict[str, Any]()

    def random(name: str, *shape: int, scale: float = 0.1, at: float = 0) -> None:
        w[f"model.visual.{name}"] = (at + scale * mx.random.normal(shape)).astype(mx.bfloat16)

    def linear(name: str, rows: int, width: int) -> None:
        random(f"{name}.weight", rows, width, scale=width**-0.5)
        random(f"{name}.bias", rows)

    random("patch_embed.proj.weight", d, 3, 2, 16, 16, scale=0.03)
    random("patch_embed.proj.bias", d)
    random("pos_embed.weight", 144, d)
    for i in range(SIGHT["depth"]):
        linear(f"blocks.{i}.attn.qkv", 3 * d, d)
        linear(f"blocks.{i}.attn.proj", d, d)
        linear(f"blocks.{i}.mlp.linear_fc1", 96, d)
        linear(f"blocks.{i}.mlp.linear_fc2", d, 96)
        for name in ("norm1", "norm2"):
            random(f"blocks.{i}.{name}.weight", d, at=1)
            random(f"blocks.{i}.{name}.bias", d)
    random("merger.norm.weight", d, at=1)
    random("merger.norm.bias", d)
    linear("merger.linear_fc1", wide, wide)
    linear("merger.linear_fc2", D, wide)
    mx.save_safetensors(str(folder / "vision.safetensors"), w)


@pytest.fixture
def seeing(engine: Engine, tmp_path: Path) -> Iterator[Engine]:  # noqa: F811
    eyes(tmp_path)
    engine.sight, engine.picture_id = (tmp_path / "vision.safetensors", SIGHT), MARK
    yield engine


def prompt() -> list[int | Spot]:
    """Words, a picture, words, two pictures, and words. With these words no two blocks tie for the
    last place among those that are read: which of them wins would be chance."""
    words = np.random.default_rng(4).integers(1, 250, 100).tolist()
    ids = [*words[:21], START, MARK, *words[21:50], START, MARK, START, MARK, *words[50:]]
    three = [
        Picture.open(photo(*size, seed))
        for seed, size in enumerate([(320, 256), (256, 288), (416, 256)])
    ]
    return place(ids, three, MARK)


def test_pictures_read_at_once_or_one_by_one_say_the_same(seeing: Engine):
    ids = prompt()
    whole, single = seeing.state(), seeing.state()
    # cut within the first and the last picture; from 32 tokens on it reads only some blocks
    for piece in (ids[:50], ids[50:250], ids[250:-1]):
        seeing.read(piece, whole, answer=False)
    for token in ids[:-1]:
        seeing.read([token], single, answer=False)
    a, b = (
        np.array(seeing.read(ids[-1:], deepcopy(s)).astype(mx.float32)) for s in (whole, single)
    )
    assert np.abs(a - b).max() < 1e-3 * a.std()
    assert whole.at == 102 + 10 + 9 + 13 and whole.n == len(ids) - 1
    assert not seeing.seen

    another = Picture.open(photo(320, 256, 9))  # as large as the first
    ids = [Spot(another, t.at) if isinstance(t, Spot) and len(t.picture) == 80 else t for t in ids]
    seeing.read(ids[:-1], other := seeing.state(), answer=False)
    c = np.array(seeing.read(ids[-1:], other).astype(mx.float32))
    assert np.abs(a - c).max() > 0.1 * a.std()


def test_the_places_of_a_picture():
    picture = Picture.open(photo(320, 256))
    ids = place([7, MARK, 8, 9], [picture], MARK)
    assert (picture.rows, picture.columns, len(picture), len(ids)) == (8, 10, 80, 83)
    where, after = positions(ids, 5)
    assert after == 5 + 1 + 10 + 2
    assert where[:, [0, 1, 2, 11, 80, 81, 82]].T.tolist() == [
        [5, 5, 5], [6, 6, 6], [6, 6, 7], [6, 7, 6], [6, 13, 15], [16, 16, 16], [17, 17, 17],
    ]  # fmt: skip
    first, middle = positions(ids[:30], 5)  # cut in two
    assert np.array_equal(np.concatenate([first, positions(ids[30:], middle)[0]], axis=1), where)
    with pytest.raises(ValueError, match="mark"):
        place([MARK, 1, MARK], [picture], MARK)


def test_files_of_pictures():
    def opened(image: Any, kind: str = "PNG", **more: Any) -> Picture:
        out = io.BytesIO()
        image.save(out, kind, **more)
        return Picture.open(out.getvalue())

    a, b = Picture.open(photo(320, 256, 1)), Picture.open(photo(320, 256, 2))
    assert a == Picture.open(photo(320, 256, 1)) and a != b
    assert opened(Image.new("RGB", (4000, 3000))).pixels.shape == (1248, 1664, 3)
    assert opened(Image.new("L", (10, 10))).pixels.shape == (256, 256, 3)
    assert opened(Image.new("RGBA", (300, 300), (0, 0, 0, 0))).pixels.min() == 255  # clear: white
    turned = Image.new("RGB", (640, 320)).getexif()
    turned[0x0112] = 6
    assert opened(Image.new("RGB", (640, 320)), "JPEG", exif=turned).pixels.shape == (640, 320, 3)
    for wrong in (b"", b"GIF89a", photo(300, 300)[:900], b"<svg/>"):
        with pytest.raises(ValueError, match="can be read"):
            Picture.open(wrong)
    with pytest.raises(ValueError, match="as long"):
        opened(Image.new("RGB", (3000, 10)))
    with pytest.raises(ValueError, match="million"):
        opened(Image.new("1", (10000, 5001)))


@pytest.mark.skipif(not Path("/usr/bin/sips").exists(), reason="a tool of macOS")
def test_photos_of_a_phone(tmp_path: Path):
    old, new = tmp_path / "a.jpg", tmp_path / "a.heic"

    def heic(image: Any, **more: Any) -> bytes:
        image.save(old, "JPEG", **more)
        run = ["/usr/bin/sips", "-s", "format", "heic", old, "--out", new]
        subprocess.run(run, capture_output=True, check=True)
        return new.read_bytes()

    # as a phone writes it: the pixels lie on their side, and red is at the left when it is held up
    image = Image.new("RGB", (640, 320), "blue")
    image.paste("red", (0, 288, 640, 320))
    turned = image.getexif()
    turned[0x0112] = 6
    data = heic(image, exif=turned)
    assert data[4:8] == b"ftyp"
    pixels = Picture.open(data).pixels
    assert pixels.shape == (640, 320, 3)
    assert pixels[:, :24, 0].min() > 200 and pixels[:, 40:, 0].max() < 60
    with pytest.raises(ValueError, match="can be read"):
        Picture.open(data[:300])
    data = heic(Image.new("L", (10000, 5001)))
    with pytest.raises(ValueError, match="million"):
        Picture.open(data)


def test_a_model_without_that_part_says_so(seeing: Engine, tmp_path: Path):
    ids = prompt()
    (tmp_path / "vision.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="vision.safetensors"):
        seeing.read(ids, seeing.state())
    seeing.sight = (tmp_path, None)
    with pytest.raises(ValueError, match="cannot see"):
        seeing.read(ids, seeing.state())


def test_the_terminal_goes_on_after_a_picture(seeing: Engine, tmp_path: Path):
    class Tokenizer:
        detokenizer = SimpleNamespace(
            reset=lambda: None, add_token=lambda t: None, finalize=lambda: None, last_segment="a"
        )

        def apply_chat_template(self, messages: Any, add_generation_prompt: bool, **_: Any) -> Any:
            ids = []
            for m in messages:
                for part in m["content"] if isinstance(m["content"], list) else [{"type": "text"}]:
                    ids += [3, 4] if part["type"] == "text" else [MARK]
            return ids + [5] * add_generation_prompt

    file = tmp_path / "a photo.png"
    file.write_bytes(photo(320, 256))
    chat = Chat.__new__(Chat)
    chat.args = SimpleNamespace(
        model="", context=90, max_tokens=2, temperature=0, top_p=None, top_k=20, floor=None
    )
    chat.args.keep_thoughts, chat.file = "on", tmp_path / "a.json"
    chat.args.repeats, chat.repeats = "on", lm.Repeats({})
    chat.folder, chat.engine = tmp_path, seeing
    chat.tokenizer, chat.effort = Tokenizer(), "off"
    chat.messages, chat.read, chat.state = [], [], seeing.state()
    chat.rule = lambda tokens, logits: logits
    seeing.ends = set()
    list(chat.ask([str(file)], "What is it?"))
    assert chat.state.n == 82 and chat.state.at == 12
    list(chat.ask([], "And now?"))
    assert chat.state.n == 86 and chat.messages[-1]["content"] == "aaa"
    with pytest.raises(ValueError, match="can be read"):
        list(chat.ask([str(tmp_path / "config.json")], "What is it?"))
    chat.args.context = 91  # the next question makes 91: no room for an answer
    with pytest.raises(ValueError, match="has 91 tokens; .* room for 91"):
        list(chat.ask([], "And then?"))
    assert len(chat.messages) == 4 and chat.state.n == 86
    chat.args.context = 92
    list(chat.ask([], "And then?"))
    assert len(chat.messages) == 6 and chat.messages[-1]["content"] == "aa"  # one word less


# The same with mlx-vlm


@pytest.mark.parametrize("size", [(320, 256), (1000, 700), (200, 90), (3000, 2000)])
def test_mlx_vlm_sees_the_same(tmp_path: Path, size: tuple[int, int]):
    pytest.importorskip("mlx_vlm")
    from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLImageProcessor
    from mlx_vlm.models.qwen4_moe import VisionConfig, VisionModel

    eyes(tmp_path)
    file = photo(*size)
    limits = {"min_pixels": pictures.SMALLEST * 1024, "max_pixels": pictures.MOST * 1024}
    read = Qwen3VLImageProcessor(**limits)([Image.open(io.BytesIO(file))])
    model = VisionModel(VisionConfig.from_dict(SIGHT))
    weights = mx.load(str(tmp_path / "vision.safetensors"))
    weights = {k.removeprefix("model.visual."): v for k, v in weights.items()}
    model.load_weights(list(model.sanitize(weights).items()))
    squares = mx.array(read["pixel_values"]).astype(mx.bfloat16)
    want, _ = model(squares, mx.array(read["image_grid_thw"]))
    got = see(tmp_path / "vision.safetensors", SIGHT, Picture.open(file))
    assert got.shape == want.shape and mx.array_equal(got, want)


def test_mlx_vlm_says_the_same_about_pictures(seeing: Engine, tmp_path: Path):
    pytest.importorskip("mlx_vlm")
    from mlx.utils import tree_flatten
    from mlx_vlm.models.qwen4_moe import Model, ModelConfig

    text = CONFIG | {
        "model_type": "qwen4_moe_text",
        "head_dim": 64,
        "indexer_kv_heads": 1,
        "shared_expert_intermediate_size": CONFIG["moe_intermediate_size"],
        "ple_embed_dim": 256,
        "ple_conv_kernel_size": 4,
        "ngram_vocab_size_base": 97,
        "make_ngram_vocab_size_divisible_by": 1,
        "split_ngram_parts": 1,
        "seed": 1234,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000,
            "partial_rotary_factor": 0.5,
            "mrope_section": [6, 5, 5],
            "mrope_interleaved": True,
        },
    }
    marks = {"image_token_id": MARK, "video_token_id": 254, "vision_start_token_id": START}
    config = {"model_type": "qwen4_moe", "text_config": text, "vision_config": SIGHT, **marks}
    other = Model(ModelConfig.from_dict(config))
    weights = for_mlx_vlm(tmp_path)
    left = {name for name, _ in tree_flatten(other.parameters())} ^ set(weights)
    assert all(name.endswith(".layer_multipliers") for name in left), left
    other.load_weights(list(weights.items()), strict=False)
    other.language_model.set_dtype(mx.float32)  # what sees stays in 16 bits, as in the engine

    seeing.model.kv_bits = 16  # as there
    ids = prompt()
    numbers = mx.array([seeing.numbers(ids)])
    shown = list(dict.fromkeys(t.picture for t in ids if isinstance(t, Spot)))
    grids = [[1, 2 * p.rows, 2 * p.columns] for p in shown]
    # each picture seen by itself, as above: three at once are rounded differently there
    seen = mx.concatenate([see(*seeing.sight, p) for p in shown])
    out = other(
        numbers,
        pixel_values=mx.zeros(1),
        image_grid_thw=mx.array(grids),
        cached_image_features=seen,
    )
    want = np.array(out.logits[0, -9:])

    state = seeing.state()
    for piece in (ids[:50], ids[50:250], ids[250:-9]):
        seeing.read(piece, state, answer=False)
    got = np.concatenate(
        [np.array(seeing.read([t], state).astype(mx.float32))[0] for t in ids[-9:]]
    )
    assert np.abs(got - want).max() < 1e-3 * want.std()


def for_mlx_vlm(folder: Path) -> dict[str, Any]:
    """The tiny checkpoint in 32 bits, with the names and the pieces mlx-vlm has."""
    packed, w = mx.load(str(folder / "model-1.safetensors")), dict[str, Any]()

    def plain(weight: Any, scales: Any, biases: Any, bits: Any = mx.float32) -> Any:
        parts = scales.astype(bits), biases.astype(bits)
        return mx.dequantize(weight, *parts, group_size=64, bits=4)

    for name, value in packed.items():
        stem, _, kind = name.rpartition(".")
        if kind == "weight" and f"{stem}.scales" in packed:
            table = "embed" in name  # the engine takes rows from these in 16 bits
            parts = packed[f"{stem}.scales"], packed[f"{stem}.biases"]
            value = plain(value, *parts, mx.bfloat16 if table else mx.float32)
        elif stem.endswith("norm") and not stem.endswith("linear_attn.norm") or ".norm_" in stem:
            value = value.astype(mx.float32) - 1  # there it is how far from 1
        if kind not in ("scales", "biases"):
            w[f"language_model.{name}"] = value
    ngrams = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
    tables = [w.pop(f"{ngrams}.{h}.weight") for h in range(4)]
    # there the tables lie in one, and their sizes would be prime numbers
    sizes, base = [len(table) for table in tables], ngrams.removesuffix(".ngram_embedding")
    w[f"{ngrams}.shards.0.weight"] = mx.concatenate(tables)
    w[f"{base}.ngram_heads_vocab_sizes"] = mx.array(sizes, mx.int64)
    w[f"{base}.ngram_heads_offsets"] = mx.array(np.cumsum([0, *sizes[:-1]]), mx.int64)
    for name in [n for n in w if n.endswith("input_mix_weight_down.weight")]:
        w[name], back = mx.split(w[name], [CONFIG["hc_lowrank"]])
        w[name.replace("input_mix_weight_down", "block_inject_weight")] = back
        if name.startswith("language_model.model.hyper_connection."):
            for part in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up"):
                old = f"language_model.model.hyper_connection.{part}.weight"
                w[old.replace("hyper_connection", "hyper_connection_mixer")] = w.pop(old)
            del w[name.replace("input_mix_weight_down", "block_inject_weight")]
    file, (hidden, experts) = (folder / "experts.bin").open("rb"), (HIDDEN, EXPERTS)
    for layer in range(LAYERS):
        three: dict[str, list[Any]] = {"gate_proj": [], "up_proj": [], "down_proj": []}
        for _ in range(experts):
            for name, (rows, width) in zip(
                three, ((hidden, D), (hidden, D), (D, hidden)), strict=True
            ):
                parts = [
                    mx.array(np.frombuffer(file.read(rows * width // 2), np.uint32)).reshape(
                        rows, -1
                    )
                ]
                for _ in range(2):
                    raw = np.frombuffer(file.read(2 * rows * width // 64), np.uint16)
                    parts.append(mx.array(raw).view(mx.bfloat16).reshape(rows, -1))
                three[name].append(plain(*parts))
        for name, some in three.items():
            w[f"language_model.model.layers.{layer}.mlp.switch_mlp.{name}.weight"] = mx.stack(some)
    file.close()
    sight = mx.load(str(folder / "vision.safetensors"))
    sight = {k.replace("model.visual", "vision_tower"): v for k, v in sight.items()}
    first = "vision_tower.patch_embed.proj.weight"
    return w | sight | {first: sight[first].transpose(0, 2, 3, 4, 1)}
