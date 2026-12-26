"""Turbo mode, on the tiny model of test_engine.py: of its 128 experts 70 fit into memory, so that
they come and go within a pass."""

# pyright: reportMissingImports=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

mx: Any = pytest.importorskip("mlx.core")
np: Any = pytest.importorskip("numpy")

from test_draft import guessing as guessing_exactly  # noqa: E402, F401
from test_draft import oracle, plainly, random  # noqa: E402
from test_engine import EXPERTS, LAYERS, engine  # noqa: E402, F401

from dotori import draft as drafting  # noqa: E402
from dotori import model, settings  # noqa: E402
from dotori import turbo as turbo_mode  # noqa: E402
from dotori.engine import Engine, Table  # noqa: E402
from dotori.turbo import Turbo, short_list  # noqa: E402

SAME = Turbo(nearby=False)  # says what the model says without turbo mode


@pytest.fixture(autouse=True)
def patient(monkeypatch: pytest.MonkeyPatch) -> None:
    """Other tests may keep this Mac busy."""
    monkeypatch.setattr(turbo_mode, "PATIENCE", 20_000_000)


@pytest.fixture
def guessing(guessing_exactly: Engine) -> Engine:  # noqa: F811
    """With the numbers of the real model, bfloat16: see `Engine.layers`."""
    for table in (guessing_exactly.embed, guessing_exactly.words):
        table.start = partial(Table.start, table)  # type: ignore[method-assign]
    # some file without matrices for the draft: with fewer than all experts there must be one
    guessing_exactly.matrices = guessing_exactly.folder / "model-1.safetensors"
    return guessing_exactly


def answer(engine: Engine, text: list[int], **more: Any) -> tuple[list[int], Any]:  # noqa: F811
    """What it says, and the logits of a word after that."""
    engine.ends = set()
    words = list(engine.stream(text, state := engine.state(), 40, **more))
    engine.read(words[-1:], state, answer=False)
    return words, np.array(engine.read([7], state).astype(mx.float32))


@pytest.mark.parametrize("trims", [True, False])
@pytest.mark.parametrize("experts", [8, 1])
def test_without_stops_all_is_the_same_to_the_last_bit(
    guessing: Engine,
    monkeypatch: pytest.MonkeyPatch,
    trims: bool,
    experts: int,
):
    monkeypatch.setattr(drafting, "SURE", 0)
    before = {}
    for nonstop in (False, True):
        guessing.tune(Turbo(nonstop, nearby=False, trims=trims, experts=experts))
        assert (guessing.nonstop is not None) == nonstop and not guessing.trouble
        for read in (3, 60, 250):  # below and above the 32 tokens from which blocks are chosen
            guessing.spent.clear()
            words, logits = answer(guessing, random(read))
            assert guessing.spent["missing"] > 40 and not guessing.spent["again"]
            if nonstop:
                assert words == before[read][0] and (logits == before[read][1]).all()
            before[read] = words, logits
    if experts == 8:
        assert before[250][0] == plainly(guessing, random(250), count=40)


def test_right_and_wrong_guesses_are_taken_back(
    guessing: Engine,
    monkeypatch: pytest.MonkeyPatch,
):
    text = random(20)
    words = plainly(guessing, text, count=40)
    guessing.tune(SAME)
    list(guessing.stream(text, count=1))
    assert guessing.draft
    for wrong in (1, 2, 5, 99):
        guess = oracle(words, lambda i, wrong=wrong: i % wrong != 0)
        monkeypatch.setattr(guessing.draft, "guess", guess)
        assert list(guessing.stream(text, count=40)) == words


def spoil(engine: Engine, when: Callable[[int], bool]) -> None:  # noqa: F811
    """Gives up some passes while the GPU is at work."""
    nonstop = engine.nonstop
    assert nonstop
    box, begin, passes = np.asarray(nonstop.box), nonstop.begin, iter(range(1 << 20))

    def begin_badly(*more: Any) -> Any:
        turn = begin(*more)
        if when(next(passes)):
            timer = threading.Timer(0.002, lambda: box.__setitem__(96, int(turn.item())))
            timer.start()
            timer.join()
        return turn

    nonstop.begin = begin_badly  # type: ignore[method-assign]


def test_a_pass_that_went_wrong_is_made_again(
    guessing: Engine,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(drafting, "SURE", 0)
    guessing.tune(SAME)
    for read in (20, 250):
        words, logits = answer(guessing, random(read))
        spoil(guessing, lambda n: n % 3 == 1)
        guessing.spent.clear()
        again = answer(guessing, random(read))
        assert again[0] == words and np.abs(again[1] - logits).max() < 1e-3 * logits.std()
        assert guessing.spent["again"] >= 3 and guessing.nonstop
        guessing.tune(None)
        guessing.tune(SAME)


def test_after_three_failures_in_a_row_it_goes_on_with_stops(guessing: Engine):
    guessing.tune(SAME)
    words, _ = answer(guessing, random(50))
    for _ in range(2):  # also when it was turned on again
        spoil(guessing, lambda n: n > 4)
        guessing.spent.clear()
        assert answer(guessing, random(50))[0] == words
        assert guessing.spent["again"] == 3 and not guessing.nonstop and guessing.trouble
        guessing.tune(SAME)
        assert guessing.nonstop and not guessing.trouble


def test_what_the_ssd_cannot_read_is_an_error(guessing: Engine, tmp_path: Path):
    guessing.tune(SAME)
    words, _ = answer(guessing, random(50))
    file = tmp_path / "experts.bin"
    whole = file.read_bytes()
    with file.open("r+b") as f:
        f.truncate(9)
    with pytest.raises(OSError):
        answer(guessing, random(50, seed=2))
    file.write_bytes(whole)
    guessing.spent.clear()
    assert answer(guessing, random(50))[0] == words


def test_experts_in_memory_are_chosen_more_often(guessing: Engine, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(model, "BONUS", 100)  # the scores of this model are of any size
    for nonstop in (True, False):
        missing = []
        for nearby in (False, True):
            guessing.tune(Turbo(nonstop, nearby))
            guessing.read_all(random(200), state := guessing.state())
            guessing.spent.clear()
            for _ in guessing.stream([1, 2], state, 40, pick=lambda _: mx.random.randint(9, 250)):
                pass
            missing.append(guessing.spent["missing"])
        assert missing[1] < 0.5 * missing[0]


def test_the_two_sides_hand_the_pool_over_whole(guessing: Engine):
    guessing.tune(SAME)
    nonstop, pool = guessing.nonstop, guessing.pool
    assert nonstop
    answer(guessing, random(200))
    before = list(pool.where.items())
    nonstop.take()
    assert guessing.held() == [key for key, _ in before]
    box = np.asarray(nonstop.box).reshape(LAYERS, -1)[:, 256 : 256 + EXPERTS]
    assert {(int(a), int(b)) for a, b in zip(*np.nonzero(box), strict=True)} == set(pool.where)
    nonstop.give()
    assert list(pool.where.items()) == before
    assert sorted([*pool.where.values(), *pool.free]) == list(range(pool.slots))


def test_after_a_picture_its_places_are_kept(guessing: Engine):
    """A picture takes fewer positions than it has tokens."""
    text, said = random(60), []
    for turbo in (None, SAME):
        guessing.tune(turbo)
        guessing.read_all(text[:-1], state := guessing.state())
        state.places = np.tile(np.arange(59, dtype=np.int32) // 2, (3, 1))
        state.at = 30
        said.append(list(guessing.stream(text[-1:], state, 30)))
        assert state.places.shape == (3, state.n) and state.places[0, -1] == state.at - 1
    assert said[0] == said[1]


def test_guesses_come_from_the_short_list(guessing: Engine, tmp_path: Path):
    text = random(30)
    list(guessing.stream(text, count=1))
    draft = guessing.draft
    assert draft
    hidden = mx.random.normal((1, 1, 256))
    draft.start()
    first = draft.read([5], hidden, 0)[0]
    draft.shorten(few := np.array([w for w in range(9, 240, 3) if w != first]))
    draft.start()
    assert draft.read([5], hidden, 0)[0] in few
    draft.shorten(None)
    draft.start()
    assert draft.read([5], hidden, 0)[0] == first


def test_the_short_list_has_common_and_all_korean_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    assert short_list(tmp_path) is None
    monkeypatch.setattr(turbo_mode, "SHORT", 6)
    # 한, 국 with a space, half a character, 中, ㅋ (a letter, no syllable)
    words = [*"abcdefgh", "íķľ", "ĠêµŃ", "íķ", "ä¸Ń", "ãħĭ"]
    vocab = {word: i for i, word in enumerate(words)}
    (tmp_path / "tokenizer.json").write_text(json.dumps({"model": {"vocab": vocab}}))
    assert short_list(tmp_path).tolist() == [0, 1, 2, 3, 4, 5, 8, 9]


def test_without_the_library_the_rest_of_turbo_mode_works(
    guessing: Engine,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(turbo_mode, "LIBRARY", Path("/nowhere.dylib"))
    guessing.tune(Turbo(experts=1))
    assert not guessing.nonstop and "loaded" in guessing.trouble
    assert len(answer(guessing, random(30))[0]) == 40


def test_a_mac_that_fails_the_test_at_the_start_does_without(
    guessing: Engine,
    monkeypatch: pytest.MonkeyPatch,
):
    real = turbo_mode.Nonstop.end

    def end(self: Any, stop: bool = False) -> Any:
        return (False, *real(self, stop)[1:])

    monkeypatch.setattr(turbo_mode.Nonstop, "end", end)
    guessing.tune(SAME)
    assert not guessing.nonstop and "test" in guessing.trouble
    assert len(answer(guessing, random(30))[0]) == 40


def test_the_settings_switch_all_of_it_and_each_part():
    def of(**changed: str) -> Turbo | None:
        values = {name: s.default for name, s in settings.SETTINGS.items()}
        values |= {"turbo": "on"} | changed
        return turbo_mode.turbo(SimpleNamespace(**values))

    assert settings.SETTINGS["turbo"].default == "off"
    assert of() == Turbo(nonstop=True, nearby=True, short=True, experts=5, trims=True)
    assert of(turbo="off", turbo_experts="8") is None
    assert of(turbo_nonstop="off", turbo_experts="6") == Turbo(nonstop=False, experts=6)
    assert of(turbo_nearby="off", turbo_trims="off") == Turbo(nearby=False, trims=False)
    assert of(turbo_short="off") == Turbo(short=False)


def test_fewer_experts_run_only_with_the_better_matrices(guessing: Engine):
    guessing.tune(Turbo(experts=1))
    assert guessing.quick[0]["run"] == 1
    guessing.matrices = None
    guessing.tune(Turbo(experts=1))
    assert guessing.quick[0]["run"] == guessing.model.top
