"""Turbo mode: five ways to make the words of an answer come faster. Each can be left out.

- `nonstop`: the GPU gets all layers at once. At each it writes the numbers of the experts it needs
  into memory it shares with the CPU, and waits there until their slots are answered (nonstop.c).
  Without this it ends its work at every layer, and Python hands over the next piece.
- `nearby`: experts that are in memory count a little more when a layer chooses. Then few have to
  come from the SSD, but an answer also depends a little on what was said before it.
- `short`: the guesses at the next words are chosen from a short list (see `Draft.shorten`).
- `experts`: how many run for a word, of the 8 that the model was trained with. Extreme turbo mode
  has 5, if there are better matrices: then they answer questions as well as 8 did without those.
  But where a thought could end they go on more often, so a long one may take longer in all.
- `trims`: small savings, see `Engine.layers` and `Qwen4.choose`.

Prompts are read without any of this.

Apple does not promise that a GPU at work sees what the CPU writes meanwhile, though it does on the
Macs we know. So `Nonstop` is only used after a test at the start, the GPU never waits long, and a
pass that went wrong is made again without it.

What the GPU has read once it may still see as it was until the end of the piece of work (Metal's
command buffer) in which it read it. Tried with experts of this size: a slot that the CPU filled
again within the same piece was old in up to 7 of 10 cases, and never after its end. Here a piece is
at most `BUNCH` layers. They touch 4 x (32 + 32) slots, with the guesses, and the slot that is
filled again is the one of 1,024 or more that was not used for the longest time."""

# pyright: reportMissingImports=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import ctypes
import json
import re
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

BONUS = 0.25  # what being in memory adds to an expert's score (`nearby`)
# With fewer experts their weights are divided by what so many of the first ones have together. On
# 24,000 words that the model did not write 12 was better than 8 and 16, with 5 experts.
OVER = 12
SHORT = 40960  # so many words, the most common ones, are in the short list; and all Korean ones
FIRST = 6  # layers that are handed over one by one, so that the GPU starts soon (`trims`)
BUNCH = 4  # layers that are handed over together
PATIENCE = 300_000  # looks at the box until the GPU gives up: about 50 ms
EXTREME = 5  # experts for a word in extreme turbo mode
LIBRARY = Path(__file__).with_name("nonstop.dylib")


@dataclass(frozen=True)
class Turbo:
    nonstop: bool = True
    nearby: bool = True
    short: bool = True
    experts: int = 8  # fewer only with better matrices (see `Engine`), else all 8 run
    trims: bool = True


def turbo(settings: Any) -> Turbo | None:
    """As the settings have it."""
    if settings.turbo == "off":
        return None
    on = {k: getattr(settings, f"turbo_{k}") == "on" for k in ("nonstop", "nearby", "short")}
    experts = EXTREME if settings.turbo == "extreme" else Turbo.experts
    return Turbo(**on, trims=settings.turbo_trims == "on", experts=experts)


def short_list(folder: Path) -> np.ndarray | None:
    """The words that guesses are chosen from. The vocabulary has a letter for each byte."""
    try:
        words = json.loads((folder / "tokenizer.json").read_text())["model"]["vocab"]
    except FileNotFoundError:
        return None
    more = "[Ģ-Ń¡-¬®-¿]"  # a byte that goes on with a character
    korean = re.compile(f"(?:ê[°-¿]|[ëì]{more}|í[Ģ-ŀ]){more}")
    found = {i for word, i in words.items() if i < SHORT or korean.search(word)}
    # whole eights: for those MLX multiplies faster
    return np.array(sorted(found)[: len(found) // 8 * 8])


# ---- what the GPU does at a layer, called by `Qwen4.choose`

ONE: dict[str, Any] = {"grid": (1, 1, 1), "threadgroup": (1, 1, 1)}


class Asking:
    """The kernels. `ask` is what a layer needs to use them: box, pass and layer."""

    def __init__(self, at: dict[str, int]):
        places = "".join(f"\n#define {k} {v}" for k, v in at.items())
        # The scope that reaches the CPU is not in Apple's documents; MLX has it for its own fences.
        header = f"""
            #pragma METAL internals : enable
            #ifndef __METAL_MEMORY_SCOPE_SYSTEM__
            #define __METAL_MEMORY_SCOPE_SYSTEM__ 3
            #endif
            {places}
            #define SEEN metal::atomic_thread_fence(metal::mem_flags::mem_device, \\
                metal::memory_order_seq_cst, \\
                static_cast<metal::thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__))
            #define BOX volatile coherent(system) device uint* all = \\
                (volatile coherent(system) device uint*)box; \\
                volatile coherent(system) device uint* row = all + layer[0] * ROW
        """

        def kernel(name: str, inputs: list[str], output: str, source: str) -> Any:
            return mx.fast.metal_kernel(
                name=f"dotori_{name}",
                input_names=["box", "turn", "layer", *inputs],
                output_names=[output],
                header=header,
                source=f"BOX; {source}",
            )

        self.kernels = {
            "ask": kernel(
                "ask",
                ["ids"],
                "done",
                """for (uint i = 0; i < N; i++) row[IDS + i] = ids[i];
                SEEN; row[ASKED] = turn[0]; SEEN; done[0] = 0;""",
            ),
            "tell": kernel(
                "tell",
                ["guess"],
                "done",
                """for (uint i = 0; i < N; i++) row[GUESS + i] = as_type<uint>(guess[i]);
                SEEN; row[GUESSED] = turn[0]; SEEN; done[0] = 0;""",
            ),
            "wait": kernel(
                "wait",
                ["a", "b", "c"],  # what must be done before
                "slots",
                f"""uint left = {PATIENCE};
                while (--left) {{
                    SEEN;
                    if (row[ANSWERED] == turn[0]) break;
                    if (all[FAILED] == turn[0]) {{ left = 0; break; }}
                }}
                SEEN;
                for (uint i = 0; i < N; i++) slots[i] = left ? row[SLOTS + i] : 0;
                if (!left) {{ all[FAILED] = turn[0]; SEEN; }}""",
            ),
            "here": kernel(
                "here",
                ["after"],
                "there",
                """SEEN; uint i = thread_position_in_grid.x; there[i] = float(row[HERE + i]);""",
            ),
        }

    def __call__(
        self, what: str, ask: list[mx.array], *more: mx.array, shape: Any = (1,), **how: Any
    ) -> mx.array:
        kind = mx.float32 if what == "here" else mx.uint32
        return self.kernels[what](
            inputs=[*ask, *more], output_shapes=[shape], output_dtypes=[kind], **(ONE | how)
        )[0]

    def ask(self, ask: list[mx.array], ids: mx.array) -> mx.array:
        return self("ask", ask, ids, template=[("N", ids.size)])

    def tell(self, ask: list[mx.array], guess: mx.array) -> mx.array:
        return self("tell", ask, guess, template=[("N", guess.size)])

    def wait(self, ask: list[mx.array], ids: mx.array, *after: mx.array) -> mx.array:
        """The slots of the experts `ids`."""
        return self("wait", ask, *after, shape=ids.shape, template=[("N", ids.size)])

    def here(self, ask: list[mx.array], after: mx.array) -> mx.array:
        """For each expert of the layer 1 if it is in memory, else 0."""
        count = after.shape[-1]
        return self("here", ask, after, shape=(count,), grid=(count, 1, 1), threadgroup=(32, 1, 1))


# ---- the CPU's side


def library() -> Any:
    """nonstop.c. OSError if it is not there: hatch_build.py makes it when dotori is packed."""
    c = ctypes.CDLL(str(LIBRARY))
    pointer, whole, number = ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)
    c.side_open.restype = pointer
    c.side_open.argtypes = [whole] * 4 + [pointer] * 5
    c.side_begin.argtypes = [pointer, ctypes.c_uint32, whole, whole, ctypes.c_float]
    c.side_end.argtypes = [pointer, whole, number, number]
    for name in ("side_close", "side_take", "side_give"):
        getattr(c, name).argtypes = [pointer]
        getattr(c, name).restype = None
    c.side_begin.restype = None
    return c


class Nonstop:
    """Has the pool of the engine from `take` to `give`."""

    def __init__(self, pool: Any):
        c = self.c = library()
        names = "ASKED GUESSED ANSWERED FAILED IDS SLOTS HERE GUESS ROW EXPERTS CHOSEN".split()
        at = dict(zip(names, (ctypes.c_int32 * len(names)).in_dll(c, "layout"), strict=True))
        if pool.experts > at["EXPERTS"]:
            raise ValueError("too many experts a layer")
        self.pool, self.kernels, self.taken, self.turn = pool, Asking(at), False, 0
        self.box = mx.zeros((pool.layers * at["ROW"],), mx.uint32)
        self.numbers = [mx.array([i], mx.uint32) for i in range(pool.layers)]
        mx.eval(self.box, self.numbers)
        box = np.asarray(self.box)
        self.who = np.full(pool.slots, -1, np.int32)
        self.used = np.zeros(pool.slots, np.uint64)
        parts = (ctypes.c_void_p * 6)(*(r.ctypes.data for r in pool.raw))
        sizes = (ctypes.c_size_t * 6)(*(r[0].nbytes for r in pool.raw))
        self.side = c.side_open(
            pool.layers, pool.experts, pool.slots, pool.reader.fd,
            parts, sizes, self.who.ctypes.data, self.used.ctypes.data, box.ctypes.data,
        )  # fmt: skip
        if not self.side:
            raise MemoryError
        # The threads end before the memory they write to goes.
        held = (*pool.raw, self.who, self.used, box)
        self.close = weakref.finalize(
            self, lambda c, side, _: c.side_close(side), c, self.side, held
        )

    def take(self) -> None:
        if self.taken:
            return
        pool = self.pool
        pool.wait_all()
        pool.clear_desks()
        self.who[:], self.used[:] = -1, 0
        for i, ((layer, e), slot) in enumerate(pool.where.items()):
            self.who[slot], self.used[slot] = layer * pool.experts + e, i + 1
        self.c.side_take(self.side)
        self.taken = True

    def give(self) -> None:
        if not self.taken:
            return
        pool = self.pool
        self.c.side_give(self.side)
        pool.where.clear()
        pool.where.update({key: slot for slot, key in self.held()})
        pool.free = np.flatnonzero(self.who < 0).tolist()
        self.taken = False

    def held(self) -> list[tuple[int, tuple[int, int]]]:
        """Slot, layer and number of each expert, those not used for the longest time first."""
        who = self.who.copy()  # another thread may ask during a pass
        slots = np.argsort(self.used, kind="stable")
        return [(s, divmod(int(who[s]), self.pool.experts)) for s in slots.tolist() if who[s] >= 0]

    def begin(self, words: int, experts: int, clear: float) -> mx.array:
        """A pass, which the layers' questions then name with this number. `clear`: as CLEAR in
        engine.py, infinite to read nothing ahead."""
        self.take()
        self.turn += 1
        self.c.side_begin(self.side, self.turn, words, experts, clear)
        return mx.array([self.turn], mx.uint32)

    def end(self, stop: bool = False) -> tuple[bool, int, int]:
        """Once the GPU is done, or to give up: whether all went well, how many experts were not in
        memory, and how many nanoseconds they took."""
        missing, waited = ctypes.c_int64(), ctypes.c_int64()
        bad = self.c.side_end(self.side, stop, ctypes.byref(missing), ctypes.byref(waited))
        return not bad, missing.value, waited.value
