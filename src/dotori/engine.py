"""Qwen4-35B-A3B in about 6 GB: its 10,240 experts (18 GB) stay on the SSD, and one pool in memory
keeps those used last.

    engine = Engine(folder)  # what pack.py made of the checkpoint
    for token in engine.stream(ids): ...

The GPU stops at every layer to say which experts it needs. Three things keep that cheap: the next
layer's choice is guessed one layer early and read ahead, the GPU does what does not need the
experts while the SSD works, and a helper thread keeps the GPU from slowing down in the gaps (see
`Keeper`)."""

# MLX leaves many of its types open, and on Linux, where CI checks them, it is not installed.
# The rest of this module is strict.
# pyright: reportMissingImports=false, reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUnknownParameterType=false, reportUnknownLambdaType=false

import fcntl
import json
import math
import mmap
import os
import queue
import subprocess
import threading
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import zip_longest
from pathlib import Path
from time import perf_counter_ns as now
from typing import Any, cast

import mlx.core as mx
import numpy as np

from dotori.draft import Draft
from dotori.model import FEW, Qwen4, State, groups, multipliers
from dotori.pictures import Picture, Spot, positions, see
from dotori.turbo import BUNCH, FIRST, Nonstop, Turbo, short_list

THREADS = 8
CLEAR = 0.1  # see `Engine.expect`
DESK = 128  # from this many tokens at once, a layer's experts are laid out in order (see Pool.desk)
AHEAD = 512  # and from this many, nearly every expert is needed: read the next layer meanwhile

type Views = list[Any]  # numpy views of a slot's memory
type Files = dict[str, tuple[Path, int, str, list[int]]]  # tensor: file, offset, type, shape


def tensors(path: Path) -> Files:
    """What is in a file of weights, and where."""
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(size))
    head.pop("__metadata__", None)
    return {
        name: (path, 8 + size + m["data_offsets"][0], m["dtype"], m["shape"])
        for name, m in head.items()
    }


class Load:
    """One expert on its way in."""

    def __init__(self) -> None:
        self.ready, self.drop = threading.Event(), False
        self.error: OSError | None = None


class Reader:
    """Threads that bring experts in, the smallest priority number first."""

    def __init__(self, path: Path):
        self.fd = os.open(path, os.O_RDONLY)
        # the pool is the cache: no second copy (Linux types lack it)
        fcntl.fcntl(self.fd, fcntl.F_NOCACHE, 1)  # pyright: ignore[reportAttributeAccessIssue]
        self.jobs: queue.PriorityQueue[tuple[int, int, Load, Views, int | Views]]
        self.jobs, self.count, self.end = queue.PriorityQueue(), 0, Load()
        self.threads = [threading.Thread(target=self._work, daemon=True) for _ in range(THREADS)]
        for thread in self.threads:
            thread.start()

    def add(self, views: Views, source: int | Views, priority: int = 0) -> Load:
        """Fill `views` from this place in the file, or with a copy of other views."""
        load, self.count = Load(), self.count + 1
        self.jobs.put((priority, self.count, load, views, source))
        return load

    def _work(self) -> None:
        while True:
            _, _, load, views, source = self.jobs.get()
            if load is self.end:
                return
            try:
                if load.drop:
                    pass
                elif isinstance(source, list):
                    for a, b in zip(views, source, strict=True):
                        np.copyto(a, b)
                elif (got := os.preadv(self.fd, views, source)) != (
                    want := sum(v.nbytes for v in views)
                ):
                    raise OSError(f"read {got} of {want} bytes at {source}")
            except OSError as error:
                load.error = error
            load.ready.set()

    def close(self) -> None:
        """Ends the threads after what is still to be read. Each holds on to the memory it filled
        last, and so to the whole pool."""
        for n in range(THREADS):
            self.jobs.put((1 << 30, n, self.end, [], 0))
        for thread in self.threads:
            thread.join()
        os.close(self.fd)


class Pool:
    """Room for `slots` experts, any layer in any slot; the longest unused leaves first."""

    def __init__(self, path: Path, layers: int, experts: int, d: int, hidden: int, size: int):
        # An expert in the file: weight, scales, biases of gate, up and down.
        # Here gate and up lie in one matrix.
        small, rows = d // 64, 2 * hidden
        kinds = [
            ((rows, d // 8), mx.uint32),
            ((rows, small), mx.bfloat16),
            ((rows, small), mx.bfloat16),
            ((d, hidden // 8), mx.uint32),
            ((d, hidden // 64), mx.bfloat16),
            ((d, hidden // 64), mx.bfloat16),
        ]
        sizes = [a * b * t.size for (a, b), t in kinds]
        self.layers, self.experts, self.bytes = layers, experts, sum(sizes)
        self.slots = size // self.bytes
        if path.stat().st_size != layers * experts * self.bytes:
            raise ValueError(f"{path} does not hold the experts of this model: run dotori.pack")
        if self.slots < 4 * experts:
            raise ValueError(f"the pool needs at least {4 * experts * self.bytes / 1e9:.1f} GB")
        raw = [mx.zeros((self.slots, s), mx.uint8) for s in sizes]
        mx.eval(raw)
        self.arrays = [
            r.view(t).reshape(self.slots, *shape) for r, (shape, t) in zip(raw, kinds, strict=True)
        ]
        mx.eval(self.arrays)
        self.raw = [np.asarray(r) for r in raw]
        # Writing through these must change what the GPU reads. MLX does not promise it: check.
        self.raw[0][0, :4] = (7, 0, 0, 0)
        if int(self.arrays[0][0, 0, 0]) != 7:
            raise RuntimeError("this MLX version does not share its memory with the reader")
        self.reader = Reader(path)
        self.where: OrderedDict[tuple[int, int], int] = OrderedDict()  # oldest use first
        self.free = list(range(self.slots))
        self.loading: dict[tuple[int, int], Load] = {}
        # while a long prompt is read: what is on its way to each desk
        self.desks: list[dict[int, Load]] = []

    def _views(self, slot: int) -> Views:
        """The slot's memory in the order of the file: gate w s b, up w s b, down w s b."""
        w, s, b, *down = (r[slot] for r in self.raw)
        half = [(x[: len(x) // 2], x[len(x) // 2 :]) for x in (w, s, b)]
        return [h[0] for h in half] + [h[1] for h in half] + down

    def _read(self, key: tuple[int, int], slot: int, priority: int) -> Load:
        return self.reader.add(
            self._views(slot), (key[0] * self.experts + key[1]) * self.bytes, priority
        )

    def _room(self) -> int:
        if self.free:
            return self.free.pop()
        return self.where.pop(next(k for k in self.where if k not in self.loading))

    def place(self, layer: int, experts: list[int], priority: int = 0) -> tuple[list[int], int]:
        """The slot of each expert, and how many were not here. What is missing starts to load."""
        self.clear_desks()
        for e in experts:  # first of all, so that none of them has to leave for another
            if (layer, e) in self.where:
                self.where.move_to_end((layer, e))
        slots, missing = [], 0
        for e in experts:
            key = (layer, e)
            if (slot := self.where.get(key)) is None:
                slot, missing = self._room(), missing + 1
                self.loading[key] = self._read(key, slot, priority)
                self.where[key] = slot
            slots.append(slot)
        return slots, missing

    def wait(self, layer: int, experts: list[int]) -> None:
        for e in experts:
            if load := self.loading.pop((layer, e), None):
                load.ready.wait()
                if load.error:
                    self.free.append(self.where.pop((layer, e)))
                    self.wait_all()  # else the next answer meets the errors of the others
                    raise load.error

    def tidy(self) -> None:
        """Forget the loads that have ended (guesses that were wrong). Those that failed are read
        again if they are needed."""
        for key in [k for k, load in self.loading.items() if load.ready.is_set()]:
            if self.loading.pop(key).error:
                self.free.append(self.where.pop(key))

    # For many tokens at once MLX has a faster way to multiply, if the experts are few and in
    # order. Two desks of one whole layer each take turns in the first slots: one is read while the
    # GPU works on the other.

    def desk(self, layer: int, experts: list[int], priority: int = 0) -> None:
        """Start to bring experts of a layer to its desk, each to the place of its own number."""
        if not self.desks:
            self.wait_all()
            for key in [k for k, slot in self.where.items() if slot < 2 * self.experts]:
                del self.where[key]
            self.free, self.desks = [s for s in self.free if s >= 2 * self.experts], [{}, {}]
        first, loads = layer % 2 * self.experts, self.desks[layer % 2]
        for e in experts:
            if e in loads:
                continue
            if (slot := self.where.get((layer, e))) is None:
                loads[e] = self._read((layer, e), first + e, priority)
            else:
                self.where.move_to_end((layer, e))  # its slot must stay until it is copied
                loads[e] = self.reader.add(self._views(first + e), self._views(slot), priority)

    def clear_desks(self) -> None:
        """Their slots are for any expert again."""
        if self.desks:
            self.free, self.desks = self.free + list(range(2 * self.experts)), []

    def take(self, layer: int, experts: list[int]) -> list[mx.array]:
        """The desk of a layer as soon as these experts, most used first, are on it."""
        loads, want = self.desks[layer % 2], set(experts)
        for e, load in loads.items():
            load.drop = e not in want  # not started yet: do not
        for e in experts:
            loads[e].ready.wait()
            if error := loads[e].error:
                raise error
        first = layer % 2 * self.experts
        return [a[first : first + self.experts] for a in self.arrays]

    def keep(self, layer: int, experts: list[int]) -> None:
        """Copy the most used experts of a desk to the pool, for the answer that follows.
        Then clear the desk."""
        copies, first = [], layer % 2 * self.experts
        for load in self.desks[layer % 2].values():
            load.ready.wait()  # a wrong read may still be writing here
        # What the layer kept of the last piece makes room, or the experts of the next layers would
        # have to: they were used longest ago, and are needed now.
        most = experts[: (self.slots - 2 * self.experts) // self.layers]
        for e in set(range(self.experts)).difference(most):
            if (slot := self.where.pop((layer, e), None)) is not None:
                self.free.append(slot)
        for e in most:
            if (layer, e) in self.where:
                self.where.move_to_end((layer, e))
                continue
            slot = self._room()
            copies.append(self.reader.add(self._views(slot), self._views(first + e), -1))
            self.where[layer, e] = slot
        for copy in copies:
            copy.ready.wait()
        self.desks[layer % 2] = {}

    def here(self, layer: int) -> mx.array:
        """For each expert of the layer 1 if it is in memory, else 0."""
        there = [(layer, e) in self.where for e in range(self.experts)]
        return mx.array(there, mx.float32)

    def wait_all(self) -> None:
        for load in self.loading.values():
            load.ready.wait()
        self.tidy()


class Table:
    """Rows of quantized tables that stay in the file, read through the page cache."""

    def __init__(self, files: Files, names: list[str], threads: ThreadPoolExecutor):
        self.threads = threads
        self.parts: list[Any] = []
        for kind in ("weight", "scales", "biases"):
            for name in names:
                path, start, dtype, shape = files[f"{name}.{kind}"]
                kind_of = np.uint32 if dtype == "U32" else np.uint16
                part: Any = np.memmap(path, kind_of, "r", start, tuple(shape))
                part._mmap.madvise(mmap.MADV_RANDOM)
                self.parts.append(part)
        self.names = len(names)

    def start(self, rows: np.ndarray) -> Callable[[], mx.array]:
        """rows (tokens, tables): begin to read; the result gives (1, tokens, all widths)."""

        def get(some: range) -> list[Any]:
            # not np.take: that copies the whole table first if it starts at an odd place
            return [self.parts[p][rows[:, p % self.names]] for p in some]

        jobs = [
            self.threads.submit(get, range(i, len(self.parts), THREADS))
            for i in range(min(THREADS, len(self.parts)))
        ]

        def finish() -> mx.array:
            parts: list[Any] = [None] * len(self.parts)
            for i, job in enumerate(jobs):
                parts[i::THREADS] = job.result()
            w, s, b = (
                mx.array(np.stack(parts[k * self.names : (k + 1) * self.names], axis=1))
                for k in range(3)
            )
            return mx.dequantize(
                w, s.view(mx.bfloat16), b.view(mx.bfloat16), group_size=64, bits=4
            ).reshape(1, len(rows), -1)

        return finish


def plugged_in() -> bool:
    """This Mac is not running on its battery."""
    try:
        power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return True
    return "'Battery Power'" not in power.stdout


class Keeper:
    """Keeps the GPU at full speed.

    Between two layers the GPU has nothing to do for a moment, and macOS then lowers its clock, from
    1.6 to about 0.4 GHz. So a thread always has a very small piece of work waiting. That makes the
    words come about a fifth faster and doubles the energy each one takes (19 W more for the whole
    Mac), so it only runs while words are made, and not on battery."""

    WORK = "for (uint i = 0; i < 4000; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; }"

    def __init__(self) -> None:
        self.on, self.ended = threading.Event(), False
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _work(self) -> None:
        tick: Any = mx.fast.metal_kernel(
            name="tick",
            input_names=["a"],
            output_names=["o"],
            source=f"uint x = a[0]; {self.WORK} o[0] = x;",
        )
        stream = mx.new_thread_local_stream(mx.gpu)  # else the pieces wait behind the model's work
        a, sent = mx.array([7], mx.uint32), []
        while self.on.wait() and not self.ended:
            a = tick(
                inputs=[a],
                grid=(1, 1, 1),
                threadgroup=(1, 1, 1),
                output_shapes=[(1,)],
                output_dtypes=[mx.uint32],
                stream=stream,
            )[0]
            mx.async_eval(a)
            sent.append(a)
            if len(sent) > 2:
                mx.eval(sent.pop(0))

    def __enter__(self) -> None:
        if plugged_in():
            self.on.set()

    def __exit__(self, *_: object) -> None:
        self.on.clear()

    def close(self) -> None:
        self.ended = True
        self.on.set()
        self.thread.join()


def always(path: Path) -> dict[str, mx.array]:
    """The weights of a file that are in memory all the time. They are read when they are used."""
    left = ("switch_mlp", "ngram_embedding", "embed_tokens", "mtp.")
    loaded = cast(dict[str, mx.array], mx.load(str(path)))
    return {k: v for k, v in loaded.items() if not any(x in k for x in left)}


class Engine:
    def __init__(
        self,
        folder: Path | str,
        pool_gb: float = 4.5,
        step: int = 2048,
        fast_gpu: bool = True,
        kv_bits: int = 8,
        draft: bool = True,
        turbo: Turbo | None = None,
        matrices: Path | str | None = None,
    ):
        """`fast_gpu`: more speed for more power, see `Keeper`.
        `kv_bits`: how exactly attention remembers a text, 4, 8 or 16. 16 takes 1.8 times the
        memory of 8, 4 about half of it. 16 says to the last bit what mlx-lm says,
        up to 2,048 tokens; longer texts are rounded differently.
        `draft`: `stream` checks several words at once that a small extra layer guesses, if the
        folder has it (mtp.safetensors). It takes 0.5 GB, from the first `stream` on.
        `turbo`: faster words from `stream`, which may be a little different ones, see turbo.py.
        `Turbo()` is all of it. The little memory it needs is taken from the experts'.
        `matrices`: a file with better versions of some weights of the folder (safetensors, with
        the same names, types and shapes). They are used instead of those."""
        self.folder = folder = Path(folder)
        files: Files = {}
        weights: dict[str, mx.array] = {}
        config = json.loads((folder / "config.json").read_text())
        for path in sorted(folder.glob("model-*.safetensors")):
            files |= tensors(path)
            weights |= always(path)
        extra = folder / "mtp.safetensors"
        self.matrices = Path(matrices) if matrices else None
        if self.matrices:
            better = tensors(self.matrices)
            known = files | (tensors(extra) if extra.is_file() else {})
            for name, (*_, dtype, shape) in better.items():
                if name.startswith("mtp.") and not extra.is_file():
                    continue
                if name not in known or known[name][2:] != (dtype, shape):
                    raise ValueError(f"{self.matrices} is not for this model: see {name}")
            files |= better
            weights |= always(self.matrices)  # nothing was read yet of those they replace
        c = config["text_config"]
        # by default MLX keeps every buffer it ever used
        self.cache_limit = mx.set_cache_limit(int(256e6))
        self.model = m = Qwen4(config, weights, kv_bits)
        # what the part that sees needs; it is only in memory while it looks at a picture
        self.sight = (folder / "vision.safetensors", config.get("vision_config"))
        self.picture_id = config.get("image_token_id")
        self.seen: dict[Picture, mx.array] = {}  # a picture of which only the start was read
        self.quick: list[dict[str, Any]] = []  # the layers as turbo mode has them
        self.nonstop: Nonstop | None = None
        self.trouble = ""  # why there is no `nonstop` although it is wanted
        self.short = short_list(folder) if turbo and turbo.short and draft else None
        extra_bytes = 0
        if turbo:
            rows = 0 if self.short is None else len(self.short)
            extra_bytes = rows * sum(a[0].nbytes for a in m.end[1])
            extra_bytes += turbo.trims * sum(L["gate"].size * 9 // 16 for L in m.L)
        self.pool = Pool(
            folder / "experts.bin",
            m.layers,
            c["num_experts"],
            c["hidden_size"],
            c["moe_intermediate_size"],
            int(pool_gb * 1e9) - extra_bytes,
        )
        self.threads = threads = ThreadPoolExecutor(THREADS)
        base = f"model.layers.{m.words_at}.ple.ple_embedding.ngram_embedding."
        names = [f"{base}{h}" for h in range((c["ngram_size"] - 1) * c["heads_per_ngram"])]
        self.words = Table(files, names, threads)
        self.embed = Table(files, ["model.embed_tokens"], threads)
        self.extra = extra if draft and extra.is_file() else None
        self.draft: Draft | None = None  # opened by the first `stream`: `read` does not need it
        self.odd = multipliers(c["vocab_size"], c["ngram_size"])
        self.sizes = np.array([files[f"{n}.weight"][3][0] for n in names])
        ends = config.get("eos_token_id", m.eos)
        self.ends = set(ends if isinstance(ends, list) else [ends])
        # Tokens of a prompt read at once. 512 instead of 2,048 saves 0.4 GB, but takes 1.8 times
        # as long. 4,096 takes 0.5 GB more and gains 0 to 4%: the GPU is the limit, not the SSD.
        self.step, self.keeper = step, Keeper() if fast_gpu else None
        self.guess, self.failures, self.run = True, 0, m.top
        # rows of the word groups of the next piece of a long text, and what brings them
        self.early: tuple[np.ndarray, Callable[[], mx.array]] | None = None
        self.fast = {
            k: mx.compile(getattr(m, k))
            for k in ("recurrent", "look", "attend", "words", "say", "tell")
        }
        self.plain = {k: getattr(m, k) for k in self.fast}
        # nanoseconds the CPU waited for the GPU and for the SSD, and experts not in memory
        self.spent: Counter[str] = Counter()
        self.tune(turbo)

    def tune(self, turbo: Turbo | None) -> None:
        """Turns turbo mode on, off or to other parts of it, between two answers."""
        m = self.model
        self.turbo, self.trouble = turbo, ""
        if not (turbo and turbo.short):
            self.short = None
        elif self.short is None:
            self.short = short_list(self.folder)
        if self.draft:
            self.draft.shorten(self.short)
        # Fewer experts say as good things only with the better matrices.
        run = min(turbo.experts, m.top) if turbo and self.matrices else m.top
        self.quick = [{**L, "run": run} for L in m.L] if turbo else []
        if turbo and turbo.nearby:
            for L in self.quick:
                L["here"] = 1  # each pass puts there which ones are
        if turbo and turbo.trims:
            for L in self.quick:
                gate = L["gate"].astype(mx.bfloat16)
                L["gate4"] = list(mx.quantize(gate, group_size=64, bits=4))
            mx.eval(self.quick)
        if not (turbo and turbo.nonstop):
            self.stop_nonstop()
        elif not self.nonstop:
            try:
                self.nonstop = Nonstop(self.pool)
                m.asking = self.nonstop.kernels
                # What many layers work with is there at once, 0.25 GB: keep less of it afterwards.
                # That makes nothing slower.
                mx.set_cache_limit(int(32e6))
                if not self.same_without_stops():
                    self.stop_nonstop("it failed its test on this Mac")
            except OSError as error:
                self.stop_nonstop(f"it cannot be loaded ({error})")

    def stop_nonstop(self, trouble: str = "") -> None:
        self.trouble, self.failures = trouble, 0
        if self.nonstop:
            self.nonstop.give()
            self.nonstop.close()
            self.nonstop = None
            mx.set_cache_limit(int(256e6))

    def same_without_stops(self) -> bool:
        """Whether the model says the same to the last bit with and without `nonstop`. Few of the
        experts are in memory yet, so most come while the GPU is at work and waits for them."""
        plain, said = [{**L, "run": self.model.top} for L in self.model.L], list[Any]()
        for nonstop in (self.nonstop, None):
            state = self.state()
            for tokens in ([1, 2, 3, 4], [5]):
                carry = self.layers(tokens, state, quick=plain, nonstop=nonstop)
                out = self.fast["tell"](self.model.end, carry)[0]
                mx.eval(out)
                if nonstop and not self.ended():
                    return False
                said.append(np.array(out.astype(mx.float32)))
        return all(np.array_equal(a, b) for a, b in zip(said[:2], said[2:], strict=True))

    def ended(self, stop: bool = False) -> bool:
        """The end of a pass with `nonstop`: whether it went well."""
        assert self.nonstop
        good, missing, waited = self.nonstop.end(stop)
        self.spent["missing"] += missing
        self.spent["ssd"] += waited
        return good

    def held(self) -> list[tuple[int, int]]:
        """The experts in memory: layer and number. Another thread may ask."""
        nonstop = self.nonstop
        if nonstop and nonstop.taken:
            return [key for _, key in nonstop.held()]
        return list(self.pool.where)

    def close(self) -> None:
        """Ends the threads. The memory comes back when nothing holds this engine any more."""
        self.stop_nonstop()
        if self.keeper:
            self.keeper.close()
        self.pool.reader.close()
        self.threads.shutdown()
        mx.set_cache_limit(self.cache_limit)

    def state(self) -> State:
        return State(self.model.eos)

    def stream(
        self,
        ids: Sequence[int | Spot],
        state: State | None = None,
        count: int = 1 << 20,
        pick: Callable[[mx.array], mx.array] | None = None,
        processors: Sequence[Callable[[mx.array, mx.array], mx.array]] = (),
    ) -> Iterator[int]:
        """The words after `ids`, one token at a time, up to `count` or the model's end mark (which
        is not given). `ids` may hold pictures, see `pictures.place`; the last one is a word.
        `state` holds what was said before `ids`; give the same one again to go on.
        `pick` chooses a token from the log-probabilities (1, words), such as mlx_lm's make_sampler;
        without it the likeliest one is taken. `processors` change the logits (1, words) before
        that, given the tokens from `ids` on, such as mlx_lm's make_logits_processors."""
        state = state or self.state()
        m = self.model
        if self.extra and not self.draft:
            self.draft = Draft(self.extra, m, self.embed, self.matrices)
            self.draft.shorten(self.short)
        if draft := self.draft if self.extra else None:
            draft.start()
        with self.keeper or nullcontext():
            self.read_all(ids[:-1], state)
            seen, tokens, wide = self.numbers(ids), [*ids[-1:]], None
            ahead = 0  # words that were read, but not said yet
            quick = list[dict[str, Any]]()  # the last word of the prompt is read as the others

            def go_on(nonstop: Nonstop | None) -> tuple[list[mx.array], mx.array | None]:
                """The word after each of `tokens`, and what the drafts start from."""
                carry, wide = self.layers(tokens, state, quick=quick, nonstop=nonstop), None
                if draft:
                    out, wide = self.fast["tell"](m.end, carry)
                else:
                    out = self.fast["say"](m.end, carry)
                words = [
                    self.choose(out[:, i], [*seen, *guessed[:i]], pick, processors)
                    for i in range(len(tokens))
                ]
                mx.eval(words, wide)
                return words, wide

            try:
                while count > 0:
                    guessed = self.numbers(tokens[1:])
                    if quick and self.nonstop:
                        words, wide = self.without_stops(go_on, state)
                    else:
                        words, wide = go_on(None)
                    quick = self.quick
                    said = list[int]()
                    for i, word in enumerate(map(int, words)):
                        ahead = len(tokens) - 1 - i
                        if word in self.ends:
                            return
                        said.append(word)
                        yield word
                        count -= 1
                        if not count or (ahead and word != guessed[i]):
                            break
                    state.undo(ahead)
                    ahead = 0
                    seen += said
                    tokens = said[-1:]
                    if draft and count > 1:
                        tokens += draft.guess(said, wide[:, : len(said)])[: count - 1]
            finally:
                state.undo(ahead)

    def without_stops[T](self, go_on: Callable[[Nonstop | None], T], state: State) -> T:
        """A pass with `nonstop`; if it goes wrong, once more without."""
        if self.keeper:
            self.keeper.on.clear()  # the GPU has no gaps now
        mark = state.mark()
        try:
            out = go_on(self.nonstop)
        except BaseException:
            self.ended(stop=True)
            raise
        if self.ended():
            self.failures = 0
            return out
        state.back(mark)
        self.spent["again"] += 1
        self.failures += 1
        if self.failures == 3:  # in a row
            self.stop_nonstop("it went wrong three times")
            if self.keeper:
                self.keeper.__enter__()
        return go_on(None)

    def choose(
        self,
        out: mx.array,
        seen: list[int],
        pick: Callable[[mx.array], mx.array] | None,
        processors: Sequence[Callable[[mx.array, mx.array], mx.array]],
    ) -> mx.array:
        for process in processors:
            out = process(mx.array(seen), out)
        return pick(out - mx.logsumexp(out, axis=-1, keepdims=True)) if pick else mx.argmax(out)

    def numbers(self, tokens: Sequence[int | Spot]) -> list[int]:
        """The tokens as the vocabulary has them: all of a picture are the same."""
        return [self.picture_id if isinstance(t, Spot) else t for t in tokens]

    def show(self, tokens: Sequence[int | Spot], h: mx.array) -> mx.array:
        """Puts what is seen in the pictures where their tokens are."""
        spots: dict[Picture, list[tuple[int, int]]] = {}
        for i, token in enumerate(tokens):
            if isinstance(token, Spot):
                spots.setdefault(token.picture, []).append((i, token.at))
        path, config = self.sight
        if config is None or self.picture_id is None:
            raise ValueError("this model cannot see pictures")
        for picture, pairs in spots.items():
            if (seen := self.seen.get(picture)) is None:
                seen = see(path, config, picture)
            where, at = mx.array(pairs).T
            h[:, where] = seen[at].astype(h.dtype)
            self.seen = {} if pairs[-1][1] + 1 == len(picture) else {picture: seen}
        return h

    def read_all(
        self,
        ids: Sequence[int | Spot],
        state: State,
        stop: Callable[[], bool] = lambda: False,
    ) -> None:
        """Take in a text of any length, in pieces. Ends early when `stop` says so between two."""
        pieces = [ids[i : i + self.step] for i in range(0, len(ids), self.step)]
        for piece, coming in zip_longest(pieces, pieces[1:], fillvalue=()):
            if stop():
                return
            self.read(piece, state, answer=False, coming=coming)

    def read(
        self,
        tokens: Sequence[int | Spot],
        state: State,
        answer: bool = True,
        coming: Sequence[int | Spot] = (),
    ) -> mx.array | None:
        """Take in some tokens; returns (1, 1, words): how likely each word is to come next.
        `coming` are the tokens that will be read next: what the SSD has about them is fetched
        meanwhile."""
        carry = self.layers(tokens, state, coming)
        if answer:
            out = (self.fast if len(tokens) <= FEW else self.plain)["say"](self.model.end, carry)
            mx.async_eval(out)  # before the next read, which puts other experts into the pool
            return out
        mx.eval(carry)
        return None

    def layers(
        self,
        tokens: Sequence[int | Spot],
        state: State,
        coming: Sequence[int | Spot] = (),
        quick: Sequence[dict[str, Any]] = (),
        nonstop: Nonstop | None = None,
    ) -> list[mx.array]:
        """All but the end of `read`. `quick`: the layers, for turbo mode. With `nonstop` nothing is
        waited for: the caller evaluates the result and then asks `ended`."""
        m, S = self.model, len(tokens)
        self.run = quick[0]["run"] if quick else m.top  # experts for a token
        single = FIRST if self.turbo and self.turbo.trims else 0
        turn, bunch = None, list[Any]()
        if self.nonstop and not nonstop:
            self.nonstop.give()
        few, each = S <= FEW, 1 < S <= FEW
        steps: dict[int, list[mx.array]] = {}
        state.steps = None  # 30 MB a token, to go before the new ones come
        do = self.fast if few else self.plain
        numbers, at, places = self.numbers(tokens), mx.array(state.at), state.places
        shown = any(isinstance(t, Spot) for t in tokens)
        last = [*state.last, *numbers][-2:]
        rows = groups(numbers, state.last, m.eos, self.odd, self.sizes)
        early, words = self.early or (None, None)
        if words is None or not np.array_equal(early, rows):
            words = self.words.start(rows)
        self.early = None
        h = self.embed.start(np.array(numbers)[:, None])()
        if shown:
            h = self.show(tokens, h)
        if shown or places is not None:
            new, state.at = positions(tokens, state.at)
            if places is None:
                places = np.tile(np.arange(state.n, dtype=np.int32), (3, 1))
            state.places = places = np.concatenate([places, new], axis=1)
            at = mx.array(new) if shown else at
        else:
            state.at += S
        carry, later = [mx.tile(h, (1, 1, m.streams))], None
        tails = h  # of the word groups, soon
        every = quick or m.L
        if nonstop:
            # else MLX would first turn the scales of all experts into the other type, and does not
            # know that this must wait for the experts
            assert h.dtype == self.pool.arrays[1].dtype
            turn = nonstop.begin(S, self.run, CLEAR if self.guess else math.inf)
        for i, L in enumerate(every):
            if nonstop:
                L = {**L, "ask": [nonstop.box, turn, nonstop.numbers[i]]}
            elif "here" in L:
                L = {**L, "here": self.pool.here(i)}
            if i == m.words_at:
                tail = (
                    mx.zeros((1, 3 * m.gap, carry[0].shape[-1]), h.dtype)
                    if state.words is None
                    else state.words
                )
                *carry, tails = do["words"](m.W, carry, words(), tail)
                state.words = tails[:, -3 * m.gap :] if each else tails
                if coming:
                    rows = groups(self.numbers(coming), last, m.eos, self.odd, self.sizes)
                    self.early = rows, self.words.start(rows)
            after, s = every[min(i + 1, m.layers - 1)], state.layers.get(i)
            if m.attention[i]:
                *asked, open_, h, back = do["look"](carry, L, at)
                s = state.layers.setdefault(i, [None, None, None, None, 0, None])
                out = do["attend"](
                    L, after, m.recall(L, s, state.n, *asked, places), open_, h, back
                )
                also = [a for a in s[:4] if a is not None]
            else:
                if s is None:
                    s = [
                        mx.zeros((1, 3, 2 * m.hk * 128 + m.hv * m.dv), h.dtype),
                        mx.zeros((1, m.hv, m.dv, 128)),
                    ]
                *out, tail, memory = do["recurrent"](carry, L, after, *s)
                also = [tail, memory]
                if each:
                    steps[i] = also
                    also = [*also, tail[:, -3:], memory[-1:]]
                state.layers[i] = also[-2:]
            ids, h, back, shared, x, share, guess = out
            if nonstop:
                carry = [h, back, shared, x, share, guess]  # the last are the slots
                bunch += also
                if i < single or i % BUNCH == BUNCH - 1:
                    mx.async_eval(bunch, carry)
                    bunch = []
                carry += self.pool.arrays
                continue
            mx.async_eval(ids)  # this first: the CPU waits for it
            if later is not None:
                # the last guess is long ready, and the GPU has work: look at it now
                self.expect(i, later)
            ahead = [guess] if few and self.guess and i + 1 < m.layers else []
            mx.async_eval(h, back, shared, x, share, also, ahead)
            t = now()
            chosen = np.array(ids)
            self.spent["gpu"] += now() - t
            if few:
                slots, later = self.bring(i, chosen, *ahead)
                carry = [h, back, shared, x, share, slots, *self.pool.arrays]
            else:
                carry = [h, back, shared, self.many(i, x, share, chosen)]
        state.steps = (numbers, state.last, tails, steps) if each else None
        state.n, state.last = state.n + S, last
        return carry

    def bring(
        self, layer: int, chosen: np.ndarray, guess: mx.array | None = None
    ) -> tuple[mx.array, mx.array | None]:
        """A few tokens: their experts into the pool. If some are missing there is time to look at
        the guess for the next layer; if not, it is given back, so that the GPU need not wait."""
        experts = chosen.ravel().tolist()
        slots, missing = self.pool.place(layer, experts)
        if missing and guess is not None:
            guess = self.expect(layer + 1, guess)
        t = now()
        self.pool.wait(layer, experts)
        self.spent["ssd"] += now() - t
        self.spent["missing"] += missing
        self.pool.tidy()
        return mx.array(np.array(slots, np.uint32).reshape(chosen.shape)), guess

    def expect(self, layer: int, guess: mx.array) -> None:
        """Read what a layer will probably choose, behind everything that is needed now: those of
        the first 8 that are clearly ahead of the ninth. The others are right only half of the time.
        Without them the SSD reads a quarter less, and the answers are about as fast."""
        top, scores = self.run, np.array(guess)[0]
        best = np.argpartition(-scores, top, axis=-1)[:, : top + 1]
        found = np.take_along_axis(scores, best, axis=-1)
        clear = found > found.min(axis=-1, keepdims=True) + CLEAR
        self.pool.place(layer, best[clear].tolist(), priority=1)

    def many(self, layer: int, x: mx.array, share: mx.array, chosen: np.ndarray) -> mx.array:
        """Many tokens: their experts' answers, weighed and added up. Rows are sorted by expert."""
        m, pool, (_, S, top) = self.model, self.pool, chosen.shape
        flat = chosen.ravel()
        used, uses = np.unique(flat, return_counts=True)
        used = used[np.argsort(-uses, kind="stable")].tolist()
        t, long = now(), S >= DESK
        if long:
            pool.desk(layer, used)
            if S >= AHEAD and layer + 1 < m.layers:
                pool.desk(layer + 1, list(range(pool.experts)), priority=1)
            bank, where = pool.take(layer, used), np.arange(pool.experts)
        else:
            bank, where = pool.arrays, np.zeros(pool.experts, np.int64)
            where[used] = pool.place(layer, used)[0]
            pool.wait(layer, used)
        self.spent["ssd"] += now() - t
        order = np.argsort(flat, kind="stable")
        back = np.empty(len(order), np.uint32)
        back[order] = np.arange(len(order), dtype=np.uint32)
        rows = x.reshape(S, 1, -1)[mx.array(order // top)]
        out = m.experts(rows, mx.array(where[flat[order]].astype(np.uint32)), bank, ordered=True)
        out = m.weigh(out, mx.array(back), share)
        if long:
            mx.eval(out)
            pool.keep(layer, used)
        return out
