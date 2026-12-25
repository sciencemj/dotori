"""Where does the time of a word go? Puts two timelines on one clock: when the GPU worked for this process
(gpu_spans.m), and what the engine's own thread was doing. Every moment then has exactly one cause, so the parts add up
to the whole. The small work that only keeps the GPU at full speed (`Keeper`) does not count: then the GPU is idle.   run.sh timeline.py [words] [guess]   writes out/timeline.json"""

import ctypes
import json
import os
import subprocess
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter as now

import mlx.core as mx
import numpy as np
from mlx_lm.utils import load_tokenizer

import dotori.engine as E
import clock
from bench import MODEL, PROMPTS

here = Path(__file__).parent
(here / "out").mkdir(exist_ok=True)
lib = here / "out/gpu_spans.dylib"
subprocess.check_call(["clang", "-O2", "-fobjc-arc", "-dynamiclib", "-framework", "Metal", "-framework", "Foundation", here / "gpu_spans.m", "-o", lib])
gpu = ctypes.CDLL(str(lib))
gpu.all.restype = ctypes.POINTER(ctypes.c_double)
assert gpu.start()


small = set()  # threads whose work does not count


def spans(first: int) -> np.ndarray:
    all_ = np.ctypeslib.as_array(gpu.all(), (gpu.taken(), 4))[first:]
    return all_[~np.isin(all_[:, 3], list(small)), :3]


did, reads, asked, own = [], [], {}, []  # (what, from, to) of the engine's thread; the SSD's reads; when each was asked for; each layer's experts


def timed(what, f):
    def g(*a, **k):
        if threading.current_thread() is not threading.main_thread():  # Keeper's
            return f(*a, **k)
        t = now()
        try:
            return f(*a, **k)
        finally:
            did.append((what(*a) if callable(what) else what, t, now()))
    return g


class Seen:
    """A module with some of its functions replaced, for the engine only."""

    def __init__(self, module, **new):
        self.__dict__.update(new, _module=module)

    def __getattr__(self, name):
        return getattr(self._module, name)


def read(fd, views, offset):
    t = now()
    got = os.preadv(fd, views, offset)
    reads.append((offset, t, now()))
    return got


turn = [0]


def submit(*a):
    turn[0] += 1
    return "submit 1" if turn[0] % 2 else "submit 2"


kinds = {mx.uint32: "wait for choice", mx.float32: "wait for guess"}
E.os = Seen(os, preadv=read)
E.mx = Seen(mx, async_eval=timed(submit, mx.async_eval))
E.np = Seen(np, array=lambda a, *k: timed(kinds[a.dtype], np.array)(a, *k) if isinstance(a, mx.array) else np.array(a, *k))


def watch(e: E.Engine) -> None:
    pool, add = e.pool, e.pool.reader.add
    if e.keeper:
        small.add(e.keeper.thread.native_id)

    def ask(views, offset, priority=0):
        asked[offset] = (now(), priority)
        return add(views, offset, priority)

    def place(layer, experts, priority=0, f=pool.place):
        if priority:
            guessed.update((layer, x) for x in experts if (layer, x) not in pool.where)
        else:
            kind = Counter()
            for x in experts:
                key = (layer, x)
                if key not in pool.where:
                    kind["not guessed"] += 1
                elif key in pool.loading and not pool.loading[key].ready.is_set():
                    kind["guessed, still coming"] += 1
                else:
                    kind["guessed, in time" if key in guessed else "in memory"] += 1
            own.append((now(), layer, dict(kind)))
            wrong.append(sum(1 for k in guessed if k[0] == layer and k[1] not in experts))
            guessed.difference_update([k for k in guessed if k[0] == layer])
        return f(layer, experts, priority)

    pool.reader.add, pool.place, pool.wait = ask, timed("place", place), timed(lambda layer, experts: "wait for SSD" if len(experts) > 1 else "python", pool.wait)


guessed, wrong = set(), []


def union(s: np.ndarray) -> np.ndarray:
    """Overlapping stretches cut so that each moment belongs to the buffer that began first."""
    out, end = [], 0.0
    for a, b, k in s[np.argsort(s[:, 0])]:
        if b > end:
            out.append((max(a, end), b, k))
            end = b
    return np.array(out)


def screen(buffers: np.ndarray, words: int, waits: np.ndarray) -> dict:
    """How much longer the GPU took because it also draws the screen (ms a word). Every word is the same steps, so each
    step has a usual length. What comes on top gathers in one short stretch of every screen refresh; what is spread
    evenly over the refresh is ordinary jitter and not counted. The same for `waits`, (middle, seconds) of the times the
    GPU stood still although it had been given work."""
    per = round(len(buffers) / words)
    b = buffers[-per * (len(buffers) // per) :]
    long = ((b[:, 1] - b[:, 0]) * 1e3).reshape(-1, per)
    usual = np.broadcast_to(np.percentile(long, 25, axis=0), long.shape).ravel()
    extra, mid = (long.ravel() - usual).clip(0), b.mean(axis=1) - b[0, 0]
    turns = {hz: abs((extra * np.exp(-2j * np.pi * hz * mid)).sum()) / extra.sum() for hz in np.arange(59, 61, 0.01)}  # 120 Hz screens too: every second one
    hz = max(turns, key=turns.get)
    bins = lambda w, at=mid: np.histogram(at * hz % 1, 20, (0, 1), weights=w)[0]  # noqa: E731
    more, work = bins(extra), bins(usual)
    more -= np.median(more / work) * work
    held = bins(waits[:, 1] * 1e3, waits[:, 0] - b[0, 0])
    held = (held - np.median(held)).clip(0)
    return {"held up": float(held.sum() / len(long)), "from": float(b[0, 0]), "when": [int(i) for i in np.nonzero(more + held > 0.2 * (more + held).max())[0]], "hz": float(hz), "strength": float(turns[hz]), "ms": float(more.clip(0).sum() / len(long)), "usual": float(usual.sum() / len(long)), "all": float(long.sum() / len(long))}


def analyse(t0: float, t1: float, words: int, buffers: np.ndarray, marks: list) -> dict:
    mine = sorted((a, b, w) for w, a, b in did if t0 <= a < t1)
    starts, ends, what = np.array([m[0] for m in mine]), np.array([m[1] for m in mine]), [m[2] for m in mine]

    def doing(t):
        i = np.searchsorted(starts, t, "right") - 1
        return what[i] if i >= 0 and t < ends[i] else "python"

    # Which call handed a buffer over says what is in it: 1 = up to the choice of experts, 2 = the rest of the layer.
    kind = np.array([{"submit 1": 1, "submit 2": 2}.get(doing(b[0]), 3) for b in buffers], float)
    busy = union(np.column_stack([buffers[:, 1], buffers[:, 2], kind]))
    busy = busy[(busy[:, 1] > t0) & (busy[:, 0] < t1)]
    edges = np.unique(np.clip(np.concatenate([[t0, t1], starts, ends, busy[:, 0], busy[:, 1]]), t0, t1))
    table, strips, bounds = defaultdict(float), defaultdict(list), [t0, *marks]
    for a, b in zip(edges[:-1], edges[1:]):
        mid = (a + b) / 2
        i = np.searchsorted(busy[:, 0], mid, "right") - 1
        on = int(busy[i, 2]) if i >= 0 and mid < busy[i, 1] else 0
        table[f"{('GPU idle', 'GPU to the choice', 'GPU rest of layer', 'GPU last word')[on]} | {doing(mid)}"] += (b - a) * 1e3 / words
        cause = 0 if on else {"wait for SSD": 1, "wait for choice": 3, "wait for guess": 3}.get(doing(mid), 2)
        strip = strips[int(np.searchsorted(bounds, mid)) - 1]
        if strip and strip[-1][2] == cause and a - strip[-1][1] < 1e-9:
            strip[-1][1] = b
        else:
            strip.append([a, b, cause])
    inside = (buffers[:, 0] >= t0) & (buffers[:, 0] < t1)
    got = [(asked[o], a, b) for o, a, b in reads if t0 <= a < t1]
    mine_reads = [(b - a) * 1e3 for (t, p), a, b in got if p == 0]
    waits = np.array([(b - a) * 1e3 for w, a, b in did if w == "wait for SSD" and t0 <= a < t1])
    layers = [(k, w) for (t, _, k), w in zip(own, wrong) if t0 <= t < t1]
    fate = Counter()
    for k, _ in layers:
        fate.update(k)
    by = defaultdict(list)
    for (t, layer, k), w in zip([o for o in own if t0 <= o[0] < t1], waits):
        lack, late = k.get("not guessed", 0), k.get("guessed, still coming", 0)
        by[f"{min(lack, 4)} not guessed" if lack else "guess late" if late else "all there"].append(float(w))
    per_layer = [float(waits[i::40].mean()) for i in range(40)] if len(waits) % 40 == 0 else []
    totals = np.array([[sum(b - a for a, b, c in strips[w] if c == k) * 1e3 for k in range(4)] for w in range(words)])
    usual = int(np.abs(totals - totals.mean(axis=0)).sum(axis=1).argmin())  # the most ordinary word, to draw
    still = np.array([((a + b) / 2, b - a) for strip in strips.values() for a, b, c in strip if c == 3])
    drawn = screen(buffers[inside][:, 1:], words, still)
    grid = np.arange(int((bounds[usual] - drawn["from"]) * drawn["hz"]) - 1, int((bounds[usual + 1] - drawn["from"]) * drawn["hz"]) + 2)
    refresh = [[((k + i / 20) / drawn["hz"] + drawn["from"] - bounds[usual]) * 1e3, 1e3 / 20 / drawn["hz"]] for k in grid for i in drawn["when"]]
    return {
        "refresh": refresh, "strip": [[round((a - bounds[usual]) * 1e3, 3), round((b - a) * 1e3, 3), c] for a, b, c in strips[usual]], "screen": drawn,
        "ms": (t1 - t0) * 1e3 / words, "table": dict(table), "buffers": float(inside.sum() / words),
        "start delay": float(np.median((buffers[inside, 1] - buffers[inside, 0]) * 1e3)),
        "experts": {k: v / words for k, v in fate.items()}, "wrong guesses": sum(w for _, w in layers) / words,
        "reads": {"own": len(mine_reads) / words, "guessed": (len(got) - len(mine_reads)) / words,
                  "ms each own": float(np.median(mine_reads)), "ms queue own": float(np.median([(a - t) * 1e3 for (t, p), a, _ in got if p == 0])),
                  "ms each guessed": float(np.median([(b - a) * 1e3 for (t, p), a, b in got if p]) if len(got) > len(mine_reads) else 0)},
        "wait by missing": {k: [len(v) / words, float(np.mean(v))] for k, v in sorted(by.items())}, "wait per layer": per_layer,
    }  # fmt: skip


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    engine, tok, out = E.Engine(MODEL), load_tokenizer(MODEL), {}
    if len(sys.argv) > 2:
        engine.guess = eval(sys.argv[2])
    watch(engine)
    for name, text in PROMPTS.items():
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False)
        words = engine.stream(ids, count=count + 10)
        for _ in range(10):  # the first words still fill the pool
            next(words)
        for x in (did, reads, own, wrong):
            x.clear()
        turn[0], first, speed, t0 = 0, gpu.taken(), clock.sample(), now()
        marks = [now() for _ in words]
        n, t1 = len(marks), marks[-1]
        mhz, on = clock.mhz(clock.steps(speed, clock.sample()))
        mx.synchronize()
        out[name] = r = analyse(t0, t1, n, spans(max(0, first - 4)), marks) | {"mhz": mhz, "words": n}
        print(f"\n{name}: {1e3 / r['ms']:.1f} words/s, {r['ms']:.1f} ms a word, {r['buffers']:.0f} GPU buffers, GPU at {mhz:.0f} MHz")
        idle = {k: v for k, v in r["table"].items() if k.startswith("GPU idle")}
        print(f"   GPU idle: {100 * sum(idle.values()) / r['ms']:.1f}% of the time, most of it while: {max(idle, key=idle.get).split(' | ')[1]}")
        for k, v in sorted(r["table"].items(), key=lambda x: -x[1]):
            if v > 0.05:
                print(f"   {k:45s} {v:6.2f} ms {100 * v / r['ms']:5.1f}%")
        print("  ", {k: ({a: round(b, 2) if isinstance(b, float) else [round(x, 2) for x in b] for a, b in v.items()} if isinstance(v, dict) else round(v, 3)) for k, v in r.items() if k in ("screen", "experts", "wrong guesses", "reads", "wait by missing", "start delay")})
    (here / f"out/timeline{'' if engine.guess else '_noguess'}.json").write_text(json.dumps(out))
