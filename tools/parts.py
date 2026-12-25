"""What does the GPU spend a word on, and what does stopping at every layer add? Nothing is read here: every expert number
points at some expert that is already in memory (the words are nonsense, the work is the same).
run.sh parts.py   writes out/parts.json"""

import json
import statistics as st
from time import perf_counter as now

import mlx.core as mx
import numpy as np

import timeline as T

E, here = T.E, T.here
engine = E.Engine(T.MODEL)
m, pool = engine.model, engine.pool
state = engine.state()
engine.read(list(range(1000, 1200)), state, answer=False)
slots = [mx.array(np.random.default_rng(i).permutation(pool.slots)[: pool.experts].astype(np.uint32)) for i in range(m.layers)]
h = mx.random.normal((1, 1, m.d * m.streams)).astype(mx.bfloat16)
x, share, some = h[..., : m.d] + 0, mx.full((1, 1, m.top), 1 / m.top), mx.array([[[3, 40, 77, 100, 150, 180, 201, 250]]])
table = mx.random.normal((1, 1, m.W[0][0].shape[1] * 8)).astype(mx.bfloat16)
mx.eval(h, x, share, some, slots, table)
mix, choose = m.mix, m.choose
one = mx.ones((1, 1, m.streams), mx.bfloat16)


def layers(body: bool, kinds: tuple = (True, False)):
    """All layers in one go; body: only what looks back, without mixers, router and shared expert."""
    if body:
        m.mix, m.choose = lambda w, y: (y[..., : m.d], one), lambda L, after, y: [y]
    y, extra = h, []
    try:
        for i, L in enumerate(m.L):
            if m.attention[i] not in kinds:
                continue
            s = state.layers[i]
            if m.attention[i]:
                *asked, open_, z, back = m.look([y], L, mx.array(200))
                y = m.attend(L, L, m.recall(L, list(s), 200, *asked), open_, z, back)[0]
            else:
                y, *more = m.recurrent([y], L, L, *s)
                extra += more
    finally:
        m.mix, m.choose = mix, choose
    return [y, *extra]


def chain(start, steps):
    for f in steps:
        start = start + f(start)
    return start


def mixer(w, y):
    a, back = m.mix(w, y)
    return (a[..., None, :] * back[..., None]).reshape(y.shape)


def router(L, y):
    logits = y.astype(mx.float32) @ L["gate"].T
    ids = mx.argpartition(-logits, m.top - 1, axis=-1)[..., : m.top]
    return (mx.softmax(mx.take_along_axis(logits, ids, axis=-1), axis=-1).sum(axis=-1, keepdims=True) + 0 * ids.sum(axis=-1, keepdims=True)).astype(y.dtype)


def shared(L, y):
    gate, up, weigh, _ = mx.split(E.Qwen4.mix.__globals__["times"](y, L["shared"][0]), [m.hidden, 2 * m.hidden, 2 * m.hidden + 1], axis=-1)
    return mx.sigmoid(weigh) * E.Qwen4.mix.__globals__["times"](mx.sigmoid(gate) * gate * up, L["shared"][1])


def whole(guess: bool):
    """A word with everything in one go: no stop at any layer."""
    y, keep = [h], []
    for i, L in enumerate(m.L):
        after, s = m.L[min(i + 1, m.layers - 1)], state.layers[i]
        if i == m.words_at:
            *y, tail = engine.fast["words"](m.W, y, table, state.words)
            keep.append(tail)
        if m.attention[i]:
            *asked, open_, z, back = engine.fast["look"](y, L, mx.array(200))
            out = engine.fast["attend"](L, after, m.recall(L, list(s), 200, *asked), open_, z, back)
        else:
            *out, tail, memory = engine.fast["recurrent"](y, L, after, *s)
            keep += [tail, memory]
        ids, z, back, sh, xx, sha, g = out
        if guess:
            keep.append(g)
        y = [z, back, sh, xx, sha, slots[i][ids], *pool.arrays]
    return [mx.argmax(engine.fast["say"](m.end, y)), *keep]


PARTS = {
    "nothing": lambda: x + 1,
    "recurrent": lambda: layers(True, (False,)),
    "attention": lambda: layers(True, (True,)),
    "mixers": lambda: chain(h, [lambda y, w=L[k]: mixer(w, y) for L in m.L for k in ("mix", "mix2")]),
    "router": lambda: chain(x, [lambda y, L=L: router(L, y) for L in m.L]),
    "experts": lambda: chain(x, [lambda y, i=i: (m.experts(mx.expand_dims(y, (-2, -3)), slots[i][some], pool.arrays).squeeze(-2) * share[..., None]).sum(axis=-2).astype(y.dtype) for i in range(m.layers)]),
    "shared": lambda: chain(x, [lambda y, L=L: shared(L, y) for L in m.L]),
    "table": lambda: m.words(m.W, [h], table, state.words),
    "last": lambda: mx.argmax(m.say(m.end, [h])),
    "whole, no guess": lambda: whole(False),
    "whole": lambda: whole(True),
}  # fmt: skip


def stops(state):
    """The engine's own way, but every expert is there at once."""
    int(mx.argmax(engine.read([1234], state)[:, -1]))


def bring(layer, chosen, guess=None):
    return slots[layer][mx.array(chosen)], None


real, rows = engine.bring, {k: [] for k in [*PARTS, "stops"]}
wall = {k: [] for k in rows}
with engine.keeper:
    for turn in range(30):
        for name in rows:
            mx.synchronize()
            first, t = T.gpu.taken(), now()
            if name == "stops":
                engine.bring = bring
                other = engine.state()
                other.__dict__.update(state.__dict__, layers={k: list(v) for k, v in state.layers.items()}, last=list(state.last))
                stops(other)
                engine.bring = real
            else:
                mx.eval(PARTS[name]())
            wall[name].append(1e3 * (now() - t))
            mx.synchronize()
            s = T.spans(first)
            u = T.union(np.column_stack([s[:, 1], s[:, 2], np.zeros(len(s))]))
            rows[name].append(1e3 * float((u[:, 1] - u[:, 0]).sum()))
base = float(np.percentile(rows["nothing"][3:], 25))  # the usual length, without what the screen takes now and then
out = {k: {"gpu": round(float(np.percentile(v[3:], 25)) - (base if k not in ("whole", "stops", "whole, no guess") else 0), 2), "wall": round(st.median(wall[k][3:]), 2), "median": round(st.median(v[3:]), 2)} for k, v in rows.items()}
for k, v in out.items():
    print(f"{k:18s} GPU {v['gpu']:6.2f} ms (median {v['median']:6.2f})   wall {v['wall']:6.2f} ms")
print("sum of the parts", round(sum(v["gpu"] for k, v in out.items() if k not in ("nothing", "whole", "whole, no guess", "stops")), 1))
(here / "out/parts.json").write_text(json.dumps(out))
