"""The arithmetic of Qwen4-35B-A3B for one text at a time, cut where the experts come in.

A layer is: mix the four streams into one, look back (30 layers keep a running memory, 10 use
attention), mix again, and let a router choose 8 of 256 experts. The engine (engine.py) has
to fetch those from the SSD, so everything between two choices is one function here (`recurrent`,
`look` + `attend`), which MLX compiles into a few GPU steps. Matrices that multiply the same input
are stored as one, which gives the same numbers in a third of the steps."""

# MLX leaves many of its types open, and on Linux, where CI checks them, it is not installed.
# The rest of this module is strict.
# pyright: reportMissingImports=false, reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUnknownParameterType=false, reportUnknownLambdaType=false

import copy
import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from dotori.blocks import choose
from dotori.turbo import BONUS, OVER

EPS = 1e-6
FEW = 4  # up to so many tokens at once some can be taken back: words that were only drafted

# One value row of the memory (128 numbers) is shared by 4 threads: a SIMD group of 32 does 8 rows.
MEMORY: Any = mx.fast.metal_kernel(
    name="qwen4_memory",
    input_names=["q", "k", "v", "keep", "learn", "old", "steps"],
    output_names=["y", "now"],
    header="""
        // Pairs of pairs: the order decides the rounding.
        inline float total(thread const float* p) {
            float a = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
            a += metal::simd_shuffle_xor(a, 1);
            return a + metal::simd_shuffle_xor(a, 2);
        }
    """,
    source="""
        const uint lane = thread_index_in_simdgroup, quarter = (lane & 3) * 32;
        const uint head = thread_position_in_grid.z, row = thread_position_in_grid.y * 8 + lane / 4;
        const uint from = head / (HV / HK) * 128 + quarter;
        const uint at = (head * DV + row) * 128 + quarter;
        float s[32], part[8];
        for (uint i = 0; i < 32; i++) s[i] = old[at + i];
        for (uint t = 0; t < uint(steps); t++) {
            const device auto* qt = q + t * HK * 128 + from;
            const device auto* kt = k + t * HK * 128 + from;
            const float g = keep[t * HV + head];
            for (uint p = 0; p < 8; p++) {
                float a = 0;
                for (uint i = p * 4; i < p * 4 + 4; i++) {
                    s[i] = s[i] * g;
                    a += s[i] * float(kt[i]);
                }
                part[p] = a;
            }
            const float want = float(v[(t * HV + head) * DV + row]);
            const float d = (want - total(part)) * float(learn[t * HV + head]);
            for (uint p = 0; p < 8; p++) {
                float a = 0;
                for (uint i = p * 4; i < p * 4 + 4; i++) {
                    s[i] = s[i] + float(kt[i]) * d;
                    a += s[i] * float(qt[i]);
                }
                part[p] = a;
            }
            const float out = total(part);
            if ((lane & 3) == 0) y[(t * HV + head) * DV + row] = T(out);
            if (!EACH && t + 1 < uint(steps)) continue;
            for (uint i = 0; i < 32; i++) now[(EACH ? t * HV * DV * 128 : 0) + at + i] = s[i];
        }
    """,
)


# Four numbers of a key or value as they are stored, before scale and bias.
FOUR = """
        template <int BITS, int D, typename W>
        inline float4 four(const device W* w, uint row, uint i) {
            if constexpr (BITS == 16) {
                const device W* x = w + row * D + i * 4;
                return float4(x[0], x[1], x[2], x[3]);
            } else if constexpr (BITS == 8) {
                return float4(as_type<uchar4>(w[row * (D / 4) + i]));
            } else {
                const uint x = w[row * (D / 8) + i / 2] >> (i % 2 * 16);
                return float4(uint4(x, x >> 4, x >> 8, x >> 12) & 15);
            }
        }
"""

# The start of a thread group that compares one question with MANY tokens for the heads that share
# keys and values: the question, and the sum of each 64 of its numbers, which the bias is for.
ASK = """
        threadgroup float4 Q[HEADS][FOURS];
        threadgroup float all[HEADS][GROUPS], score[HEADS][MANY], high[HEADS][THREADS / 32];
        for (uint i = me; i < HEADS * FOURS; i += THREADS) {
            const uint h = i / FOURS, p = i % FOURS;
            const device auto* x = q + ((kv * HEADS + h) * S + ask) * D + p * 4;
            Q[h][p] = scale * float4(x[0], x[1], x[2], x[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = me; i < HEADS * GROUPS; i += THREADS) {
            float4 a = 0;
            for (uint p = 0; p < 16; p++) a += Q[i / GROUPS][i % GROUPS * 16 + p];
            all[i / GROUPS][i % GROUPS] = a.x + a.y + a.z + a.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
"""

# Attention where every question reads only its own blocks of 4 tokens, from the keys and values as
# they are stored. So it takes the same time after any text, and no memory on the way. A thread
# group has one question for the heads that share keys and values. It takes 512 tokens at a time:
# first each thread compares some of them with the question, then each adds up 4 of the numbers of
# the answer, together with another one that takes every second token.
READ: Any = mx.fast.metal_kernel(
    name="qwen4_read",
    input_names=["q", "k", "ks", "kb", "v", "vs", "vb", "blocks", "start", "scale"],
    output_names=["y"],
    header=FOUR,
    source="""
        constexpr uint FOURS = D / 4, GROUPS = D / 64, THREADS = 2 * FOURS, MANY = 512;
        const uint me = thread_position_in_threadgroup.x, half_ = me / FOURS, mine = me % FOURS;
        const uint ask = threadgroup_position_in_grid.y, kv = threadgroup_position_in_grid.z;
        const uint S = q_shape[2], M = blocks_shape[1], first = kv * k_shape[2];
        const int at = int(start) + int(ask);
"""
    + ASK
    + """        float top[HEADS], sum[HEADS];
        float4 out[HEADS];
        for (uint h = 0; h < HEADS; h++) {
            top[h] = -INFINITY;
            sum[h] = 0;
            out[h] = 0;
        }
        for (uint c = 0; c < M * 4; c += MANY) {
            const uint count = min(MANY, M * 4 - c);
            float most[HEADS];
            for (uint h = 0; h < HEADS; h++) most[h] = -INFINITY;
            for (uint t = me; t < count; t += THREADS) {
                const uint token = blocks[ask * M + (c + t) / 4] * 4 + (c + t) % 4;
                const bool there = int(token) <= at;
                float a[HEADS];
                for (uint h = 0; h < HEADS; h++) a[h] = there ? 0 : -INFINITY;
                for (uint g = 0; there && g < GROUPS; g++) {
                    const uint row = first + token;
                    float b[HEADS];
                    for (uint h = 0; h < HEADS; h++) b[h] = 0;
                    for (uint p = g * 16; p < g * 16 + 16; p++) {
                        const float4 x = four<BITS, D>(k, row, p);
                        for (uint h = 0; h < HEADS; h++) b[h] += dot(Q[h][p], x);
                    }
                    float s = 1, z = 0;
                    if (BITS < 16) {
                        s = float(ks[row * GROUPS + g]);
                        z = float(kb[row * GROUPS + g]);
                    }
                    for (uint h = 0; h < HEADS; h++) a[h] += s * b[h] + z * all[h][g];
                }
                for (uint h = 0; h < HEADS; h++) {
                    score[h][t] = a[h];
                    most[h] = max(most[h], a[h]);
                }
            }
            for (uint h = 0; h < HEADS; h++) high[h][me / 32] = simd_max(most[h]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint h = 0; h < HEADS; h++) {
                float x = top[h];
                for (uint i = 0; i < THREADS / 32; i++) x = max(x, high[h][i]);
                if (x > top[h]) {
                    const float less = sum[h] > 0 ? fast::exp(top[h] - x) : 0;
                    sum[h] *= less;
                    out[h] *= less;
                    top[h] = x;
                }
            }
            for (uint t = half_; t < count; t += 2) {
                if (score[0][t] == -INFINITY) continue;
                const uint row = first + blocks[ask * M + (c + t) / 4] * 4 + (c + t) % 4;
                float4 x = four<BITS, D>(v, row, mine);
                if (BITS < 16) {
                    const uint g = row * GROUPS + mine / 16;
                    x = x * float(vs[g]) + float(vb[g]);
                }
                for (uint h = 0; h < HEADS; h++) {
                    const float w = fast::exp(score[h][t] - top[h]);
                    sum[h] += w;
                    out[h] += w * x;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint h = 0; half_ && h < HEADS; h++) {
            Q[h][mine] = out[h];
            if (mine == 0) all[h][0] = sum[h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 0; !half_ && h < HEADS; h++) {
            const float4 x = (out[h] + Q[h][mine]) / (sum[h] + all[h][0]);
            device auto* to = y + ((kv * HEADS + h) * S + ask) * D + mine * 4;
            for (uint i = 0; i < 4; i++) to[i] = T(x[i]);
        }
    """,
)

# The same for the few questions of a pass. READ has a thread group a question, too few to keep the
# GPU busy: here each takes MANY of its tokens, and JOIN puts the parts together. That needs memory
# for each part, so it is not for many questions. `stat`: a part's highest score, and the sum of its
# weights.
READ_PART: Any = mx.fast.metal_kernel(
    name="qwen4_read_part",
    input_names=["q", "k", "ks", "kb", "v", "vs", "vb", "blocks", "start", "scale"],
    output_names=["out", "stat"],
    header=FOUR,
    source="""
        constexpr uint FOURS = D / 4, GROUPS = D / 64, THREADS = 2 * FOURS;
        const uint me = thread_position_in_threadgroup.x, half_ = me / FOURS, mine = me % FOURS;
        const uint part = threadgroup_position_in_grid.x, parts = threadgroups_per_grid.x;
        const uint ask = threadgroup_position_in_grid.y, kv = threadgroup_position_in_grid.z;
        const uint S = q_shape[2], M = blocks_shape[1], first = kv * k_shape[2];
        const uint from = part * MANY, count = min(uint(MANY), M * 4 - from);
        const int at = int(start) + int(ask);
    """
    + ASK
    + """
        float most[HEADS];
        for (uint h = 0; h < HEADS; h++) most[h] = -INFINITY;
        for (uint t = me; t < count; t += THREADS) {
            const uint token = blocks[ask * M + (from + t) / 4] * 4 + t % 4;
            const bool there = int(token) <= at;
            float a[HEADS];
            for (uint h = 0; h < HEADS; h++) a[h] = there ? 0 : -INFINITY;
            for (uint g = 0; there && g < GROUPS; g++) {
                const uint row = first + token;
                float b[HEADS];
                for (uint h = 0; h < HEADS; h++) b[h] = 0;
                for (uint p = g * 16; p < g * 16 + 16; p++) {
                    const float4 x = four<BITS, D>(k, row, p);
                    for (uint h = 0; h < HEADS; h++) b[h] += dot(Q[h][p], x);
                }
                float s = 1, z = 0;
                if (BITS < 16) {
                    s = float(ks[row * GROUPS + g]);
                    z = float(kb[row * GROUPS + g]);
                }
                for (uint h = 0; h < HEADS; h++) a[h] += s * b[h] + z * all[h][g];
            }
            for (uint h = 0; h < HEADS; h++) {
                score[h][t] = a[h];
                most[h] = max(most[h], a[h]);
            }
        }
        for (uint h = 0; h < HEADS; h++) high[h][me / 32] = simd_max(most[h]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float top[HEADS], sum[HEADS];
        float4 o[HEADS];
        for (uint h = 0; h < HEADS; h++) {
            top[h] = -INFINITY;
            for (uint i = 0; i < THREADS / 32; i++) top[h] = max(top[h], high[h][i]);
            sum[h] = 0;
            o[h] = 0;
        }
        for (uint t = half_; t < count; t += 2) {
            if (score[0][t] == -INFINITY) continue;
            const uint row = first + blocks[ask * M + (from + t) / 4] * 4 + t % 4;
            float4 x = four<BITS, D>(v, row, mine);
            if (BITS < 16) {
                const uint g = row * GROUPS + mine / 16;
                x = x * float(vs[g]) + float(vb[g]);
            }
            for (uint h = 0; h < HEADS; h++) {
                const float w = fast::exp(score[h][t] - top[h]);
                sum[h] += w;
                o[h] += w * x;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 0; half_ && h < HEADS; h++) {
            Q[h][mine] = o[h];
            if (mine == 0) all[h][0] = sum[h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 0; !half_ && h < HEADS; h++) {
            const uint to = ((kv * HEADS + h) * S + ask) * parts + part;
            const float4 x = o[h] + Q[h][mine];
            for (uint i = 0; i < 4; i++) out[to * D + mine * 4 + i] = x[i];
            if (mine == 0) {
                stat[to * 2] = top[h];
                stat[to * 2 + 1] = sum[h] + all[h][0];
            }
        }
    """,
)
JOIN: Any = mx.fast.metal_kernel(
    name="qwen4_join",
    input_names=["out", "stat"],
    output_names=["y"],
    source="""
        const uint parts = out_shape[1], D = out_shape[2];
        const uint d = thread_position_in_grid.x, row = thread_position_in_grid.y;
        const auto its = stat + row * parts * 2;  // MLX puts few numbers elsewhere
        float top = -INFINITY, sum = 0, a = 0;
        for (uint p = 0; p < parts; p++) top = max(top, its[p * 2]);
        for (uint p = 0; p < parts; p++) {
            if (its[p * 2] == -INFINITY) continue;
            const float w = fast::exp(its[p * 2] - top);
            sum += w * its[p * 2 + 1];
            a += w * out[(row * parts + p) * D + d];
        }
        y[row * D + d] = T(a / sum);
    """,
)
PART = 128  # tokens


def read_few(
    q: mx.array, k: list[mx.array], v: list[mx.array], best: mx.array, start: int, bits: int
) -> mx.array:
    """What the questions q (1, heads, S, d), the first at the token `start`, find in the blocks
    `best` (S, blocks) of the keys and values, as `Qwen4.keep` stores them."""
    (_, heads, S, d), kv, parts = q.shape, k[0].shape[1], -(-best.shape[1] * 4 // PART)
    none = [mx.zeros(1)] * 2 if bits == 16 else []  # no scales
    out = READ_PART(
        inputs=[q, *k, *none, *v, *none, best, start, d**-0.5],
        template=[("D", d), ("BITS", bits), ("HEADS", heads // kv), ("MANY", PART)],
        grid=(d // 2 * parts, S, kv),
        threadgroup=(d // 2, 1, 1),
        output_shapes=[(heads * S, parts, d), (heads * S, parts, 2)],
        output_dtypes=[mx.float32] * 2,
    )
    return JOIN(
        inputs=out,
        template=[("T", q.dtype)],
        grid=(d, heads * S, 1),
        threadgroup=(min(d, 256), 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]


# The answers of a token's experts, weighed and added up: x (rows, d), where each token's rows are,
# their shares. In steps of its own MLX takes 0.2 GB on the way and as long as for the experts.
# All is multiplied before anything is added: this rounds as MLX does.
WEIGH: Any = mx.fast.metal_kernel(
    name="qwen4_weigh",
    input_names=["x", "rows", "share"],
    output_names=["y"],
    source="""
        const uint d = thread_position_in_grid.x, t = thread_position_in_grid.y, D = x_shape[1];
        float part[TOP], sum = 0;
        for (uint i = 0; i < TOP; i++)
            part[i] = float(x[rows[t * TOP + i] * D + d]) * share[t * TOP + i];
        for (uint i = 0; i < TOP; i++) sum += part[i];
        y[t * D + d] = T(sum);
    """,
)


def times(x: mx.array, w: list[mx.array]) -> mx.array:
    return mx.quantized_matmul(x, *w, transpose=True, group_size=64, bits=4)


def matrix(weights: dict[str, mx.array], *names: str) -> list[mx.array]:
    """Matrices with the same input as one, filled up to whole eights of rows: for those MLX has a
    faster kernel, and the reference (mlx-lm), which multiplies them one by one, gets most of its
    numbers from that one too."""
    out: list[mx.array] = []
    for kind in ("weight", "scales", "biases"):
        parts = [weights.pop(f"{n}.{kind}") for n in names]
        rows = sum(p.shape[0] for p in parts)
        pad = -rows % 8 if len(names) > 1 else 0
        out.append(mx.concatenate([*parts, mx.zeros((pad, parts[0].shape[1]), parts[0].dtype)]))
    return out


LONG = 4096  # rows; copying so many is worth a stop


def grow(buffer: Any, used: int, new: mx.array) -> mx.array:
    """`new` written behind the `used` rows of the buffer (rows are the last axis but one; None if
    there is no buffer yet), with room for more."""
    end = used + new.shape[-2]
    if buffer is None or end > buffer.shape[-2]:
        room = mx.zeros((*new.shape[:-2], (end // 256 + 1) * 256 - used, new.shape[-1]), new.dtype)
        buffer = room if buffer is None else mx.concatenate([buffer[..., :used, :], room], axis=-2)
        if used >= LONG:  # now, or the old buffers of all layers stay until the word is done
            mx.eval(buffer)
    buffer[..., used:end, :] = new
    return buffer


GROW = (0, 1, 3)  # of what `recall` remembers: what only ever gets longer


class State:
    """What the model remembers of one text. It cannot go back: the memories cannot be undone."""

    def __init__(self, eos: int):
        self.n = 0  # tokens read
        self.at = 0  # position of the next one: a picture takes fewer of them than it has tokens
        self.places: np.ndarray | None = None  # with pictures: positions (3, tokens) of all so far
        self.last = [eos, eos]
        # recurrent: tail of the convolution, memory; attention: see `recall`
        self.layers: dict[int, list[Any]] = {}
        self.words: mx.array | None = None  # tail of the n-gram layer's convolution
        # of the last few tokens: they, the two before, and the tails and memories after each
        self.steps: tuple[list[int], list[int], mx.array, dict[int, list[mx.array]]] | None = None

    def undo(self, count: int) -> None:
        """Takes back the last tokens of those read last, which were 2 to `FEW`; not all."""
        if not count:
            return
        assert self.steps
        tokens, last, words, layers = self.steps
        kept = len(tokens) - count
        self.n, self.at = self.n - count, self.at - count
        self.last = [*last, *tokens[:kept]][-2:]
        self.places = None if self.places is None else self.places[:, :-count]
        self.words = words[:, kept : words.shape[1] - count]
        for i, s in self.layers.items():
            if i in layers:
                tail, memory = layers[i]
                s[:] = tail[:, kept : tail.shape[1] - count], memory[kept - 1 : kept]
            else:  # keys and values: what is behind `n` is not looked at
                keys, blocks, size = s[5]
                s[4] = min(s[4], self.n // size)
                s[2] = keys[:, (s[4] - blocks) * size :]
        self.steps = None

    def mark(self) -> "State":
        """What `back` needs to undo all that is read from here on, up to `FEW` tokens at once. It
        holds none of what only gets longer: MLX would then copy all of it."""
        mark = copy.copy(self)
        mark.steps = None
        mark.layers = {
            i: [None if len(s) > 2 and k in GROW else a for k, a in enumerate(s)]
            for i, s in self.layers.items()
        }
        return mark

    def back(self, mark: "State") -> None:
        for i, s in self.layers.items():
            old = mark.layers[i]
            s[:] = [s[k] if len(s) > 2 and k in GROW else a for k, a in enumerate(old)]
        vars(self).update({k: v for k, v in vars(mark).items() if k != "layers"})

    @contextmanager
    def lend(self) -> Iterator["State"]:
        """A state for an answer, which goes on from here and is then dropped. A copy would do too,
        but MLX copies all keys and values once one of them is written: 0.7 GB after 56,000 tokens.
        They need no copy, since an answer only writes behind them: what is lent has them until it
        ends, and this state cannot be used meanwhile. What the answer wrote is not looked at (`n`
        and the number of blocks stay) and is written over later."""
        lent = copy.copy(self)
        lent.layers = {i: [*s] for i, s in self.layers.items()}
        shared = [
            (s, lent.layers[i], k) for i, s in self.layers.items() if len(s) > 2 for k in GROW
        ]
        for mine, _, k in shared:
            mine[k] = None  # MLX writes in place only what has a single owner
        try:
            yield lent
        finally:
            for mine, theirs, k in shared:
                mine[k], theirs[k] = theirs[k], None


class Qwen4:
    def __init__(self, config: dict[str, Any], weights: dict[str, mx.array], kv_bits: int = 16):
        """`kv_bits`: how exactly keys and values are remembered. 16 is how they are made."""
        c, self.kv_bits = config["text_config"], kv_bits
        self.asking: Any = None  # the kernels of turbo.py, once they are needed
        if (c["linear_key_head_dim"], c["linear_conv_kernel_dim"], c["output_gate_type"]) != (
            128,
            4,
            "sigmoid",
        ):
            raise ValueError("not the Qwen4 this engine was written for")
        self.d, self.streams, self.low, self.layers = (
            c["hidden_size"],
            c["hc_count"],
            c["hc_lowrank"],
            c["num_hidden_layers"],
        )
        self.hk, self.hv, self.dv = (
            c["linear_num_key_heads"],
            c["linear_num_value_heads"],
            c["linear_value_head_dim"],
        )
        self.heads, self.kv, self.hd = (
            c["num_attention_heads"],
            c["num_key_value_heads"],
            c["head_dim"],
        )
        self.top, self.hidden = c["num_experts_per_tok"], c["moe_intermediate_size"]
        self.ih, self.id = c["indexer_n_heads"], c["indexer_head_dim"]
        self.block, self.budget = c["indexer_compress_ratio"], c["indexer_budget"]
        self.rope: dict[str, Any] = {
            "dims": int(self.hd * c["partial_rotary_factor"]),
            "traditional": False,
            "base": float(c["rope_parameters"]["rope_theta"]),
        }
        # With pictures a position is three numbers: time, down, across. Each speed of turning
        # follows one of them.
        parts = c["rope_parameters"].get("mrope_section")
        half = self.rope["dims"] // 2
        self.axes = [i % 3 if not parts or i < 3 * parts[i % 3] else 0 for i in range(half)]
        self.eos = c["eos_token_id"]
        self.attention = [t == "full_attention" for t in c["layer_types"]]
        (words,) = c["ple_layer_ids"]
        self.words_at, self.gap = words - 1, c["ngram_size"]

        self.L = [
            self.layer(weights, f"model.layers.{i}.", attention)
            for i, attention in enumerate(self.attention)
        ]
        p = f"model.layers.{self.words_at}.ple."
        self.W = [
            matrix(weights, f"{p}key_proj", f"{p}value_proj"),
            *(
                weights.pop(f"{p}{n}.weight")
                for n in ("norm_key", "norm_query", "norm_conv", "conv1d")
            ),
        ]
        self.end = [
            self.mixer(weights, "model.hyper_connection"),
            [weights.pop(f"lm_head.{k}") for k in ("weight", "scales", "biases")],
        ]
        if weights:
            raise ValueError(f"unexpected weights: {sorted(weights)[:4]}")
        mx.eval(self.L, self.W, self.end)

    def layer(self, weights: dict[str, mx.array], at: str, attention: bool) -> dict[str, Any]:
        """The weights of a layer, but for its experts."""

        def get(name: str) -> mx.array:
            return weights.pop(f"{at}{name}")

        if attention:
            a = f"{at}self_attn."
            w = [
                matrix(
                    weights, f"{a}q_proj", f"{a}k_proj", f"{a}v_proj", f"{a}indexer.index_qk_proj"
                ),
                get("self_attn.q_norm.weight"),
                get("self_attn.k_norm.weight"),
                get("self_attn.indexer.q_layernorm.weight"),
                get("self_attn.indexer.k_layernorm.weight"),
                matrix(weights, f"{a}o_proj"),
            ]
        else:
            a = f"{at}linear_attn."
            w = [
                matrix(
                    weights, f"{a}in_proj_qkv", f"{a}in_proj_z", f"{a}in_proj_b", f"{a}in_proj_a"
                ),
                get("linear_attn.conv1d.weight"),
                mx.exp(get("linear_attn.A_log").astype(mx.float32)),
                get("linear_attn.dt_bias"),
                get("linear_attn.norm.weight"),
                matrix(weights, f"{a}out_proj"),
            ]
        m = f"{at}mlp.shared_expert"
        return {
            "back": w,
            "mix": self.mixer(weights, f"{at}attn_hyper_connection"),
            "mix2": self.mixer(weights, f"{at}mlp_hyper_connection"),
            "gate": get("mlp.gate.weight").astype(mx.float32),
            "shared": [
                matrix(weights, f"{m}.gate_proj", f"{m}.up_proj", f"{m}_gate"),
                matrix(weights, f"{m}.down_proj"),
            ],
        }

    def mixer(self, weights: dict[str, mx.array], at: str) -> list[Any]:
        at = at if f"{at}.hc_norm.weight" in weights else f"{at}_mixer"
        down = [f"{at}.input_mix_weight_down", f"{at}.block_inject_weight"]
        return [
            weights.pop(f"{at}.hc_norm.weight"),
            # one matrix in the model's own files, two in that of the drafting layer
            matrix(weights, *(n for n in down if f"{n}.weight" in weights)),
            matrix(weights, f"{at}.input_mix_weight_up"),
        ]

    # ---- parts

    def norm(self, x: mx.array, weight: mx.array) -> mx.array:
        """Each stream by itself."""
        return (
            mx.fast.rms_norm(x.reshape(*x.shape[:-1], self.streams, self.d), None, EPS).reshape(
                x.shape
            )
            * weight
        )

    def mix(self, m: list[Any], h: mx.array) -> tuple[mx.array, mx.array]:
        """Four streams into one, and how much of the answer goes back to each."""
        weight, down, up = m
        n = self.norm(h, weight)
        low = times(n, down)
        w = mx.sigmoid(times(nn.silu(low[..., : self.low] / self.streams), up))
        split = (*h.shape[:-1], self.streams, self.d)
        back = 2 * mx.sigmoid(low[..., self.low : self.low + self.streams] / self.streams)
        return (w.reshape(split) * n.reshape(split)).mean(axis=-2), back

    def turn(self, y: mx.array, at: Any, scale: float = 1.0) -> mx.array:
        """Mark what is where: y (1, heads, tokens, width) from position `at` on, or with the
        positions (3, tokens) of each."""
        if isinstance(at, int) or at.ndim == 0:
            return mx.fast.rope(y, **self.rope, scale=scale, offset=at)
        half = len(self.axes)
        speed = self.rope["base"] ** (-mx.arange(half, dtype=mx.float32) / half)
        angle = at[mx.array(self.axes)].T.astype(mx.float32) * speed
        a, b, rest = mx.split(y, [half, 2 * half], axis=-1)
        cos, sin = mx.cos(angle), mx.sin(angle)
        turned = [(a * cos - b * sin).astype(y.dtype), (a * sin + b * cos).astype(y.dtype)]
        return mx.concatenate([*turned, rest], axis=-1)

    def add(self, h: mx.array, x: mx.array, back: mx.array) -> mx.array:
        return h + (x[..., None, :] * back[..., None]).reshape(h.shape)

    def experts(
        self, x: mx.array, slots: mx.array, bank: list[mx.array], ordered: bool = False
    ) -> mx.array:
        """x (..., 1, d) through the expert in each slot; gate and up lie in one matrix."""
        how: dict[str, Any] = {
            "rhs_indices": slots,
            "transpose": True,
            "group_size": 64,
            "bits": 4,
            "sorted_indices": ordered,
        }
        w, s, b, down, down_s, down_b = bank
        gate, up = mx.split(mx.gather_qmm(x, w, s, b, **how), 2, axis=-1)
        return mx.gather_qmm(nn.silu(gate) * up, down, down_s, down_b, **how)

    def weigh(self, x: mx.array, rows: mx.array, share: mx.array) -> mx.array:
        """For many tokens: the answers x (rows, 1, d) of all experts, added up for each token by
        its `share` (1, tokens, experts); `rows` says where they are."""
        _, S, top = share.shape
        return WEIGH(
            inputs=[x.reshape(len(x), -1), rows, share.astype(mx.float32)],
            template=[("T", x.dtype), ("TOP", top)],
            grid=(x.shape[-1], S, 1),
            threadgroup=(min(256, x.shape[-1]), 1, 1),
            output_shapes=[(1, S, x.shape[-1])],
            output_dtypes=[x.dtype],
        )[0]

    def finish(self, c: list[mx.array]) -> mx.array:
        """The end of the layer before: its experts' answers go into the streams."""
        if len(c) == 1:  # there was none
            return c[0]
        h, back, shared, x, *rest = c
        if rest:  # one token: the experts run in here
            share, slots, *bank = rest
            out = self.experts(mx.expand_dims(x, (-2, -3)), slots, bank).squeeze(-2)
            x = (out * share[..., None]).sum(axis=-2).astype(h.dtype)
        return self.add(h, x + shared, back)

    def choose(self, L: dict[str, Any], after: dict[str, Any], h: mx.array) -> list[mx.array]:
        """Second half of a layer up to its experts, and a guess at the next layer's choice (many
        tokens do not use it, then it is never calculated).
        In turbo mode L also has `run`, how many experts to choose, and may have `here`, which of
        them are in memory, and `ask`, with which the GPU itself gets their slots. Those then come
        instead of the guess."""
        x, back = self.mix(L["mix2"], h)
        logits = x.astype(mx.float32) @ L["gate"].T
        run, ask, wanted = L.get("run", self.top), L.get("ask"), logits
        if (here := L.get("here")) is not None:
            wanted = logits + BONUS * (self.asking.here(ask, logits) if ask else here)
        ids = mx.argpartition(-wanted, run - 1, axis=-1)[..., :run]
        share = mx.take_along_axis(logits, ids, axis=-1)
        if run == self.top:
            share = mx.softmax(share, axis=-1)
        else:
            over = min(OVER, logits.shape[-1])
            first = -mx.partition(-logits, over - 1, axis=-1)[..., :over]
            share = mx.exp(share - mx.logsumexp(first, axis=-1, keepdims=True))
        y, z = x, h
        if ask:  # this first: the CPU waits for it
            asked = self.asking.ask(ask, ids)
            y, z = mx.depends([x, h], [asked])
        gate, up, weigh, _ = mx.split(
            times(y, L["shared"][0]), [self.hidden, 2 * self.hidden, 2 * self.hidden + 1], axis=-1
        )
        shared = mx.sigmoid(weigh) * times(nn.silu(gate) * up, L["shared"][1])
        guess = self.mix(after["mix2"], z)[0]
        if "gate4" in after:  # exact enough to say what to read ahead
            guess = times(guess, after["gate4"]).astype(mx.float32)
        else:
            guess = guess.astype(mx.float32) @ after["gate"].T
        if ask:
            told = self.asking.tell(ask, guess)
            guess = self.asking.wait(ask, ids, asked, told, shared)
        return [ids, h, back, shared, x, share, guess]

    # ---- layers

    def recurrent(
        self,
        c: list[mx.array],
        L: dict[str, Any],
        after: dict[str, Any],
        tail: mx.array,
        memory: mx.array,
    ) -> list[mx.array]:
        h = self.finish(c)
        x, back = self.mix(L["mix"], h)
        w, conv, decay, bias, norm, out = L["back"]
        S, wide = x.shape[1], (2 * self.hk * 128) + self.hv * self.dv
        each = 1 < S <= FEW  # then the tails and the memories after each token
        new, z, b, a = mx.split(
            times(x, w),
            [wide, wide + self.hv * self.dv, wide + self.hv * self.dv + self.hv],
            axis=-1,
        )
        new = mx.concatenate([tail, new], axis=1)
        q, k, v = mx.split(
            nn.silu(mx.conv1d(new, conv, groups=wide)), [self.hk * 128, 2 * self.hk * 128], axis=-1
        )
        q = mx.fast.rms_norm(q.reshape(1, S, self.hk, 128), None, EPS / 128) * (1 / 128)
        k = mx.fast.rms_norm(k.reshape(1, S, self.hk, 128), None, EPS / 128) * 128**-0.5
        y, memory = MEMORY(
            inputs=[q, k, v, mx.exp(-decay * nn.softplus(a + bias)), mx.sigmoid(b), memory, S],
            template=[
                ("T", x.dtype),
                ("HK", self.hk),
                ("HV", self.hv),
                ("DV", self.dv),
                ("EACH", each),
            ],
            grid=(32, self.dv // 8, self.hv),
            threadgroup=(32, min(2, self.dv // 8), 1),
            output_shapes=[(1, S, self.hv, self.dv), (S if each else 1, *memory.shape[1:])],
            output_dtypes=[x.dtype, mx.float32],
        )
        y = mx.fast.rms_norm(y, norm, EPS) * mx.sigmoid(z.astype(mx.float32)).reshape(y.shape)
        h = self.add(h, times(y.astype(x.dtype).reshape(1, S, -1), out), back)
        return [*self.choose(L, after, h), new if each else mx.contiguous(new[:, -3:]), memory]

    def look(self, c: list[mx.array], L: dict[str, Any], at: mx.array) -> list[mx.array]:
        """An attention layer up to its questions and keys."""
        h = self.finish(c)
        x, back = self.mix(L["mix"], h)
        w, qn, kn, iqn, *_ = L["back"]
        S, full, kv = x.shape[1], 2 * self.heads * self.hd, self.kv * self.hd
        q, k, v, iq, ik = mx.split(
            times(x, w),
            [full, full + kv, full + 2 * kv, full + 2 * kv + self.ih * self.id],
            axis=-1,
        )
        q, open_ = mx.split(q.reshape(1, S, self.heads, -1), 2, axis=-1)
        turn = lambda y, weight, n: self.turn(  # noqa: E731
            mx.fast.rms_norm(y.reshape(1, S, n, -1), weight, EPS).transpose(0, 2, 1, 3), at
        )
        v = v.reshape(1, S, self.kv, -1).transpose(0, 2, 1, 3)
        return [
            turn(q, qn, self.heads),
            turn(k, kn, self.kv),
            v,
            turn(iq, iqn, self.ih),
            ik,
            open_.reshape(1, S, -1),
            h,
            back,
        ]

    def attend(
        self,
        L: dict[str, Any],
        after: dict[str, Any],
        y: mx.array,
        open_: mx.array,
        h: mx.array,
        back: mx.array,
    ) -> list[mx.array]:
        y = y.transpose(0, 2, 1, 3).reshape(open_.shape) * mx.sigmoid(open_)
        return self.choose(L, after, self.add(h, times(y, L["back"][5]), back))

    def recall(
        self,
        L: dict[str, Any],
        s: list[Any],
        n: int,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        iq: mx.array,
        ik: mx.array,
        places: np.ndarray | None = None,
    ) -> mx.array:
        """Attention over what was read before. Beyond `budget` tokens each question reads only the
        512 blocks of 4 tokens whose keys fit it best, and its own block.
        s: keys, values, block-choosing keys of the tokens that are in no block yet, one key a
        block, blocks; and to undo a token: those keys before the last blocks, blocks, tokens a
        block."""
        S, r = q.shape[2], self.block
        s[0], s[1] = self.keep(s[0], n, k), self.keep(s[1], n, v)
        s[2] = grow(s[2], n - s[4] * r, ik)
        s[5] = s[2], s[4], r
        n += S
        scale = self.hd**-0.5

        def whole(q: mx.array, n: int) -> mx.array:
            """The answers from all of the first n tokens, of which the last ones ask."""
            return mx.fast.scaled_dot_product_attention(
                q,
                self.kept(s[0], slice(n)),
                self.kept(s[1], slice(n)),
                scale=scale,
                mask="causal" if q.shape[2] > 1 else None,
            )

        if n <= self.budget:
            return whole(q, n)
        blocks = n // r
        if new := blocks - s[4]:
            mean = (
                s[2][:, : new * r]
                .reshape(1, new, r, -1)
                .astype(mx.float32)
                .mean(axis=2)
                .astype(ik.dtype)
            )
            key = mx.fast.rms_norm(mean, L["back"][4], EPS)
            if places is None:
                key = self.turn(key, s[4], scale=float(r))
            else:  # a block is where its first token is
                key = self.turn(key[:, None], mx.array(places[:, s[4] * r : blocks * r : r]))[:, 0]
            s[2] = mx.contiguous(s[2][:, new * r : n - s[4] * r]) if n % r else None
            s[3], s[4] = grow(s[3], s[4], key), blocks
        if S > FEW:  # MLX holds all that a calculation needs until the calculation is done
            mx.eval([a for a in s[:4] if a is not None])
        best = choose(iq[0], s[3][0, :blocks], n - S, self.budget // r, r)
        if S <= FEW:
            # those within the budget as if they came alone, or guesses would change the answer
            c = max(self.budget - (n - S), 0)
            out = read_few(q[:, :, c:], s[0], s[1], best[c:], n - S + c, self.kv_bits)
            return mx.concatenate([whole(q[:, :, :c], n - S + c), out], axis=2) if c else out
        none = [mx.zeros(1)] * 2 if self.kv_bits == 16 else []  # no scales
        return READ(
            inputs=[q, *s[0], *none, *s[1], *none, best, n - S, scale],
            template=[
                ("T", q.dtype),
                ("D", self.hd),
                ("BITS", self.kv_bits),
                ("HEADS", self.heads // self.kv),
            ],
            grid=(self.hd // 2, S, self.kv),
            threadgroup=(self.hd // 2, 1, 1),
            output_shapes=[q.shape],
            output_dtypes=[q.dtype],
        )[0]

    def keep(self, held: list[mx.array] | None, n: int, new: mx.array) -> list[mx.array]:
        """Keys or values with the `new` ones behind the `n` before."""
        parts = [new] if self.kv_bits == 16 else mx.quantize(new, group_size=64, bits=self.kv_bits)
        return [grow(h, n, p) for h, p in zip(held or [None] * len(parts), parts, strict=True)]

    def kept(self, held: list[mx.array], rows: Any) -> mx.array:
        """Some rows of them, to calculate with."""
        parts = [h[:, :, rows] for h in held]
        if self.kv_bits == 16:
            return parts[0]
        return mx.dequantize(*parts, group_size=64, bits=self.kv_bits)

    def words(
        self, W: list[Any], c: list[mx.array], table: mx.array, tail: mx.array
    ) -> list[mx.array]:
        """What the table of word groups says about the last three tokens, before its layer."""
        h = self.finish(c)
        w, kn, qn, cn, conv = W
        key, value = mx.split(times(table, w), [h.shape[-1]], axis=-1)
        split = (*h.shape[:-1], self.streams, self.d)
        fit = (self.norm(key, kn).reshape(split) * self.norm(h, qn).reshape(split)).sum(
            axis=-1, keepdims=True
        ) / math.sqrt(self.d)
        fit = mx.sqrt(mx.maximum(mx.abs(fit), 1e-6)) * mx.sign(fit)
        found = (mx.sigmoid(fit) * value[..., None, :]).reshape(h.shape)
        new = mx.concatenate([tail, self.norm(found, cn)], axis=1)
        out = found + nn.silu(mx.conv1d(new, conv, dilation=self.gap, groups=h.shape[-1]))
        each = 1 < h.shape[1] <= FEW
        return [h + out, new if each else mx.contiguous(new[:, -3 * self.gap :])]

    def say(self, end: list[Any], c: list[mx.array]) -> mx.array:
        """How likely each word is to come next (not normalized)."""
        return times(self.mix(end[0], self.finish(c)[:, -1:])[0], end[1])

    def tell(self, end: list[Any], c: list[mx.array]) -> list[mx.array]:
        """The same after each token, and what the drafts start from."""
        h = self.finish(c)
        return [times(self.mix(end[0], h)[0], end[1]), h]


def multipliers(vocabulary: int, count: int, seed: int = 1234) -> np.ndarray:
    """The odd numbers the model was trained with to hash groups of tokens (splitmix64)."""
    top, step = (1 << 64) - 1, 0x9E3779B97F4A7C15
    half, out = max(1, ((1 << 63) - 1) // vocabulary // 2), list[int]()
    for i in range(count):
        v = (seed + step * (i + 2)) & top
        v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & top
        v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & top
        out.append(2 * ((v ^ (v >> 31)) % half) + 1)
    return np.array(out, np.int64)


def groups(
    tokens: list[int], before: list[int], eos: int, odd: np.ndarray, sizes: np.ndarray
) -> np.ndarray:
    """The table rows (tokens, tables) for each token with the one and the two before it."""
    t = np.array([*before, *tokens], np.int64)
    one, two = t[1:-1], t[:-2]
    pair = (t[2:] * odd[0]) ^ (one * odd[1])
    three = pair ^ (np.where(one == eos, eos, two) * odd[2])
    half = len(sizes) // 2
    return np.concatenate([pair[:, None] % sizes[:half], three[:, None] % sizes[half:]], axis=1)
