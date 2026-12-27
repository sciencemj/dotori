"""Which blocks of 4 tokens a question of the attention reads: the 512 whose keys fit it best.

MLX's own steps sort all blocks and write each head's products to memory. After 65,000 tokens that
took longer than reading the blocks. The kernels here choose the same ones in a sixth of the time.

Two kinds of mistakes in them do not show when chosen blocks are compared once: a race, and writing
outside of a buffer. After any change run tests/test_blocks.py as it says at its top."""

# See model.py.
# pyright: reportMissingImports=false, reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from itertools import pairwise
from typing import Any

import mlx.core as mx

STEP = 512  # questions at once; the scores of so many take 64 MB after 128,000 tokens
TILE = 32  # questions and blocks that SCORE takes at once, and the fewest it can take
THREADS = 256  # that share the blocks of one question
# The matrix units of an M5, from macOS 26.2 on
NAX: bool = getattr(mx.metal, "is_nax_available", lambda: False)()

# How well each block fits each question: the products of a head, but not below 0, added up over the
# heads. A SIMD group takes TILE questions and WIDE times TILE blocks. The last ones overlap with
# those before, so that nothing outside is read. Its sums are those of MLX to the last bit.
SCORE: Any = mx.fast.metal_kernel(
    name="qwen4_score",
    input_names=["iq", "keys"],
    output_names=["s"],
    header="""
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace mpp::tensor_ops;
    """,
    source="""
        const int Q = iq_shape[1], B = keys_shape[0];
        const int part = threadgroup_position_in_grid.x * simdgroups_per_threadgroup
            + simdgroup_index_in_threadgroup;
        const int row = min(int(threadgroup_position_in_grid.y) * TILE, Q - TILE);
        constexpr auto how = matmul2d_descriptor(
            TILE, TILE, D, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<how, execution_simdgroup> times;
        using Rows = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
        for (int w = 0; w < WIDE; w++) {
            if ((part * WIDE + w) * TILE >= B) break;
            const int col = min((part * WIDE + w) * TILE, B - TILE);
            Rows k((device bfloat*)keys + col * D, dextents<int, 2>(D, TILE));
            auto sum = times.template get_destination_cooperative_tensor<Rows, Rows, float>();
            for (int h = 0; h < HEADS; h++) {
                Rows q((device bfloat*)iq + (h * Q + row) * D, dextents<int, 2>(D, TILE));
                auto x = times.template get_destination_cooperative_tensor<Rows, Rows, float>();
                times.run(q, k, x);
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < x.get_capacity(); i++)
                    sum[i] = (h ? sum[i] : 0.0f) + max(x[i], 0.0f);
            }
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < sum.get_capacity(); i++) {
                if (!sum.is_valid_element(i)) continue;
                const auto at = sum.get_multidimensional_index(i);
                s[(row + at[1]) * B + col + at[0]] = sum[i];
            }
        }
    """,
)

# The same on every Mac and for any number of questions: a thread has one block and one question.
# It adds up in another order, so the last bits differ.
EACH: Any = mx.fast.metal_kernel(
    name="qwen4_score_each",
    input_names=["iq", "keys"],
    output_names=["s"],
    source="""
        const uint b = thread_position_in_grid.x, ask = thread_position_in_grid.y;
        const uint Q = iq_shape[1], B = keys_shape[0];
        const device auto* k = keys + b * D;
        float4 a[HEADS];
        for (uint h = 0; h < HEADS; h++) a[h] = 0;
        for (uint i = 0; i < D; i += 4) {
            const float4 x = float4(k[i], k[i + 1], k[i + 2], k[i + 3]);
            for (uint h = 0; h < HEADS; h++) {
                const device auto* q = iq + (h * Q + ask) * D + i;
                a[h] += x * float4(q[0], q[1], q[2], q[3]);
            }
        }
        float sum = 0;
        for (uint h = 0; h < HEADS; h++) sum += max(a[h].x + a[h].y + a[h].z + a[h].w, 0.0f);
        s[ask * B + b] = sum;
    """,
)

# The MANY blocks with the highest scores, in the order of the text, and behind them the question's
# own block. Nothing is sorted: a thread group counts how many scores of its question are above 16
# limits, and goes on between the two limits where MANY lies, until exactly so many are above. Of
# equal scores at the edge the first are taken. MOST: blocks a thread may have, a power of two, so
# that a longer text rarely needs another variant of the kernel.
PICK: Any = mx.fast.metal_kernel(
    name="qwen4_pick",
    input_names=["s", "first"],
    output_names=["best"],
    source="""
        constexpr uint SIMDS = THREADS / 32, LIMITS = 16;
        const uint me = thread_position_in_threadgroup.x, group = me / 32, lane = me % 32;
        const uint row = threadgroup_position_in_grid.y, B = s_shape[1];
        const uint own = uint(first + int(row) + 1) / R;
        const uint past = min(B, own);  // blocks that end before or at the question
        const uint each = (B + THREADS - 1) / THREADS, from = me * each;
        const uint n = from < past ? min(each, past - from) : 0;
        threadgroup uint4 counts[2][SIMDS][LIMITS / 4];
        threadgroup float2 ends[SIMDS];
        threadgroup uint2 taken[SIMDS];  // not in `counts`: others may still read the last ones
        float x[MOST], low = INFINITY, high = -INFINITY;
        for (uint i = 0; i < n; i++) {
            x[i] = s[row * B + from + i];
            low = min(low, x[i]);
            high = max(high, x[i]);
        }
        const float2 end = float2(simd_min(low), simd_max(high));
        if (lane == 0) ends[group] = end;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        low = simd_min(lane < SIMDS ? ends[lane].x : INFINITY);
        high = simd_max(lane < SIMDS ? ends[lane].y : -INFINITY);
        // At least MANY scores are >= low, fewer are >= high, but for the first `high`.
        float limit = past > MANY ? low : -INFINITY;
        for (uint turn = 0; past > MANY && turn < 60; turn++) {
            float4 mark[LIMITS / 4];
            uint4 c[LIMITS / 4];
            for (uint f = 0; f < LIMITS / 4; f++) {
                mark[f] = low + (high - low) / LIMITS * (float4(1, 2, 3, 4) + 4 * f);
                c[f] = 0;
            }
            mark[LIMITS / 4 - 1].w = high;
            for (uint i = 0; i < n; i++)
                for (uint f = 0; f < LIMITS / 4; f++) c[f] += uint4(x[i] >= mark[f]);
            for (uint f = 0; f < LIMITS / 4; f++) {
                const uint4 a = simd_sum(c[f]);
                if (lane == 0) counts[turn % 2][group][f] = a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint total = 0;
            for (uint g = 0; lane < LIMITS && g < SIMDS; g++)
                total += counts[turn % 2][g][lane / 4][lane % 4];
            const uint enough = simd_sum(uint(total >= MANY));
            if (enough) low = mark[(enough - 1) / 4][(enough - 1) % 4];
            limit = low;
            if (enough == LIMITS || simd_max(uint(total == MANY))) break;
            const float above = mark[enough / 4][enough % 4];
            if (above <= nextafter(low, INFINITY)) break;  // equal scores at the edge
            high = above;
        }
        uint2 mine = 0;  // above the limit, equal to it
        for (uint i = 0; i < n; i++) mine += uint2(x[i] > limit, x[i] == limit);
        const uint2 sum = simd_sum(mine);
        uint2 before = simd_prefix_exclusive_sum(mine);
        if (lane == 0) taken[group] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint2 all = lane < SIMDS ? taken[lane] : 0;
        before += simd_sum(lane < group ? all : 0);
        all = simd_sum(all);
        const uint room = MANY - min(uint(MANY), all.x);
        device uint* to = best + row * (MANY + 1);
        uint next = before.x + min(before.y, room);
        for (uint i = 0; i < n; i++)  // never past its row, not even with an infinite score
            if ((x[i] > limit || (x[i] == limit && before.y++ < room)) && next < MANY)
                to[next++] = from + i;
        for (uint i = all.x + min(all.y, room) + me; i < MANY; i += THREADS) to[i] = B + 1;
        if (me == 0) to[MANY] = own;
    """,
)


def score(iq: mx.array, keys: mx.array) -> mx.array:
    """(questions, blocks). iq: (heads, questions, d), keys: (blocks, d)."""
    (heads, Q, d), B = iq.shape, keys.shape[0]
    template = [("HEADS", heads), ("D", d)]
    grid, group = (B, Q, 1), (256, 1, 1)
    # With less than a tile SCORE would write in front of its output, and other types it misreads.
    tiles = NAX and min(Q, B) >= TILE and iq.dtype == keys.dtype == mx.bfloat16
    if tiles:
        template += [("TILE", TILE), ("WIDE", 4)]
        grid, group = (128 * -(-B // (TILE * 16)), -(-Q // TILE), 1), (128, 1, 1)
    return (SCORE if tiles else EACH)(
        inputs=[iq, keys],
        template=template,
        grid=grid,
        threadgroup=group,
        output_shapes=[(Q, B)],
        output_dtypes=[mx.float32],
    )[0]


def pick(s: mx.array, first: int, many: int, r: int) -> mx.array:
    Q, B = s.shape
    most = 1 << (-(-B // THREADS) - 1).bit_length()
    return PICK(
        inputs=[s, first],
        template=[("THREADS", THREADS), ("MOST", most), ("MANY", many), ("R", r)],
        grid=(THREADS, Q, 1),
        threadgroup=(THREADS, 1, 1),
        output_shapes=[(Q, many + 1)],
        output_dtypes=[mx.uint32],
    )[0]


def choose(iq: mx.array, keys: mx.array, first: int, many: int, r: int) -> mx.array:
    """The blocks that the questions from the token `first` on read, (questions, many + 1): the
    `many` that fit best of those before each, and its own. If there are too few, the others are
    one that is not there. r: tokens a block."""
    out, Q = list[mx.array](), iq.shape[1]
    # what is left over goes with the part before if it is less than a tile
    for a, b in pairwise([*range(0, max(Q - TILE + 1, 1), STEP), Q]):
        out.append(pick(score(iq[:, a:b], keys), first + a, many, r))
        if b - a >= TILE:  # MLX keeps the scores until all that waits is calculated
            mx.eval(out[-1])
    return mx.concatenate(out)
