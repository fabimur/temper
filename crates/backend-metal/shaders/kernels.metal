// Compute kernels for the Metal backend.
//
// Activations and weights are half precision. Every sum is accumulated in float and
// only rounded to half when it is stored.

#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------- embedding

struct EmbedParams {
    uint cols;
};

// grid: (column, row)
kernel void embed(const device half* table [[buffer(0)]],
                  const device uint* ids [[buffer(1)]],
                  device half* out [[buffer(2)]],
                  constant EmbedParams& p [[buffer(3)]],
                  uint2 gid [[thread_position_in_grid]]) {
    ulong src = (ulong)ids[gid.y] * p.cols + gid.x;
    out[gid.y * p.cols + gid.x] = table[src];
}

// ---------------------------------------------------------------- rms norm

struct NormParams {
    uint cols;
    float eps;
};

// One SIMD group per row. Each lane takes every lanes-th element, so the lanes
// together read the row front to back, and simd_sum adds up what they found.
// groups: (row)
kernel void rms_norm(const device half* x [[buffer(0)]],
                     const device half* weight [[buffer(1)]],
                     device half* out [[buffer(2)]],
                     constant NormParams& p [[buffer(3)]],
                     uint group [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]],
                     ushort lanes [[threads_per_simdgroup]]) {
    const device half* row = x + (ulong)group * p.cols;
    float sum = 0.0f;
    for (uint i = lane; i < p.cols; i += lanes) {
        float v = row[i];
        sum += v * v;
    }
    sum = simd_sum(sum);
    float scale = rsqrt(sum / float(p.cols) + p.eps);
    device half* dst = out + (ulong)group * p.cols;
    for (uint i = lane; i < p.cols; i += lanes) {
        dst[i] = half(float(row[i]) * scale * float(weight[i]));
    }
}

// ---------------------------------------------------------------- matmul

struct MatmulParams {
    uint in_dim;
    uint out_dim;
    uint has_bias;
    uint rows; // only matmul_tiles looks at this
};

// out[n, o] = x[n, :] . w[o, :] (+ bias[o])
//
// One SIMD group computes MATMUL_ROWS consecutive outputs for one input row. The
// lanes split the dot products between them, four elements at a time, so that
// together they read each weight row front to back: that is the access pattern
// the memory system is fast at. A thread per output would instead have every
// lane walking a row of its own.
// groups: (output column / MATMUL_ROWS, row)
#define MATMUL_ROWS 4

kernel void matmul(const device half* x [[buffer(0)]],
                   const device half* w [[buffer(1)]],
                   const device half* bias [[buffer(2)]],
                   device half* out [[buffer(3)]],
                   constant MatmulParams& p [[buffer(4)]],
                   uint2 group [[threadgroup_position_in_grid]],
                   ushort lane [[thread_index_in_simdgroup]],
                   ushort lanes [[threads_per_simdgroup]]) {
    const device half* xr = x + (ulong)group.y * p.in_dim;
    uint whole = p.in_dim & ~3u;
    uint stride = 4 * lanes;
    for (uint r = 0; r < MATMUL_ROWS; r++) {
        uint o = group.x * MATMUL_ROWS + r;
        if (o >= p.out_dim) {
            break;
        }
        const device half* wr = w + (ulong)o * p.in_dim;
        float4 acc = float4(0.0f);
        for (uint i = 4 * lane; i < whole; i += stride) {
            float4 a = float4(*(const device packed_half4*)(xr + i));
            float4 b = float4(*(const device packed_half4*)(wr + i));
            acc += a * b;
        }
        float sum = acc.x + acc.y + acc.z + acc.w;
        // The up to three elements that did not fill a group of four.
        uint rest = whole + lane;
        if (rest < p.in_dim) {
            sum += float(xr[rest]) * float(wr[rest]);
        }
        sum = simd_sum(sum);
        if (lane == 0) {
            if (p.has_bias != 0) {
                sum += float(bias[o]);
            }
            out[(ulong)group.y * p.out_dim + o] = half(sum);
        }
    }
}

// The same product for prompts, a block of 32 rows by 32 outputs per threadgroup.
//
// The group walks the input dimension 32 elements at a time. For each step its 128
// threads first copy the two blocks involved (32 rows of input, 32 rows of weight)
// into threadgroup memory, eight neighbouring elements each, so device memory is
// read in long contiguous runs and every element that is read gets used 32 times.
// Then each of the four SIMD groups multiplies its eight rows against all 32
// outputs with the 8x8 matrix operations, summing in float.
//
// A step of 32 is also one block of ggml's quantized formats (see below), so a
// quantized weight is decoded right where it is copied: Q8_0 and Q4_0 weights go
// from the file to threadgroup memory without ever being floats in between.
//
// Needs in_dim to be a multiple of 32 and rows and out_dim multiples of 8; blocks
// that stick out past the end repeat the last row or output and are not stored.
// groups: (output column / 32, row / 32), 128 threads each
#define STAGE 32

// The three kinds of weight. stage() copies weights seg..seg + 8 of the block
// that starts at input i of an output row.
struct HalfWeights {
    const device half* w;
    uint in_dim;

    void stage(threadgroup half* dst, uint row, uint i, uint seg) const {
        const device half* src = w + (ulong)row * in_dim + i + seg;
        *(threadgroup packed_half4*)(dst) = *(const device packed_half4*)(src);
        *(threadgroup packed_half4*)(dst + 4) = *(const device packed_half4*)(src + 4);
    }
};

struct Q8Weights {
    const device uchar* w;
    uint in_dim;

    void stage(threadgroup half* dst, uint row, uint i, uint seg) const {
        const device uchar* block = w + ((ulong)row * (in_dim / 32) + i / 32) * 34;
        float scale = float(*(const device half*)block);
        const device uchar* q = block + 2 + seg;
        *(threadgroup packed_half4*)(dst) = half4(float4(*(const device packed_char4*)(q)) * scale);
        *(threadgroup packed_half4*)(dst + 4) = half4(float4(*(const device packed_char4*)(q + 4)) * scale);
    }
};

struct Q4Weights {
    const device uchar* w;
    uint in_dim;

    void stage(threadgroup half* dst, uint row, uint i, uint seg) const {
        const device uchar* block = w + ((ulong)row * (in_dim / 32) + i / 32) * 18;
        float scale = float(*(const device half*)block);
        // Weights 0..15 are the low nibbles of the 16 bytes, 16..31 the high ones.
        const device uchar* q = block + 2 + (seg & 15);
        uint shift = seg < 16 ? 0 : 4;
        uint4 a = (uint4(*(const device packed_uchar4*)(q)) >> shift) & 0x0F;
        uint4 b = (uint4(*(const device packed_uchar4*)(q + 4)) >> shift) & 0x0F;
        *(threadgroup packed_half4*)(dst) = half4((float4(a) - 8.0f) * scale);
        *(threadgroup packed_half4*)(dst + 4) = half4((float4(b) - 8.0f) * scale);
    }
};

template <typename Weights>
static inline void matmul_tiles_impl(const device half* x,
                                     Weights weights,
                                     device half* out,
                                     constant MatmulParams& p,
                                     uint2 group,
                                     ushort tid,
                                     ushort sg,
                                     threadgroup half* a_s,    // [row][k]
                                     threadgroup half* b_s,    // [output][k]
                                     threadgroup float* c_s) { // [row][output], for the result
    uint n0 = STAGE * group.y;
    uint o0 = STAGE * group.x;
    // This thread's share of each copy: eight elements of one row.
    uint line = tid / 4;
    uint seg = 8 * (tid % 4);
    const device half* x_src = x + (ulong)min(n0 + line, p.rows - 1) * p.in_dim + seg;
    uint w_row = min(o0 + line, p.out_dim - 1);
    threadgroup half* a_dst = a_s + line * STAGE + seg;
    threadgroup half* b_dst = b_s + line * STAGE + seg;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_half8x8 a;
    simdgroup_half8x8 b;

    for (uint i = 0; i < p.in_dim; i += STAGE) {
        *(threadgroup packed_half4*)(a_dst) = *(const device packed_half4*)(x_src + i);
        *(threadgroup packed_half4*)(a_dst + 4) = *(const device packed_half4*)(x_src + i + 4);
        weights.stage(b_dst, w_row, i, seg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < STAGE; k += 8) {
            simdgroup_load(a, a_s, STAGE, ulong2(k, 8 * sg));
            // b_s is [output][k]; loaded transposed it is the [k][output] block.
            simdgroup_load(b, b_s, STAGE, ulong2(k, 0), true);
            simdgroup_multiply_accumulate(acc0, a, b, acc0);
            simdgroup_load(b, b_s, STAGE, ulong2(k, 8), true);
            simdgroup_multiply_accumulate(acc1, a, b, acc1);
            simdgroup_load(b, b_s, STAGE, ulong2(k, 16), true);
            simdgroup_multiply_accumulate(acc2, a, b, acc2);
            simdgroup_load(b, b_s, STAGE, ulong2(k, 24), true);
            simdgroup_multiply_accumulate(acc3, a, b, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The sums go through threadgroup memory to be rounded to half: thread t of
    // a row writes the outputs t, t + 4, ... of it.
    simdgroup_store(acc0, c_s, STAGE, ulong2(0, 8 * sg));
    simdgroup_store(acc1, c_s, STAGE, ulong2(8, 8 * sg));
    simdgroup_store(acc2, c_s, STAGE, ulong2(16, 8 * sg));
    simdgroup_store(acc3, c_s, STAGE, ulong2(24, 8 * sg));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n0 + line < p.rows) {
        for (uint c = 4 * (tid % 4); c < STAGE; c += 16) {
            if (o0 + c < p.out_dim) {
                device half* dst = out + (ulong)(n0 + line) * p.out_dim + o0 + c;
                *(device packed_half4*)(dst) = half4(*(threadgroup packed_float4*)(c_s + line * STAGE + c));
            }
        }
    }
}

#define MATMUL_TILES(NAME, W_TYPE, WEIGHTS)                                      \
    kernel void NAME(const device half* x [[buffer(0)]],                         \
                     const device W_TYPE* w [[buffer(1)]],                       \
                     device half* out [[buffer(2)]],                             \
                     constant MatmulParams& p [[buffer(3)]],                     \
                     uint2 group [[threadgroup_position_in_grid]],               \
                     ushort tid [[thread_index_in_threadgroup]],                 \
                     ushort sg [[simdgroup_index_in_threadgroup]]) {             \
        threadgroup half a_s[STAGE * STAGE];                                     \
        threadgroup half b_s[STAGE * STAGE];                                     \
        threadgroup float c_s[STAGE * STAGE];                                    \
        matmul_tiles_impl(x, WEIGHTS{w, p.in_dim}, out, p, group, tid, sg, a_s, b_s, c_s); \
    }

MATMUL_TILES(matmul_tiles, half, HalfWeights)
MATMUL_TILES(matmul_tiles_q8_0, uchar, Q8Weights)
MATMUL_TILES(matmul_tiles_q4_0, uchar, Q4Weights)

// out[n, o] += bias[o], for the rows matmul_tiles produced.
// grid: (output column, row)
kernel void add_bias(const device half* bias [[buffer(0)]],
                     device half* out [[buffer(1)]],
                     constant MatmulParams& p [[buffer(2)]],
                     uint2 gid [[thread_position_in_grid]]) {
    ulong at = (ulong)gid.y * p.out_dim + gid.x;
    out[at] = half(float(out[at]) + float(bias[gid.x]));
}

// ---------------------------------------------------------------- quantized weights
//
// ggml's block formats: a row is cut into blocks of 32 weights, each block is an
// f16 scale followed by the weights as small integers.
//   Q8_0: 32 signed bytes, 34 bytes per block.
//   Q4_0: 16 bytes, weight j in the low nibble of byte j and weight j + 16 in the
//         high one, each nibble n standing for n - 8. 18 bytes per block.

struct DequantParams {
    uint blocks_per_row;
    uint use_ids;
};

// Decodes rows to half: row gid.y of the output is row ids[gid.y] of the weight,
// or simply row gid.y when use_ids is 0. One thread per block.
// grid: (block, row)
kernel void dequant_q8_0(const device uchar* w [[buffer(0)]],
                         const device uint* ids [[buffer(1)]],
                         device half* out [[buffer(2)]],
                         constant DequantParams& p [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    ulong src_row = p.use_ids != 0 ? ids[gid.y] : gid.y;
    const device uchar* block = w + (src_row * p.blocks_per_row + gid.x) * 34;
    float scale = float(*(const device half*)block);
    device half* dst = out + ((ulong)gid.y * p.blocks_per_row + gid.x) * 32;
    for (uint j = 0; j < 32; j += 4) {
        float4 q = float4(*(const device packed_char4*)(block + 2 + j));
        *(device packed_half4*)(dst + j) = half4(q * scale);
    }
}

kernel void dequant_q4_0(const device uchar* w [[buffer(0)]],
                         const device uint* ids [[buffer(1)]],
                         device half* out [[buffer(2)]],
                         constant DequantParams& p [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    ulong src_row = p.use_ids != 0 ? ids[gid.y] : gid.y;
    const device uchar* block = w + (src_row * p.blocks_per_row + gid.x) * 18;
    float scale = float(*(const device half*)block);
    device half* dst = out + ((ulong)gid.y * p.blocks_per_row + gid.x) * 32;
    for (uint j = 0; j < 16; j += 4) {
        uchar4 q = *(const device packed_uchar4*)(block + 2 + j);
        *(device packed_half4*)(dst + j) = half4((float4(q & 0x0F) - 8.0f) * scale);
        *(device packed_half4*)(dst + 16 + j) = half4((float4(q >> 4) - 8.0f) * scale);
    }
}

// The matmul kernel above with the weight decoded on the fly: the lanes of a SIMD
// group take one block each, multiply the integers with the input and apply the
// scale once per block. The weights never exist as floats in memory, so a token
// reads a quarter (Q4_0) or half (Q8_0) of the bytes an f16 model needs.
// groups: (output column / MATMUL_ROWS, row)
kernel void matmul_q8_0(const device half* x [[buffer(0)]],
                        const device uchar* w [[buffer(1)]],
                        const device half* bias [[buffer(2)]],
                        device half* out [[buffer(3)]],
                        constant MatmulParams& p [[buffer(4)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]],
                        ushort lanes [[threads_per_simdgroup]]) {
    const device half* xr = x + (ulong)group.y * p.in_dim;
    uint blocks = p.in_dim / 32;
    for (uint r = 0; r < MATMUL_ROWS; r++) {
        uint o = group.x * MATMUL_ROWS + r;
        if (o >= p.out_dim) {
            break;
        }
        const device uchar* wr = w + (ulong)o * blocks * 34;
        float sum = 0.0f;
        for (uint b = lane; b < blocks; b += lanes) {
            const device uchar* block = wr + b * 34;
            const device half* xb = xr + b * 32;
            float4 acc = float4(0.0f);
            for (uint j = 0; j < 32; j += 4) {
                float4 q = float4(*(const device packed_char4*)(block + 2 + j));
                acc += q * float4(*(const device packed_half4*)(xb + j));
            }
            sum += float(*(const device half*)block) * (acc.x + acc.y + acc.z + acc.w);
        }
        sum = simd_sum(sum);
        if (lane == 0) {
            if (p.has_bias != 0) {
                sum += float(bias[o]);
            }
            out[(ulong)group.y * p.out_dim + o] = half(sum);
        }
    }
}

kernel void matmul_q4_0(const device half* x [[buffer(0)]],
                        const device uchar* w [[buffer(1)]],
                        const device half* bias [[buffer(2)]],
                        device half* out [[buffer(3)]],
                        constant MatmulParams& p [[buffer(4)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]],
                        ushort lanes [[threads_per_simdgroup]]) {
    const device half* xr = x + (ulong)group.y * p.in_dim;
    uint blocks = p.in_dim / 32;
    for (uint r = 0; r < MATMUL_ROWS; r++) {
        uint o = group.x * MATMUL_ROWS + r;
        if (o >= p.out_dim) {
            break;
        }
        const device uchar* wr = w + (ulong)o * blocks * 18;
        float sum = 0.0f;
        for (uint b = lane; b < blocks; b += lanes) {
            const device uchar* block = wr + b * 18;
            const device half* xb = xr + b * 32;
            float4 acc = float4(0.0f);
            for (uint j = 0; j < 16; j += 4) {
                uchar4 q = *(const device packed_uchar4*)(block + 2 + j);
                acc += (float4(q & 0x0F) - 8.0f) * float4(*(const device packed_half4*)(xb + j));
                acc += (float4(q >> 4) - 8.0f) * float4(*(const device packed_half4*)(xb + 16 + j));
            }
            sum += float(*(const device half*)block) * (acc.x + acc.y + acc.z + acc.w);
        }
        sum = simd_sum(sum);
        if (lane == 0) {
            if (p.has_bias != 0) {
                sum += float(bias[o]);
            }
            out[(ulong)group.y * p.out_dim + o] = half(sum);
        }
    }
}

// ---------------------------------------------------------------- element-wise

kernel void add(const device half* a [[buffer(0)]],
                const device half* b [[buffer(1)]],
                device half* out [[buffer(2)]],
                uint gid [[thread_position_in_grid]]) {
    out[gid] = half(float(a[gid]) + float(b[gid]));
}

// silu(gate) * up
kernel void silu_mul(const device half* gate [[buffer(0)]],
                     const device half* up [[buffer(1)]],
                     device half* out [[buffer(2)]],
                     uint gid [[thread_position_in_grid]]) {
    float g = gate[gid];
    // exp(80) still fits in a float; below -80 the result is zero either way.
    float silu = g / (1.0f + exp(-max(g, -80.0f)));
    out[gid] = half(silu * float(up[gid]));
}

kernel void copy(const device half* src [[buffer(0)]],
                 device half* dst [[buffer(1)]],
                 uint gid [[thread_position_in_grid]]) {
    dst[gid] = src[gid];
}

// ---------------------------------------------------------------- rope

struct RopeParams {
    uint head_dim;
    uint n_heads;
    uint pos;
    uint interleaved;
};

// Rotates pair i of every head by (pos + row) * freqs[i].
// grid: (pair, head, row)
kernel void rope(const device half* x [[buffer(0)]],
                 const device float* freqs [[buffer(1)]],
                 device half* out [[buffer(2)]],
                 constant RopeParams& p [[buffer(3)]],
                 uint3 gid [[thread_position_in_grid]]) {
    uint base = (gid.z * p.n_heads + gid.y) * p.head_dim;
    uint a = p.interleaved != 0 ? base + 2 * gid.x : base + gid.x;
    uint b = p.interleaved != 0 ? a + 1 : a + p.head_dim / 2;
    // The angle gets large for far away positions, where the fast variants of
    // sin and cos lose accuracy.
    float angle = float(p.pos + gid.z) * freqs[gid.x];
    float c = precise::cos(angle);
    float s = precise::sin(angle);
    float x0 = x[a];
    float x1 = x[b];
    out[a] = half(x0 * c - x1 * s);
    out[b] = half(x0 * s + x1 * c);
}

// ---------------------------------------------------------------- attention
//
// Three passes over a float buffer of scores laid out as [row, head, position]:
// scaled dot products, softmax in place, then the weighted sum of the values.
// Query row r sits at position pos + r and sees positions 0..=pos + r.

struct AttnParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint pos;
    uint total; // positions per (row, head) in the scores buffer
    float scale;
};

// grid: (position, head, row)
kernel void attn_scores(const device half* q [[buffer(0)]],
                        const device half* k [[buffer(1)]],
                        device float* scores [[buffer(2)]],
                        constant AttnParams& p [[buffer(3)]],
                        uint3 gid [[thread_position_in_grid]]) {
    if (gid.x > p.pos + gid.z) {
        return;
    }
    uint kv_head = gid.y / (p.n_heads / p.n_kv_heads);
    const device half* qr = q + ((ulong)gid.z * p.n_heads + gid.y) * p.head_dim;
    const device half* kr = k + ((ulong)gid.x * p.n_kv_heads + kv_head) * p.head_dim;
    float4 acc = float4(0.0f);
    uint i = 0;
    for (; i + 4 <= p.head_dim; i += 4) {
        acc += float4(*(const device packed_half4*)(qr + i)) * float4(*(const device packed_half4*)(kr + i));
    }
    float sum = acc.x + acc.y + acc.z + acc.w;
    for (; i < p.head_dim; i++) {
        sum += float(qr[i]) * float(kr[i]);
    }
    scores[((ulong)gid.z * p.n_heads + gid.y) * p.total + gid.x] = sum * p.scale;
}

// groups: (head, row), one SIMD group each
kernel void attn_softmax(device float* scores [[buffer(0)]],
                         constant AttnParams& p [[buffer(1)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_simdgroup]],
                         ushort lanes [[threads_per_simdgroup]]) {
    device float* s = scores + ((ulong)group.y * p.n_heads + group.x) * p.total;
    uint n = p.pos + group.y + 1;
    // Lanes past the end have nothing; -FLT_MAX leaves the maximum alone.
    float top = -FLT_MAX;
    for (uint t = lane; t < n; t += lanes) {
        top = max(top, s[t]);
    }
    top = simd_max(top);
    float sum = 0.0f;
    for (uint t = lane; t < n; t += lanes) {
        float e = exp(s[t] - top);
        s[t] = e;
        sum += e;
    }
    float inv = 1.0f / simd_sum(sum);
    for (uint t = lane; t < n; t += lanes) {
        s[t] *= inv;
    }
}

// One SIMD group per eight output elements, the lanes sharing the sum over
// positions. For decoding: a single row over a long context is one long sum per
// element, and taking eight neighbours at once reads each row of the value cache
// in runs instead of one element at a time. Needs head_dim to be a multiple of 8.
// groups: (element of the head / 8, head, row)
kernel void attn_out(const device float* scores [[buffer(0)]],
                     const device half* v [[buffer(1)]],
                     device half* out [[buffer(2)]],
                     constant AttnParams& p [[buffer(3)]],
                     uint3 group [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]],
                     ushort lanes [[threads_per_simdgroup]]) {
    uint kv_head = group.y / (p.n_heads / p.n_kv_heads);
    const device float* s = scores + ((ulong)group.z * p.n_heads + group.y) * p.total;
    const device half* vc = v + (ulong)kv_head * p.head_dim + 8 * group.x;
    ulong stride = (ulong)p.n_kv_heads * p.head_dim;
    uint n = p.pos + group.z + 1;
    float4 lo = float4(0.0f);
    float4 hi = float4(0.0f);
    for (uint t = lane; t < n; t += lanes) {
        const device half* row = vc + t * stride;
        lo += s[t] * float4(*(const device packed_half4*)(row));
        hi += s[t] * float4(*(const device packed_half4*)(row + 4));
    }
    lo = simd_sum(lo);
    hi = simd_sum(hi);
    if (lane == 0) {
        device half* dst = out + ((ulong)group.z * p.n_heads + group.y) * p.head_dim + 8 * group.x;
        *(device packed_half4*)(dst) = half4(lo);
        *(device packed_half4*)(dst + 4) = half4(hi);
    }
}

// The same sum with one thread per eight output elements. With many query rows
// there are enough of those to fill the GPU without splitting each sum, and
// this is several times faster than attn_out there.
// grid: (element of the head / 8, head, row)
kernel void attn_out_wide(const device float* scores [[buffer(0)]],
                          const device half* v [[buffer(1)]],
                          device half* out [[buffer(2)]],
                          constant AttnParams& p [[buffer(3)]],
                          uint3 gid [[thread_position_in_grid]]) {
    uint kv_head = gid.y / (p.n_heads / p.n_kv_heads);
    const device float* s = scores + ((ulong)gid.z * p.n_heads + gid.y) * p.total;
    const device half* vc = v + (ulong)kv_head * p.head_dim + 8 * gid.x;
    ulong stride = (ulong)p.n_kv_heads * p.head_dim;
    uint n = p.pos + gid.z + 1;
    float4 lo = float4(0.0f);
    float4 hi = float4(0.0f);
    for (uint t = 0; t < n; t++) {
        const device half* row = vc + t * stride;
        lo += s[t] * float4(*(const device packed_half4*)(row));
        hi += s[t] * float4(*(const device packed_half4*)(row + 4));
    }
    device half* dst = out + ((ulong)gid.z * p.n_heads + gid.y) * p.head_dim + 8 * gid.x;
    *(device packed_half4*)(dst) = half4(lo);
    *(device packed_half4*)(dst + 4) = half4(hi);
}

// One thread per output element, for heads whose size is not a multiple of 8.
// grid: (element of the head, head, row)
kernel void attn_out_rows(const device float* scores [[buffer(0)]],
                     const device half* v [[buffer(1)]],
                     device half* out [[buffer(2)]],
                     constant AttnParams& p [[buffer(3)]],
                     uint3 gid [[thread_position_in_grid]]) {
    uint kv_head = gid.y / (p.n_heads / p.n_kv_heads);
    const device float* s = scores + ((ulong)gid.z * p.n_heads + gid.y) * p.total;
    const device half* vc = v + (ulong)kv_head * p.head_dim + gid.x;
    ulong stride = (ulong)p.n_kv_heads * p.head_dim;
    uint n = p.pos + gid.z + 1;
    float sum = 0.0f;
    for (uint t = 0; t < n; t++) {
        sum += s[t] * float(vc[t * stride]);
    }
    out[((ulong)gid.z * p.n_heads + gid.y) * p.head_dim + gid.x] = half(sum);
}
