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

// The same product for a block of 8 rows by 8 outputs at a time, with the matrix
// operations of a SIMD group: out[n0.., o0..] = sum over i of X[n0.., i..] * Wt[i.., o0..].
// Much faster than the kernel above when there are many rows (a prompt), because
// every weight that is loaded is used for eight rows.
// Needs in_dim and out_dim to be multiples of 8. Rows that do not fill a block go
// through the kernel above.
// One SIMD group takes 4 blocks of rows for one block of outputs, so each
// block of weights it loads is used 4 times.
// groups: (output column / 8, row / 32)
kernel void matmul_tiles(const device half* x [[buffer(0)]],
                         const device half* w [[buffer(1)]],
                         device half* out [[buffer(2)]],
                         constant MatmulParams& p [[buffer(3)]],
                         uint2 group [[threadgroup_position_in_grid]]) {
    ulong o0 = 8 * group.x;
    // When the rows run out before the group does, the spare blocks redo the
    // last one. Writing the same values twice is harmless and keeps the loop
    // free of branches.
    ulong last_block = p.rows - 8;
    ulong n0 = min((ulong)(32 * group.y + 0), last_block);
    ulong n1 = min((ulong)(32 * group.y + 8), last_block);
    ulong n2 = min((ulong)(32 * group.y + 16), last_block);
    ulong n3 = min((ulong)(32 * group.y + 24), last_block);
    simdgroup_half8x8 b;
    simdgroup_half8x8 a0;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_half8x8 a1;
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_half8x8 a2;
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_half8x8 a3;
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint last = p.in_dim - 8;
    for (uint i = 0; i < last; i += 8) {
        // The weight is [out, in]; loading it transposed gives the [in, out] block.
        simdgroup_load(b, w, p.in_dim, ulong2(i, o0), true);
        simdgroup_load(a0, x, p.in_dim, ulong2(i, n0));
        simdgroup_multiply_accumulate(acc0, a0, b, acc0);
        simdgroup_load(a1, x, p.in_dim, ulong2(i, n1));
        simdgroup_multiply_accumulate(acc1, a1, b, acc1);
        simdgroup_load(a2, x, p.in_dim, ulong2(i, n2));
        simdgroup_multiply_accumulate(acc2, a2, b, acc2);
        simdgroup_load(a3, x, p.in_dim, ulong2(i, n3));
        simdgroup_multiply_accumulate(acc3, a3, b, acc3);
    }
    // The last step rounds the float sums to half on the way out.
    simdgroup_half8x8 result;
    simdgroup_load(b, w, p.in_dim, ulong2(last, o0), true);
    simdgroup_load(a0, x, p.in_dim, ulong2(last, n0));
    simdgroup_multiply_accumulate(result, a0, b, acc0);
    simdgroup_store(result, out, p.out_dim, ulong2(o0, n0));
    simdgroup_load(a1, x, p.in_dim, ulong2(last, n1));
    simdgroup_multiply_accumulate(result, a1, b, acc1);
    simdgroup_store(result, out, p.out_dim, ulong2(o0, n1));
    simdgroup_load(a2, x, p.in_dim, ulong2(last, n2));
    simdgroup_multiply_accumulate(result, a2, b, acc2);
    simdgroup_store(result, out, p.out_dim, ulong2(o0, n2));
    simdgroup_load(a3, x, p.in_dim, ulong2(last, n3));
    simdgroup_multiply_accumulate(result, a3, b, acc3);
    simdgroup_store(result, out, p.out_dim, ulong2(o0, n3));
}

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
        acc += float4(qr[i], qr[i + 1], qr[i + 2], qr[i + 3]) * float4(kr[i], kr[i + 1], kr[i + 2], kr[i + 3]);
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

// One SIMD group per output element, the lanes sharing the sum over positions.
// For decoding: a single row over a long context is one long sum per element.
// groups: (element of the head, head, row)
kernel void attn_out(const device float* scores [[buffer(0)]],
                     const device half* v [[buffer(1)]],
                     device half* out [[buffer(2)]],
                     constant AttnParams& p [[buffer(3)]],
                     uint3 group [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]],
                     ushort lanes [[threads_per_simdgroup]]) {
    uint kv_head = group.y / (p.n_heads / p.n_kv_heads);
    const device float* s = scores + ((ulong)group.z * p.n_heads + group.y) * p.total;
    const device half* vc = v + (ulong)kv_head * p.head_dim + group.x;
    ulong stride = (ulong)p.n_kv_heads * p.head_dim;
    uint n = p.pos + group.z + 1;
    float sum = 0.0f;
    for (uint t = lane; t < n; t += lanes) {
        sum += s[t] * float(vc[t * stride]);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        out[((ulong)group.z * p.n_heads + group.y) * p.head_dim + group.x] = half(sum);
    }
}

// The same sum with one thread per output element. With many query rows there
// are enough elements to fill the GPU without splitting each sum, and this is
// several times faster than attn_out there.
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
