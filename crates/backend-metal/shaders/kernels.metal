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

// grid: (row)
kernel void rms_norm(const device half* x [[buffer(0)]],
                     const device half* weight [[buffer(1)]],
                     device half* out [[buffer(2)]],
                     constant NormParams& p [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
    const device half* row = x + (ulong)gid * p.cols;
    float sum = 0.0f;
    for (uint i = 0; i < p.cols; i++) {
        float v = row[i];
        sum += v * v;
    }
    float scale = rsqrt(sum / float(p.cols) + p.eps);
    device half* dst = out + (ulong)gid * p.cols;
    for (uint i = 0; i < p.cols; i++) {
        dst[i] = half(float(row[i]) * scale * float(weight[i]));
    }
}

// ---------------------------------------------------------------- matmul

struct MatmulParams {
    uint in_dim;
    uint out_dim;
    uint has_bias;
};

// out[n, o] = x[n, :] . w[o, :] (+ bias[o])
// grid: (output column, row)
kernel void matmul(const device half* x [[buffer(0)]],
                   const device half* w [[buffer(1)]],
                   const device half* bias [[buffer(2)]],
                   device half* out [[buffer(3)]],
                   constant MatmulParams& p [[buffer(4)]],
                   uint2 gid [[thread_position_in_grid]]) {
    const device half* xr = x + (ulong)gid.y * p.in_dim;
    const device half* wr = w + (ulong)gid.x * p.in_dim;
    float4 acc = float4(0.0f);
    uint i = 0;
    for (; i + 4 <= p.in_dim; i += 4) {
        acc += float4(xr[i], xr[i + 1], xr[i + 2], xr[i + 3]) * float4(wr[i], wr[i + 1], wr[i + 2], wr[i + 3]);
    }
    float sum = acc.x + acc.y + acc.z + acc.w;
    for (; i < p.in_dim; i++) {
        sum += float(xr[i]) * float(wr[i]);
    }
    if (p.has_bias != 0) {
        sum += float(bias[gid.x]);
    }
    out[(ulong)gid.y * p.out_dim + gid.x] = half(sum);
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

// grid: (head, row)
kernel void attn_softmax(device float* scores [[buffer(0)]],
                         constant AttnParams& p [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    device float* s = scores + ((ulong)gid.y * p.n_heads + gid.x) * p.total;
    uint n = p.pos + gid.y + 1;
    float top = s[0];
    for (uint t = 1; t < n; t++) {
        top = max(top, s[t]);
    }
    float sum = 0.0f;
    for (uint t = 0; t < n; t++) {
        float e = exp(s[t] - top);
        s[t] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    for (uint t = 0; t < n; t++) {
        s[t] *= inv;
    }
}

// grid: (element of the head, head, row)
kernel void attn_out(const device float* scores [[buffer(0)]],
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
