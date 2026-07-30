//! Dense matrix products.

/// Dot product with eight independent accumulators.
///
/// A plain `zip().map().sum()` is a single dependency chain: float addition is not
/// associative, so the compiler has to add in order and cannot vectorize it. Eight
/// accumulators give it eight chains, which it turns into two NEON registers.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    const LANES: usize = 8;
    let mut acc = [0.0f32; LANES];
    let a_chunks = a.chunks_exact(LANES);
    let b_chunks = b.chunks_exact(LANES);
    let (a_tail, b_tail) = (a_chunks.remainder(), b_chunks.remainder());
    for (ca, cb) in a_chunks.zip(b_chunks) {
        for i in 0..LANES {
            acc[i] += ca[i] * cb[i];
        }
    }
    let mut sum = (acc[0] + acc[4]) + (acc[1] + acc[5]) + (acc[2] + acc[6]) + (acc[3] + acc[7]);
    for (x, y) in a_tail.iter().zip(b_tail) {
        sum += x * y;
    }
    sum
}

/// Below this many multiply-adds a matmul is not worth handing to other threads.
const PARALLEL_THRESHOLD: usize = 1 << 18;

/// [`matmul`] over several threads.
///
/// Each thread gets a contiguous piece of the output: whole rows when there are many
/// input rows (a prompt), a range of output columns when there is one (decoding).
/// Every element is still computed by the same `dot`, so the result is identical
/// to the single-threaded one.
pub fn matmul_parallel(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    in_dim: usize,
    out_dim: usize,
    out: &mut [f32],
    threads: usize,
) {
    let rows = x.len() / in_dim.max(1);
    if threads <= 1 || rows * in_dim * out_dim < PARALLEL_THRESHOLD {
        return matmul(x, w, bias, in_dim, out_dim, out);
    }
    if rows >= threads {
        let rows_per_thread = rows.div_ceil(threads);
        std::thread::scope(|scope| {
            let x_chunks = x.chunks(rows_per_thread * in_dim);
            let out_chunks = out.chunks_mut(rows_per_thread * out_dim);
            for (x_chunk, out_chunk) in x_chunks.zip(out_chunks) {
                scope.spawn(move || matmul(x_chunk, w, bias, in_dim, out_dim, out_chunk));
            }
        });
    } else {
        let cols_per_thread = out_dim.div_ceil(threads);
        for (x_row, out_row) in x.chunks_exact(in_dim).zip(out.chunks_exact_mut(out_dim)) {
            std::thread::scope(|scope| {
                for (i, out_chunk) in out_row.chunks_mut(cols_per_thread).enumerate() {
                    let start = i * cols_per_thread;
                    let w_chunk = &w[start * in_dim..(start + out_chunk.len()) * in_dim];
                    let bias_chunk = bias.map(|bias| &bias[start..start + out_chunk.len()]);
                    scope.spawn(move || matmul(x_row, w_chunk, bias_chunk, in_dim, out_chunk.len(), out_chunk));
                }
            });
        }
    }
}

/// `out[n, o] = x[n, :] · w[o, :] (+ bias[o])`.
///
/// `x` is `[n, in_dim]`, `w` is `[out_dim, in_dim]` (one row per output, the way
/// both PyTorch and GGUF store linear layers) and `out` is `[n, out_dim]`.
pub fn matmul(x: &[f32], w: &[f32], bias: Option<&[f32]>, in_dim: usize, out_dim: usize, out: &mut [f32]) {
    debug_assert_eq!(w.len(), in_dim * out_dim);
    debug_assert_eq!(x.len() / in_dim * out_dim, out.len());
    for (x_row, out_row) in x.chunks_exact(in_dim).zip(out.chunks_exact_mut(out_dim)) {
        for (o, w_row) in out_row.iter_mut().zip(w.chunks_exact(in_dim)) {
            *o = dot(x_row, w_row);
        }
        if let Some(bias) = bias {
            for (o, b) in out_row.iter_mut().zip(bias) {
                *o += b;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_handles_lengths_around_the_lane_count() {
        for n in [0, 1, 7, 8, 9, 16, 31, 100] {
            let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 - 3.0).collect();
            let b: Vec<f32> = (0..n).map(|i| 1.0 - i as f32 * 0.25).collect();
            let expected: f64 = a.iter().zip(&b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
            let got = f64::from(dot(&a, &b));
            assert!(
                (got - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                "n={n}: {got} vs {expected}"
            );
        }
    }

    #[test]
    fn matmul_matches_a_hand_computed_product() {
        // x: [2, 3], w: [2, 3] -> out: [2, 2]
        let x = [1.0, 2.0, 3.0, -1.0, 0.0, 1.0];
        let w = [1.0, 0.0, -1.0, 0.5, 0.5, 0.5];
        let mut out = [0.0; 4];
        matmul(&x, &w, None, 3, 2, &mut out);
        assert_eq!(out, [-2.0, 3.0, -2.0, 0.0]);

        matmul(&x, &w, Some(&[10.0, -1.0]), 3, 2, &mut out);
        assert_eq!(out, [8.0, 2.0, 8.0, -1.0]);
    }

    #[test]
    fn the_parallel_version_gives_identical_results() {
        let wave = |len: usize, seed: f32| -> Vec<f32> { (0..len).map(|i| (i as f32 * seed).sin()).collect() };
        // One row (split by output columns) and many rows (split by rows), with sizes
        // that do not divide evenly by the thread count.
        for (rows, in_dim, out_dim) in [(1, 640, 517), (13, 130, 211), (2, 700, 300)] {
            let x = wave(rows * in_dim, 0.37);
            let w = wave(out_dim * in_dim, 0.11);
            let bias = wave(out_dim, 1.9);
            for bias in [None, Some(bias.as_slice())] {
                let mut expected = vec![0.0; rows * out_dim];
                matmul(&x, &w, bias, in_dim, out_dim, &mut expected);
                for threads in [2, 3, 8] {
                    let mut got = vec![0.0; rows * out_dim];
                    matmul_parallel(&x, &w, bias, in_dim, out_dim, &mut got, threads);
                    assert_eq!(got, expected, "{rows}x{in_dim}x{out_dim} on {threads} threads");
                }
            }
        }
    }
}
