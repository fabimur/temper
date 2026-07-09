//! Rotary position embeddings.

use temper_core::RopeLayout;

/// Rotation frequencies `base^(-2i/d)` for `i` in `0..d/2`.
pub fn frequencies(head_dim: usize, base: f32) -> Vec<f32> {
    (0..head_dim / 2)
        .map(|i| base.powf(-((2 * i) as f32) / head_dim as f32))
        .collect()
}

/// Rotates every head of every row of `x` in place.
///
/// `x` is `[n, heads * head_dim]` with `head_dim = 2 * freqs.len()`, and row `t`
/// sits at position `pos + t`. Each pair of elements is rotated by
/// `position * freqs[i]`; the layout decides which elements form pair `i`.
pub fn rope(x: &mut [f32], n_heads: usize, pos: usize, freqs: &[f32], layout: RopeLayout) {
    let half = freqs.len();
    let head_dim = 2 * half;
    debug_assert_eq!(x.len() % (n_heads * head_dim), 0);

    let mut cos = vec![0.0f32; half];
    let mut sin = vec![0.0f32; half];
    for (t, row) in x.chunks_exact_mut(n_heads * head_dim).enumerate() {
        let position = (pos + t) as f32;
        for i in 0..half {
            (sin[i], cos[i]) = (position * freqs[i]).sin_cos();
        }
        for head in row.chunks_exact_mut(head_dim) {
            for i in 0..half {
                let (a, b) = match layout {
                    RopeLayout::Interleaved => (2 * i, 2 * i + 1),
                    RopeLayout::Halves => (i, i + half),
                };
                let (x0, x1) = (head[a], head[b]);
                head[a] = x0 * cos[i] - x1 * sin[i];
                head[b] = x0 * sin[i] + x1 * cos[i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_2;

    use super::*;

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
    }

    #[test]
    fn frequencies_start_at_one_and_decay() {
        let freqs = frequencies(8, 10000.0);
        assert_eq!(freqs.len(), 4);
        assert_eq!(freqs[0], 1.0);
        assert!((freqs[1] - 0.1).abs() < 1e-6);
        assert!((freqs[3] - 0.001).abs() < 1e-7);
    }

    #[test]
    fn position_zero_is_the_identity() {
        let original: Vec<f32> = (0..16).map(|i| i as f32).collect();
        for layout in [RopeLayout::Interleaved, RopeLayout::Halves] {
            let mut x = original.clone();
            rope(&mut x, 2, 0, &frequencies(8, 10000.0), layout);
            assert!(close(&x, &original));
        }
    }

    #[test]
    fn layouts_pair_different_elements() {
        // One head of four elements, quarter turn on the first pair only.
        let freqs = [FRAC_PI_2, 0.0];

        let mut x = [1.0, 2.0, 3.0, 4.0];
        rope(&mut x, 1, 1, &freqs, RopeLayout::Interleaved);
        // (1, 2) -> (-2, 1); (3, 4) untouched.
        assert!(close(&x, &[-2.0, 1.0, 3.0, 4.0]));

        let mut x = [1.0, 2.0, 3.0, 4.0];
        rope(&mut x, 1, 1, &freqs, RopeLayout::Halves);
        // (1, 3) -> (-3, 1); (2, 4) untouched.
        assert!(close(&x, &[-3.0, 2.0, 1.0, 4.0]));
    }

    #[test]
    fn rows_advance_the_position_and_norms_are_kept() {
        let freqs = frequencies(4, 100.0);
        let mut rows = [0.3, -1.2, 0.7, 2.0, 0.3, -1.2, 0.7, 2.0];
        rope(&mut rows, 1, 5, &freqs, RopeLayout::Halves);

        // Second row of a call at pos 5 is the same as a single row at pos 6.
        let mut single = [0.3, -1.2, 0.7, 2.0];
        rope(&mut single, 1, 6, &freqs, RopeLayout::Halves);
        assert!(close(&rows[4..], &single));

        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>();
        assert!((norm(&rows[..4]) - norm(&[0.3, -1.2, 0.7, 2.0])).abs() < 1e-5);
    }

    #[test]
    fn dot_products_depend_only_on_the_distance() {
        // The point of RoPE: <rope(q, m), rope(k, n)> is a function of m - n.
        let freqs = frequencies(8, 10000.0);
        let q: Vec<f32> = (0..8).map(|i| (i as f32 * 0.7).sin()).collect();
        let k: Vec<f32> = (0..8).map(|i| (i as f32 * 1.3).cos()).collect();
        let score = |m: usize, n: usize, layout| {
            let (mut q, mut k) = (q.clone(), k.clone());
            rope(&mut q, 1, m, &freqs, layout);
            rope(&mut k, 1, n, &freqs, layout);
            q.iter().zip(&k).map(|(a, b)| a * b).sum::<f32>()
        };
        for layout in [RopeLayout::Interleaved, RopeLayout::Halves] {
            assert!((score(3, 1, layout) - score(40, 38, layout)).abs() < 1e-4);
            assert!((score(3, 1, layout) - score(3, 2, layout)).abs() > 1e-3);
        }
    }
}
