//! Scaled dot-product attention over a key/value cache.

use super::matmul::dot;

#[derive(Debug, Clone, Copy)]
pub struct Heads {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

/// Causal attention for `n` new tokens.
///
/// `q` is `[n, n_heads * head_dim]` and row `t` is the token at position `pos + t`.
/// `k` and `v` are the cache, `[>= pos + n, n_kv_heads * head_dim]`, already holding
/// the rows for the new tokens. Token `pos + t` sees cache rows `0..=pos + t` and
/// nothing after, which is all the causal mask amounts to when keys are cached.
///
/// With grouped-query attention several query heads read the same key/value head:
/// query head `h` uses kv head `h / (n_heads / n_kv_heads)`.
pub fn attention(q: &[f32], k: &[f32], v: &[f32], heads: Heads, pos: usize, out: &mut [f32]) {
    let Heads {
        n_heads,
        n_kv_heads,
        head_dim,
    } = heads;
    let q_width = n_heads * head_dim;
    let kv_width = n_kv_heads * head_dim;
    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    debug_assert_eq!(q.len(), out.len());
    debug_assert!(k.len() >= (pos + q.len() / q_width) * kv_width && k.len() == v.len());

    let mut scores = Vec::with_capacity(pos + q.len() / q_width);
    for (t, (q_row, out_row)) in q.chunks_exact(q_width).zip(out.chunks_exact_mut(q_width)).enumerate() {
        let context = pos + t + 1;
        for h in 0..n_heads {
            let q_head = &q_row[h * head_dim..(h + 1) * head_dim];
            let kv = (h / group) * head_dim;

            scores.clear();
            for j in 0..context {
                let k_head = &k[j * kv_width + kv..j * kv_width + kv + head_dim];
                scores.push(dot(q_head, k_head) * scale);
            }
            softmax(&mut scores);

            let out_head = &mut out_row[h * head_dim..(h + 1) * head_dim];
            out_head.fill(0.0);
            for (j, &weight) in scores.iter().enumerate() {
                let v_head = &v[j * kv_width + kv..j * kv_width + kv + head_dim];
                for (o, value) in out_head.iter_mut().zip(v_head) {
                    *o += weight * value;
                }
            }
        }
    }
}

/// In-place softmax. Subtracting the maximum first keeps `exp` from overflowing.
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for value in x.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    for value in x.iter_mut() {
        *value /= sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
    }

    #[test]
    fn softmax_sums_to_one_and_survives_large_inputs() {
        let mut x = [1.0, 2.0, 3.0];
        softmax(&mut x);
        assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(x[2] > x[1] && x[1] > x[0]);

        let mut x = [1000.0, 1000.0];
        softmax(&mut x);
        assert_eq!(x, [0.5, 0.5]);
    }

    #[test]
    fn first_token_just_copies_its_own_value() {
        // With one row in the cache the softmax is over a single score.
        let heads = Heads {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 2,
        };
        let mut out = [0.0; 2];
        attention(&[0.3, -0.9], &[5.0, 5.0], &[7.0, -2.0], heads, 0, &mut out);
        assert!(close(&out, &[7.0, -2.0]));
    }

    #[test]
    fn rows_do_not_see_later_positions() {
        let heads = Heads {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 2,
        };
        let q = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let k = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let v = [1.0, 0.0, 3.0, 0.0, 8.0, 0.0];
        let mut out = [0.0; 6];
        attention(&q, &k, &v, heads, 0, &mut out);
        // Equal scores, so each row is the mean of the values it is allowed to see.
        assert!(close(&out, &[1.0, 0.0, 2.0, 0.0, 4.0, 0.0]));
    }

    #[test]
    fn decoding_one_token_at_a_time_matches_a_single_pass() {
        let heads = Heads {
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
        };
        let n = 5;
        let wave = |len: usize, seed: f32| -> Vec<f32> { (0..len).map(|i| (i as f32 * seed).sin()).collect() };
        let q = wave(n * 16, 0.37);
        let k = wave(n * 8, 0.91);
        let v = wave(n * 8, 1.73);

        let mut all = vec![0.0; n * 16];
        attention(&q, &k, &v, heads, 0, &mut all);

        for t in 0..n {
            let mut one = vec![0.0; 16];
            attention(&q[t * 16..(t + 1) * 16], &k, &v, heads, t, &mut one);
            assert!(close(&one, &all[t * 16..(t + 1) * 16]), "row {t}");
        }
    }

    #[test]
    fn grouped_heads_share_their_kv_head() {
        // Two query heads, one kv head: identical queries must give identical outputs,
        // and both must read from the only kv head there is.
        let heads = Heads {
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 2,
        };
        let q = [0.5, 1.0, 0.5, 1.0];
        let mut out = [0.0; 4];
        attention(&q, &[1.0, 2.0], &[9.0, -4.0], heads, 0, &mut out);
        assert!(close(&out, &[9.0, -4.0, 9.0, -4.0]));
    }

    #[test]
    fn a_sharp_score_selects_one_value() {
        let heads = Heads {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 2,
        };
        // The query at position 1 matches key 0 far better than key 1.
        let k = [100.0, 0.0, -100.0, 0.0];
        let v = [1.0, 2.0, 3.0, 4.0];
        let mut out = [0.0; 2];
        attention(&[1.0, 0.0], &k, &v, heads, 1, &mut out);
        assert!(close(&out, &[1.0, 2.0]));
    }
}
