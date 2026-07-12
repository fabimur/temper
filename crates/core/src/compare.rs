//! Comparing tensors against a reference.

/// Largest absolute difference between `got` and `want`, relative to the largest
/// magnitude in `want`.
///
/// Normalizing by the tensor's scale rather than element by element keeps values
/// that happen to be close to zero from dominating: an activation of 1e-7 computed
/// as 2e-7 is not a 100% error in any sense that matters.
///
/// Returns infinity when the lengths differ or anything is not finite, so that a
/// `diff < tolerance` check fails.
pub fn max_rel_diff(got: &[f32], want: &[f32]) -> f32 {
    if got.len() != want.len() || got.iter().chain(want).any(|v| !v.is_finite()) {
        return f32::INFINITY;
    }
    let scale = want.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
    let diff = got.iter().zip(want).fold(0.0f32, |acc, (g, w)| acc.max((g - w).abs()));
    if scale == 0.0 { diff } else { diff / scale }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_relative_to_the_reference_scale() {
        assert_eq!(max_rel_diff(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
        assert!((max_rel_diff(&[100.0, 1.0], &[100.0, 2.0]) - 0.01).abs() < 1e-7);
        // Tiny values next to large ones do not blow the result up.
        assert!(max_rel_diff(&[2e-7, 50.0], &[1e-7, 50.0]) < 1e-8);
    }

    #[test]
    fn fails_closed() {
        assert_eq!(max_rel_diff(&[1.0], &[1.0, 2.0]), f32::INFINITY);
        assert_eq!(max_rel_diff(&[f32::NAN], &[1.0]), f32::INFINITY);
        assert_eq!(max_rel_diff(&[1.0], &[f32::INFINITY]), f32::INFINITY);
        assert_eq!(max_rel_diff(&[0.5], &[0.0]), 0.5);
    }
}
