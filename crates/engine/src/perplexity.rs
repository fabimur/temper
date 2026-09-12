//! Perplexity of a text under a model.
//!
//! The procedure is the one llama.cpp's perplexity tool uses, so that the two
//! numbers can be compared directly: the text is cut into windows of `context`
//! tokens, each window is evaluated on its own, and only the second half of a
//! window is scored, where the model has at least half a window of context.

use temper_core::Backend;
use temper_models::Llama;

use crate::error::{EngineError, Result};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Perplexity {
    /// `exp` of the mean negative log-likelihood per scored token.
    pub perplexity: f64,
    /// How many tokens were scored.
    pub tokens: usize,
    pub windows: usize,
}

/// Scores `tokens` in windows of `context`. Stops after `max_windows` windows if
/// given. `progress` is called after each window with the windows done so far and
/// the running perplexity.
pub fn perplexity<B: Backend>(
    model: &Llama<B>,
    backend: &B,
    tokens: &[u32],
    context: usize,
    max_windows: Option<usize>,
    mut progress: impl FnMut(usize, f64),
) -> Result<Perplexity> {
    if context < 2 {
        return Err(EngineError::PromptTooLong {
            tokens: 2,
            capacity: context,
        });
    }
    let windows = (tokens.len() / context).min(max_windows.unwrap_or(usize::MAX));
    if windows == 0 {
        return Err(EngineError::EmptyPrompt);
    }
    let vocab = model.config().vocab_size;
    let first = context / 2;
    let mut cache = model.new_cache(backend, context)?;
    let mut nll = 0.0f64;
    let mut scored = 0usize;

    for (done, window) in tokens.chunks_exact(context).take(windows).enumerate() {
        cache.clear();
        let logits = model.forward_all(backend, window, &mut cache)?;
        // Position j predicts token j + 1.
        for j in first..context - 1 {
            nll -= log_probability(&logits[j * vocab..(j + 1) * vocab], window[j + 1] as usize);
            scored += 1;
        }
        progress(done + 1, (nll / scored as f64).exp());
    }
    Ok(Perplexity {
        perplexity: (nll / scored as f64).exp(),
        tokens: scored,
        windows,
    })
}

/// `log softmax(logits)[target]`, in f64.
fn log_probability(logits: &[f32], target: usize) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&l| f64::from(l - max).exp()).sum();
    f64::from(logits[target] - max) - sum.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_probabilities_of_a_known_distribution() {
        // Probabilities 0.1, 0.2, 0.7, shifted by a constant that must not matter.
        let logits: Vec<f32> = [0.1f32, 0.2, 0.7].iter().map(|p| p.ln() + 50.0).collect();
        for (target, p) in [0.1f64, 0.2, 0.7].iter().enumerate() {
            assert!((log_probability(&logits, target) - p.ln()).abs() < 1e-5);
        }
        // Uniform logits: every token has probability 1/n.
        assert!((log_probability(&[3.0; 8], 5) - (1.0f64 / 8.0).ln()).abs() < 1e-9);
    }
}
