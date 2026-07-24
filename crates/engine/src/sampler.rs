//! Turning logits into the next token.

use crate::rng::Rng;

#[derive(Debug, Clone, PartialEq)]
pub struct SamplerConfig {
    /// 0 picks the most likely token every time. Higher values flatten the distribution.
    pub temperature: f32,
    /// Keep only the `k` most likely tokens. 0 disables.
    pub top_k: usize,
    /// Keep the smallest set of tokens whose probability adds up to `p`. 1 disables.
    pub top_p: f32,
    /// Drop tokens less likely than `min_p` times the most likely one. 0 disables.
    pub min_p: f32,
    /// Divide the logit of tokens seen recently by this. 1 disables.
    pub repetition_penalty: f32,
    /// Subtract this from a token's logit once per recent occurrence.
    pub frequency_penalty: f32,
    /// Subtract this from the logit of any token seen recently.
    pub presence_penalty: f32,
    /// How many of the most recent tokens the three penalties look at.
    pub penalty_window: usize,
    /// Same seed, same output. `None` seeds from the clock.
    pub seed: Option<u64>,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            penalty_window: 256,
            seed: None,
        }
    }
}

impl SamplerConfig {
    /// Always the most likely token.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            ..Self::default()
        }
    }

    fn has_penalties(&self) -> bool {
        self.repetition_penalty != 1.0 || self.frequency_penalty != 0.0 || self.presence_penalty != 0.0
    }
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    id: u32,
    logit: f32,
    p: f32,
}

pub struct Sampler {
    config: SamplerConfig,
    rng: Rng,
    candidates: Vec<Candidate>,
}

impl Sampler {
    pub fn new(config: SamplerConfig) -> Self {
        let rng = config.seed.map_or_else(Rng::from_entropy, Rng::new);
        Self {
            config,
            rng,
            candidates: Vec::new(),
        }
    }

    /// Picks the next token. `history` is everything in the sequence so far, prompt
    /// included; only its tail is used, for the penalties.
    ///
    /// The filters run in the order llama.cpp applies them: penalties, top-k,
    /// temperature, min-p, top-p.
    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        let config = &self.config;
        self.candidates.clear();
        // A NaN logit would poison every comparison below; treat it as impossible.
        self.candidates
            .extend(logits.iter().enumerate().map(|(id, &logit)| Candidate {
                id: id as u32,
                logit: if logit.is_nan() { f32::NEG_INFINITY } else { logit },
                p: 0.0,
            }));
        if self.candidates.is_empty() {
            return 0;
        }
        if config.has_penalties() {
            let window = &history[history.len().saturating_sub(config.penalty_window)..];
            apply_penalties(&mut self.candidates, window, config);
        }

        let by_logit = |a: &Candidate, b: &Candidate| b.logit.total_cmp(&a.logit);
        if config.temperature <= 0.0 {
            return self.candidates.iter().copied().min_by(by_logit).map_or(0, |c| c.id);
        }

        // Top-k. Partition first so the sort only touches what survives.
        if config.top_k > 0 && config.top_k < self.candidates.len() {
            self.candidates.select_nth_unstable_by(config.top_k - 1, by_logit);
            self.candidates.truncate(config.top_k);
        }
        self.candidates.sort_unstable_by(by_logit);

        // Temperature and softmax. The candidates are sorted, so the first is the max.
        let max = self.candidates[0].logit;
        let mut sum = 0.0;
        for candidate in &mut self.candidates {
            candidate.p = ((candidate.logit - max) / config.temperature).exp();
            sum += candidate.p;
        }
        for candidate in &mut self.candidates {
            candidate.p /= sum;
        }

        // Min-p.
        if config.min_p > 0.0 {
            let threshold = config.min_p * self.candidates[0].p;
            let keep = self.candidates.iter().take_while(|c| c.p >= threshold).count();
            self.candidates.truncate(keep.max(1));
        }

        // Top-p: the shortest prefix whose probability reaches p.
        if config.top_p < 1.0 {
            let mut cumulative = 0.0;
            let mut keep = self.candidates.len();
            for (i, candidate) in self.candidates.iter().enumerate() {
                cumulative += candidate.p;
                if cumulative >= config.top_p {
                    keep = i + 1;
                    break;
                }
            }
            self.candidates.truncate(keep.max(1));
        }

        // Draw from what is left. The probabilities no longer add up to one, so
        // scale the draw instead of renormalizing.
        let total: f32 = self.candidates.iter().map(|c| c.p).sum();
        let mut target = self.rng.next_f32() * total;
        for candidate in &self.candidates {
            target -= candidate.p;
            if target < 0.0 {
                return candidate.id;
            }
        }
        // Rounding left a sliver past the last candidate.
        self.candidates[self.candidates.len() - 1].id
    }
}

fn apply_penalties(candidates: &mut [Candidate], window: &[u32], config: &SamplerConfig) {
    // Candidates are still indexed by token id here.
    let mut counts: Vec<(u32, u32)> = Vec::new();
    for &token in window {
        match counts.iter_mut().find(|(id, _)| *id == token) {
            Some((_, count)) => *count += 1,
            None => counts.push((token, 1)),
        }
    }
    for (token, count) in counts {
        let Some(candidate) = candidates.get_mut(token as usize) else {
            continue;
        };
        // Dividing a negative logit would make the token more likely, so multiply then.
        if candidate.logit > 0.0 {
            candidate.logit /= config.repetition_penalty;
        } else {
            candidate.logit *= config.repetition_penalty;
        }
        candidate.logit -= count as f32 * config.frequency_penalty + config.presence_penalty;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plain sampling: temperature 1 and every filter off.
    fn unfiltered(seed: u64) -> SamplerConfig {
        SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(seed),
            ..SamplerConfig::default()
        }
    }

    fn histogram(config: SamplerConfig, logits: &[f32], draws: usize) -> Vec<f32> {
        let mut sampler = Sampler::new(config);
        let mut counts = vec![0u32; logits.len()];
        for _ in 0..draws {
            counts[sampler.sample(logits, &[]) as usize] += 1;
        }
        counts.iter().map(|&count| count as f32 / draws as f32).collect()
    }

    #[test]
    fn greedy_takes_the_argmax() {
        let mut sampler = Sampler::new(SamplerConfig::greedy());
        assert_eq!(sampler.sample(&[0.1, 2.5, -1.0, 2.4], &[]), 1);
        assert_eq!(sampler.sample(&[-5.0, -7.0], &[]), 0);
        // NaN never wins, and an empty or all-NaN input does not panic.
        assert_eq!(sampler.sample(&[f32::NAN, 1.0, f32::NAN], &[]), 1);
        assert_eq!(sampler.sample(&[], &[]), 0);
        let _ = sampler.sample(&[f32::NAN, f32::NAN], &[]);
    }

    #[test]
    fn sampling_follows_the_softmax_distribution() {
        // Probabilities 0.1, 0.2, 0.3, 0.4.
        let logits: Vec<f32> = [0.1f32, 0.2, 0.3, 0.4].iter().map(|p| p.ln()).collect();
        let freq = histogram(unfiltered(1), &logits, 40_000);
        for (got, want) in freq.iter().zip([0.1, 0.2, 0.3, 0.4]) {
            assert!((got - want).abs() < 0.01, "{freq:?}");
        }
    }

    #[test]
    fn the_seed_makes_sampling_reproducible() {
        let logits = [0.0, 0.5, 1.0, 1.5, 2.0];
        let draw = |seed| {
            let mut sampler = Sampler::new(unfiltered(seed));
            (0..32).map(|_| sampler.sample(&logits, &[])).collect::<Vec<_>>()
        };
        assert_eq!(draw(42), draw(42));
        assert_ne!(draw(42), draw(43));
    }

    #[test]
    fn temperature_sharpens_and_flattens() {
        let logits = [1.0, 2.0];
        let cold = histogram(
            SamplerConfig {
                temperature: 0.1,
                ..unfiltered(3)
            },
            &logits,
            5_000,
        );
        let hot = histogram(
            SamplerConfig {
                temperature: 10.0,
                ..unfiltered(3)
            },
            &logits,
            5_000,
        );
        assert!(cold[1] > 0.99, "{cold:?}");
        assert!((hot[1] - 0.525).abs() < 0.03, "{hot:?}");
    }

    #[test]
    fn top_k_keeps_only_the_k_best() {
        let logits = [1.0, 3.0, 2.0, 0.0, 2.5];
        let freq = histogram(
            SamplerConfig {
                top_k: 2,
                ..unfiltered(4)
            },
            &logits,
            5_000,
        );
        assert!(freq[1] > 0.0 && freq[4] > 0.0);
        assert_eq!((freq[0], freq[2], freq[3]), (0.0, 0.0, 0.0));

        let one = histogram(
            SamplerConfig {
                top_k: 1,
                ..unfiltered(4)
            },
            &logits,
            100,
        );
        assert_eq!(one[1], 1.0);
    }

    #[test]
    fn top_p_cuts_the_tail() {
        // 0.5, 0.3, 0.15, 0.05
        let logits: Vec<f32> = [0.5f32, 0.3, 0.15, 0.05].iter().map(|p| p.ln()).collect();
        let freq = histogram(
            SamplerConfig {
                top_p: 0.7,
                ..unfiltered(5)
            },
            &logits,
            20_000,
        );
        // 0.5 + 0.3 reaches 0.7; what is kept is renormalized to 5/8 and 3/8.
        assert_eq!((freq[2], freq[3]), (0.0, 0.0));
        assert!((freq[0] - 0.625).abs() < 0.015, "{freq:?}");

        // A tiny p still keeps the best token.
        let freq = histogram(
            SamplerConfig {
                top_p: 0.01,
                ..unfiltered(5)
            },
            &logits,
            100,
        );
        assert_eq!(freq[0], 1.0);
    }

    #[test]
    fn min_p_is_relative_to_the_best_token() {
        // 0.5, 0.3, 0.15, 0.05: with min_p 0.4 the bar is 0.2.
        let logits: Vec<f32> = [0.5f32, 0.3, 0.15, 0.05].iter().map(|p| p.ln()).collect();
        let freq = histogram(
            SamplerConfig {
                min_p: 0.4,
                ..unfiltered(6)
            },
            &logits,
            5_000,
        );
        assert!(freq[0] > 0.0 && freq[1] > 0.0);
        assert_eq!((freq[2], freq[3]), (0.0, 0.0));
    }

    #[test]
    fn repetition_penalty_pushes_seen_tokens_down_whatever_their_sign() {
        let greedy = |logits: &[f32], history: &[u32]| {
            let config = SamplerConfig {
                repetition_penalty: 2.0,
                ..SamplerConfig::greedy()
            };
            Sampler::new(config).sample(logits, history)
        };
        assert_eq!(greedy(&[3.0, 2.0], &[]), 0);
        assert_eq!(greedy(&[3.0, 2.0], &[0]), 1);
        // Negative logits get more negative rather than closer to zero.
        assert_eq!(greedy(&[-1.0, -1.5], &[0]), 1);
        // Ids outside the vocabulary in the history are ignored.
        assert_eq!(greedy(&[3.0, 2.0], &[99]), 0);
    }

    #[test]
    fn frequency_penalty_counts_and_presence_penalty_does_not() {
        let pick = |config: SamplerConfig, history: &[u32]| Sampler::new(config).sample(&[5.0, 4.0, 0.0], history);

        let frequency = SamplerConfig {
            frequency_penalty: 0.6,
            ..SamplerConfig::greedy()
        };
        assert_eq!(pick(frequency.clone(), &[0]), 0);
        assert_eq!(pick(frequency, &[0, 0]), 1);

        let presence = SamplerConfig {
            presence_penalty: 0.6,
            ..SamplerConfig::greedy()
        };
        assert_eq!(pick(presence.clone(), &[0, 0, 0, 0]), 0);
        assert_eq!(
            pick(
                SamplerConfig {
                    presence_penalty: 1.5,
                    ..presence
                },
                &[0]
            ),
            1
        );
    }

    #[test]
    fn penalties_only_look_at_the_window() {
        let config = SamplerConfig {
            presence_penalty: 10.0,
            penalty_window: 2,
            ..SamplerConfig::greedy()
        };
        let mut sampler = Sampler::new(config);
        // Token 0 was used, but more than two tokens ago.
        assert_eq!(sampler.sample(&[5.0, 4.0, 0.0], &[0, 2, 2]), 0);
        assert_eq!(sampler.sample(&[5.0, 4.0, 0.0], &[2, 2, 0]), 1);
    }
}
