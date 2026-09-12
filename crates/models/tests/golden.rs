//! Layer-by-layer comparison against Hugging Face transformers.
//!
//! The fixtures hold, for a fixed input, the hidden state after every layer as
//! transformers computed it. Checking each one separately means a mistake is
//! reported at the layer where it first appears.

use std::path::PathBuf;

use temper_backend_cpu::CpuBackend;
use temper_core::compare::max_rel_diff;
use temper_loader::gguf::GgufFile;
use temper_loader::safetensors::SafeTensors;
use temper_models::Llama;

/// NF1: the CPU backend matches transformers in f32 to this relative difference.
const TOLERANCE: f32 = 1e-4;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}

struct Golden {
    model: Llama<CpuBackend>,
    tokens: Vec<u32>,
    reference: SafeTensors,
}

fn load(name: &str) -> Golden {
    let file = GgufFile::open(fixture(&format!("{name}.gguf"))).unwrap();
    let model = Llama::load(&CpuBackend::new(), &file).unwrap();
    let reference = SafeTensors::open(fixture(&format!("{name}.safetensors"))).unwrap();
    let ids = reference.tensor("input_ids").unwrap().to_i64().unwrap();
    Golden {
        model,
        tokens: ids.into_iter().map(|id| id as u32).collect(),
        reference,
    }
}

fn check(golden: &Golden, name: &str, got: &[f32]) {
    let want = golden.reference.tensor(name).unwrap().to_f32().unwrap();
    let diff = max_rel_diff(got, &want);
    assert!(
        diff < TOLERANCE,
        "{name}: relative difference {diff:e} exceeds {TOLERANCE:e}"
    );
}

fn matches_transformers(name: &str) {
    let golden = load(name);
    let mut cache = golden.model.new_cache(&CpuBackend::new(), golden.tokens.len()).unwrap();
    let trace = golden
        .model
        .forward_traced(&CpuBackend::new(), &golden.tokens, &mut cache)
        .unwrap();

    assert_eq!(trace.hidden.len(), golden.model.config().n_layers + 1);
    for (i, hidden) in trace.hidden.iter().enumerate() {
        check(&golden, &format!("hidden.{i}"), hidden);
    }
    check(&golden, "final_norm", &trace.final_norm);
    check(&golden, "logits", &trace.logits);
}

#[test]
fn tiny_llama_matches_transformers() {
    matches_transformers("tiny-llama");
}

#[test]
fn tiny_qwen2_matches_transformers() {
    matches_transformers("tiny-qwen2");
}

// The quantized fixtures were made by decoding the blocks with the gguf package and
// running transformers on the result. Decoding is exact, so the tolerance does not
// change: any difference beyond rounding is a bug in how we read the blocks.

#[test]
fn tiny_llama_q8_0_matches_transformers() {
    matches_transformers("tiny-llama-q8_0");
}

#[test]
fn tiny_llama_q4_0_matches_transformers() {
    matches_transformers("tiny-llama-q4_0");
}

#[test]
fn tiny_qwen2_q8_0_matches_transformers() {
    matches_transformers("tiny-qwen2-q8_0");
}

#[test]
fn tiny_qwen2_q4_0_matches_transformers() {
    matches_transformers("tiny-qwen2-q4_0");
}

/// Logits of the last position of the reference, which is what `forward` returns.
fn last_logits(golden: &Golden) -> Vec<f32> {
    let vocab = golden.model.config().vocab_size;
    let logits = golden.reference.tensor("logits").unwrap().to_f32().unwrap();
    logits[logits.len() - vocab..].to_vec()
}

#[test]
fn forward_returns_the_logits_of_the_last_token() {
    for name in ["tiny-llama", "tiny-qwen2"] {
        let golden = load(name);
        let mut cache = golden.model.new_cache(&CpuBackend::new(), 32).unwrap();
        let logits = golden
            .model
            .forward(&CpuBackend::new(), &golden.tokens, &mut cache)
            .unwrap();
        assert_eq!(cache.len(), golden.tokens.len());
        assert!(max_rel_diff(&logits, &last_logits(&golden)) < TOLERANCE, "{name}");
    }
}

#[test]
fn decoding_through_the_cache_matches_a_single_pass() {
    for name in ["tiny-llama", "tiny-qwen2"] {
        let golden = load(name);
        let want = last_logits(&golden);

        // One token at a time.
        let mut cache = golden.model.new_cache(&CpuBackend::new(), 32).unwrap();
        let mut logits = Vec::new();
        for token in &golden.tokens {
            logits = golden.model.forward(&CpuBackend::new(), &[*token], &mut cache).unwrap();
        }
        assert!(max_rel_diff(&logits, &want) < TOLERANCE, "{name}: token by token");

        // A prompt, then the rest in uneven pieces.
        let mut cache = golden.model.new_cache(&CpuBackend::new(), 32).unwrap();
        for piece in [&golden.tokens[..5], &golden.tokens[5..6], &golden.tokens[6..]] {
            logits = golden.model.forward(&CpuBackend::new(), piece, &mut cache).unwrap();
        }
        assert!(max_rel_diff(&logits, &want) < TOLERANCE, "{name}: in pieces");
    }
}

#[test]
fn truncating_the_cache_rewinds_the_sequence() {
    let golden = load("tiny-llama");
    let want = last_logits(&golden);
    let mut cache = golden.model.new_cache(&CpuBackend::new(), 32).unwrap();

    // Decode the real prefix, wander off with other tokens, then come back.
    golden
        .model
        .forward(&CpuBackend::new(), &golden.tokens[..8], &mut cache)
        .unwrap();
    golden
        .model
        .forward(&CpuBackend::new(), &[1, 2, 3, 4, 5], &mut cache)
        .unwrap();
    cache.truncate(8);
    let logits = golden
        .model
        .forward(&CpuBackend::new(), &golden.tokens[8..], &mut cache)
        .unwrap();
    assert!(max_rel_diff(&logits, &want) < TOLERANCE);
}

#[test]
fn a_full_cache_is_an_error_not_a_panic() {
    let golden = load("tiny-llama");
    let mut cache = golden.model.new_cache(&CpuBackend::new(), 8).unwrap();
    let err = golden
        .model
        .forward(&CpuBackend::new(), &golden.tokens, &mut cache)
        .unwrap_err();
    assert!(matches!(
        err,
        temper_models::ModelError::ContextFull {
            len: 0,
            new: 12,
            capacity: 8
        }
    ));
    assert!(cache.is_empty());
    assert!(matches!(
        golden.model.forward(&CpuBackend::new(), &[], &mut cache),
        Err(temper_models::ModelError::NoTokens)
    ));
    // Token ids come from outside; one past the vocabulary must not index out of bounds.
    assert!(golden.model.forward(&CpuBackend::new(), &[256], &mut cache).is_err());
}

#[test]
fn forward_all_returns_the_logits_of_every_position() {
    let golden = load("tiny-qwen2");
    let mut cache = golden.model.new_cache(&CpuBackend::new(), 32).unwrap();
    let logits = golden
        .model
        .forward_all(&CpuBackend::new(), &golden.tokens, &mut cache)
        .unwrap();
    check(&golden, "logits", &logits);
}
