//! Model hyperparameters, read from GGUF metadata.

use temper_core::RopeLayout;
use temper_loader::gguf::{Gguf, Value};

use crate::error::{ModelError, Result};

/// Upper bounds on what a config may claim. They are far above any real model and
/// only exist so that a corrupt file is rejected here instead of in an allocation.
const MAX_LAYERS: u64 = 1024;
const MAX_WIDTH: u64 = 1 << 20;

/// Tokens that end an assistant turn in the chat formats of the supported families.
const END_OF_TURN_TOKENS: [&str; 5] = [
    "<|eot_id|>",
    "<|eom_id|>",
    "<|end_of_text|>",
    "<|im_end|>",
    "<|endoftext|>",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    Llama,
    Qwen2,
}

impl Architecture {
    fn parse(name: &str) -> Result<Self> {
        match name {
            "llama" => Ok(Self::Llama),
            "qwen2" => Ok(Self::Qwen2),
            other => Err(ModelError::UnsupportedArchitecture(other.to_owned())),
        }
    }

    /// The RoPE layout the weights of this architecture were exported for.
    ///
    /// llama.cpp's converter un-permutes the q/k weights of Llama models back to the
    /// original interleaved layout, and leaves every other architecture in the
    /// rotate-half layout transformers uses. Getting this wrong does not crash, it
    /// just produces a model that is subtly worse at everything.
    pub fn rope_layout(self) -> RopeLayout {
        match self {
            Self::Llama => RopeLayout::Interleaved,
            Self::Qwen2 => RopeLayout::Halves,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub architecture: Architecture,
    pub n_layers: usize,
    /// Width of the residual stream.
    pub dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub vocab_size: usize,
    /// Longest sequence the model was trained on.
    pub context_length: usize,
    pub norm_eps: f32,
    pub rope_base: f32,
    pub rope_layout: RopeLayout,
    /// Linear RoPE scaling: positions are divided by this. 1.0 for almost every model.
    pub rope_scale: f32,
    /// The output head reuses the embedding table.
    pub tied_embeddings: bool,
    pub bos_id: Option<u32>,
    /// Whether the tokenizer is expected to prepend BOS.
    pub add_bos: bool,
    /// The end-of-sequence token the file declares, which chat templates refer to as
    /// `eos_token`.
    pub eos_id: Option<u32>,
    /// Every token id that ends generation: `eos_id` plus the end-of-turn tokens.
    pub eos_ids: Vec<u32>,
    pub chat_template: Option<String>,
}

impl ModelConfig {
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let arch_name = required(gguf, "general.architecture")?
            .as_str()
            .ok_or_else(|| bad("general.architecture", "not a string"))?;
        let architecture = Architecture::parse(arch_name)?;
        let key = |suffix: &str| format!("{arch_name}.{suffix}");

        let n_layers = size(gguf, &key("block_count"), MAX_LAYERS)?;
        let dim = size(gguf, &key("embedding_length"), MAX_WIDTH)?;
        let ffn_dim = size(gguf, &key("feed_forward_length"), MAX_WIDTH)?;
        let n_heads = size(gguf, &key("attention.head_count"), MAX_WIDTH)?;
        let n_kv_heads = match gguf.metadata.get(&key("attention.head_count_kv")) {
            Some(_) => size(gguf, &key("attention.head_count_kv"), MAX_WIDTH)?,
            None => n_heads,
        };
        let context_length = size(gguf, &key("context_length"), u64::from(u32::MAX))?;

        if !dim.is_multiple_of(n_heads) || !(dim / n_heads).is_multiple_of(2) {
            return Err(bad(
                &key("attention.head_count"),
                format!("{n_heads} heads do not split a width of {dim} into even-sized heads"),
            ));
        }
        if !n_heads.is_multiple_of(n_kv_heads) {
            return Err(bad(
                &key("attention.head_count_kv"),
                format!("{n_kv_heads} kv heads do not divide {n_heads} heads"),
            ));
        }
        let head_dim = dim / n_heads;
        // Both keys are optional and, when present, only restate the head size.
        for suffix in ["attention.key_length", "rope.dimension_count"] {
            if let Some(value) = gguf.metadata.get(&key(suffix))
                && value.as_u64() != Some(head_dim as u64)
            {
                return Err(bad(&key(suffix), format!("{value}, but the head size is {head_dim}")));
            }
        }

        let norm_eps = float(gguf, &key("attention.layer_norm_rms_epsilon"))?
            .ok_or_else(|| ModelError::MissingKey(key("attention.layer_norm_rms_epsilon")))?;
        let rope_base = float(gguf, &key("rope.freq_base"))?.unwrap_or(10000.0);
        if !(norm_eps > 0.0 && norm_eps.is_finite()) {
            return Err(bad(
                &key("attention.layer_norm_rms_epsilon"),
                format!("{norm_eps} is not a positive number"),
            ));
        }
        if !(rope_base > 1.0 && rope_base.is_finite()) {
            return Err(bad(&key("rope.freq_base"), format!("{rope_base} is not a valid base")));
        }
        let rope_scale = rope_scale(gguf, &key("rope.scaling.type"), &key("rope.scaling.factor"))?;

        let tokens = gguf.metadata.get("tokenizer.ggml.tokens").and_then(Value::as_array);
        let vocab_size = if gguf.metadata.get(&key("vocab_size")).is_some() {
            size(gguf, &key("vocab_size"), u64::from(u32::MAX))?
        } else if let Some(tokens) = tokens {
            tokens.len()
        } else {
            // GGUF order: [width, vocab].
            let embd = gguf
                .tensor("token_embd.weight")
                .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".into()))?;
            embd.dims.get(1).copied().unwrap_or(0) as usize
        };
        if vocab_size == 0 {
            return Err(bad(&key("vocab_size"), "the vocabulary is empty"));
        }

        let token_id = |name: &str| -> Result<Option<u32>> {
            let key = format!("tokenizer.ggml.{name}");
            match gguf.metadata.get(&key) {
                None => Ok(None),
                Some(value) => match value.as_u64() {
                    Some(id) if id < vocab_size as u64 => Ok(Some(id as u32)),
                    _ => Err(bad(
                        &key,
                        format!("{value} is not a token id (vocabulary has {vocab_size})"),
                    )),
                },
            }
        };
        let mut eos_ids = Vec::new();
        eos_ids.extend(token_id("eos_token_id")?);
        eos_ids.extend(token_id("eot_token_id")?);
        // The eos id alone is not enough: chat models end their turn with a different
        // token (Llama 3 declares <|end_of_text|> as eos but stops on <|eot_id|>).
        if let Some(tokens) = tokens {
            for (id, token) in tokens.iter().enumerate().take(vocab_size) {
                if token.as_str().is_some_and(|t| END_OF_TURN_TOKENS.contains(&t)) {
                    eos_ids.push(id as u32);
                }
            }
        }
        eos_ids.sort_unstable();
        eos_ids.dedup();

        Ok(Self {
            architecture,
            n_layers,
            dim,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_dim,
            vocab_size,
            context_length,
            norm_eps,
            rope_base,
            rope_layout: architecture.rope_layout(),
            rope_scale,
            tied_embeddings: gguf.tensor("output.weight").is_none(),
            bos_id: token_id("bos_token_id")?,
            eos_id: token_id("eos_token_id")?,
            add_bos: gguf
                .metadata
                .get("tokenizer.ggml.add_bos_token")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            eos_ids,
            chat_template: gguf
                .metadata
                .get("tokenizer.chat_template")
                .and_then(Value::as_str)
                .map(str::to_owned),
        })
    }

    /// Width of one row of the key/value cache.
    pub fn kv_width(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

fn bad(key: &str, reason: impl Into<String>) -> ModelError {
    ModelError::BadKey {
        key: key.to_owned(),
        reason: reason.into(),
    }
}

fn required<'a>(gguf: &'a Gguf, key: &str) -> Result<&'a Value> {
    gguf.metadata
        .get(key)
        .ok_or_else(|| ModelError::MissingKey(key.to_owned()))
}

/// A required count or size: an integer in `1..=max`.
fn size(gguf: &Gguf, key: &str, max: u64) -> Result<usize> {
    let value = required(gguf, key)?;
    match value.as_u64() {
        Some(n) if (1..=max).contains(&n) => Ok(n as usize),
        _ => Err(bad(key, format!("{value} is not an integer between 1 and {max}"))),
    }
}

fn float(gguf: &Gguf, key: &str) -> Result<Option<f32>> {
    match gguf.metadata.get(key) {
        None => Ok(None),
        Some(value) => value
            .as_f32()
            .map(Some)
            .ok_or_else(|| bad(key, format!("{value} is not a float"))),
    }
}

fn rope_scale(gguf: &Gguf, type_key: &str, factor_key: &str) -> Result<f32> {
    let kind = match gguf.metadata.get(type_key) {
        None => "none",
        Some(value) => value.as_str().ok_or_else(|| bad(type_key, "not a string"))?,
    };
    match kind {
        "none" => Ok(1.0),
        "linear" => match float(gguf, factor_key)? {
            Some(factor) if factor > 0.0 && factor.is_finite() => Ok(factor),
            Some(factor) => Err(bad(factor_key, format!("{factor} is not a positive number"))),
            None => Ok(1.0),
        },
        other => Err(bad(type_key, format!("`{other}` scaling is not supported"))),
    }
}

#[cfg(test)]
mod tests {
    use temper_loader::gguf::{Array, GgmlType, GgufBuilder, ValueType};

    use super::*;

    fn base(arch: &str) -> GgufBuilder {
        let key = |suffix: &str| format!("{arch}.{suffix}");
        GgufBuilder::new()
            .kv("general.architecture", Value::String(arch.to_owned()))
            .kv(&key("block_count"), Value::U32(2))
            .kv(&key("embedding_length"), Value::U32(64))
            .kv(&key("feed_forward_length"), Value::U32(160))
            .kv(&key("attention.head_count"), Value::U32(4))
            .kv(&key("context_length"), Value::U32(128))
            .kv(&key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5))
    }

    fn tokens(items: &[&str]) -> Value {
        Value::Array(Array {
            elem_type: ValueType::String,
            items: items.iter().map(|s| Value::String((*s).to_owned())).collect(),
        })
    }

    fn config(builder: GgufBuilder) -> Result<ModelConfig> {
        ModelConfig::from_gguf(&Gguf::parse(&builder.build()).unwrap())
    }

    #[test]
    fn reads_a_minimal_llama_config_and_fills_in_defaults() {
        let c = config(base("llama").kv("llama.vocab_size", Value::U32(256))).unwrap();
        assert_eq!(c.architecture, Architecture::Llama);
        assert_eq!(
            (c.n_layers, c.dim, c.ffn_dim, c.context_length, c.vocab_size),
            (2, 64, 160, 128, 256)
        );
        assert_eq!((c.n_heads, c.n_kv_heads, c.head_dim, c.kv_width()), (4, 4, 16, 64));
        assert_eq!(
            (c.rope_base, c.rope_scale, c.rope_layout),
            (10000.0, 1.0, RopeLayout::Interleaved)
        );
        assert!(c.tied_embeddings && c.eos_ids.is_empty() && c.bos_id.is_none() && !c.add_bos);
        assert_eq!(c.chat_template, None);
    }

    #[test]
    fn reads_the_optional_keys() {
        let builder = base("qwen2")
            .kv("qwen2.attention.head_count_kv", Value::U32(2))
            .kv("qwen2.rope.freq_base", Value::F32(1e6))
            .kv("qwen2.rope.dimension_count", Value::U32(16))
            .kv(
                "tokenizer.ggml.tokens",
                tokens(&["a", "b", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]),
            )
            .kv("tokenizer.ggml.eos_token_id", Value::U32(4))
            .kv("tokenizer.ggml.bos_token_id", Value::U32(2))
            .kv("tokenizer.ggml.add_bos_token", Value::Bool(false))
            .kv("tokenizer.chat_template", Value::String("{{ messages }}".to_owned()))
            .tensor("output.weight", &[64, 5], GgmlType::F32, vec![0; 64 * 5 * 4]);
        let c = config(builder).unwrap();
        assert_eq!(
            (c.n_kv_heads, c.kv_width(), c.rope_base, c.rope_layout),
            (2, 32, 1e6, RopeLayout::Halves)
        );
        assert_eq!(c.vocab_size, 5);
        // eos from the key, plus the end-of-turn tokens found by name.
        assert_eq!(c.eos_ids, [2, 4]);
        assert_eq!((c.bos_id, c.eos_id), (Some(2), Some(4)));
        assert!(!c.tied_embeddings);
        assert_eq!(c.chat_template.as_deref(), Some("{{ messages }}"));
    }

    #[test]
    fn rejects_configs_that_cannot_work() {
        let unsupported = GgufBuilder::new().kv("general.architecture", Value::String("gemma".to_owned()));
        assert!(matches!(config(unsupported), Err(ModelError::UnsupportedArchitecture(a)) if a == "gemma"));
        assert!(matches!(config(GgufBuilder::new()), Err(ModelError::MissingKey(k)) if k == "general.architecture"));

        // No vocab_size, no token list, no embedding table.
        assert!(matches!(config(base("llama")), Err(ModelError::MissingTensor(_))));

        let cases: [(&str, Value); 8] = [
            ("llama.block_count", Value::U32(0)),
            ("llama.block_count", Value::String("two".to_owned())),
            ("llama.embedding_length", Value::U64(1 << 40)),
            ("llama.attention.head_count", Value::U32(5)),
            ("llama.attention.head_count_kv", Value::U32(3)),
            ("llama.attention.layer_norm_rms_epsilon", Value::F32(0.0)),
            ("llama.rope.scaling.type", Value::String("yarn".to_owned())),
            ("llama.rope.dimension_count", Value::U32(32)),
        ];
        for (key, value) in cases {
            // Rebuild the base config with one key replaced or added.
            let reference = Gguf::parse(&base("llama").kv("llama.vocab_size", Value::U32(256)).build()).unwrap();
            let mut builder = GgufBuilder::new();
            for (k, v) in reference.metadata.iter().filter(|(k, _)| *k != key) {
                builder = builder.kv(k, v.clone());
            }
            let result = config(builder.kv(key, value.clone()));
            assert!(
                matches!(&result, Err(ModelError::BadKey { key: k, .. }) if k == key),
                "{key} = {value}: {result:?}"
            );
        }
    }

    #[test]
    fn rejects_token_ids_outside_the_vocabulary() {
        let builder = base("llama")
            .kv("llama.vocab_size", Value::U32(256))
            .kv("tokenizer.ggml.eos_token_id", Value::U32(256));
        assert!(matches!(config(builder), Err(ModelError::BadKey { .. })));
    }

    #[test]
    fn linear_rope_scaling_is_read() {
        let builder = base("llama")
            .kv("llama.vocab_size", Value::U32(256))
            .kv("llama.rope.scaling.type", Value::String("linear".to_owned()))
            .kv("llama.rope.scaling.factor", Value::F32(4.0));
        assert_eq!(config(builder).unwrap().rope_scale, 4.0);
    }
}
