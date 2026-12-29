//! The Llama-family decoder.
//!
//! Embedding, then for every layer: RMSNorm, attention with rotary positions and a
//! key/value cache, residual, RMSNorm, SwiGLU MLP, residual. A final RMSNorm and the
//! output head turn the last hidden state into logits. Qwen2 is the same network with
//! biases on the q/k/v projections, so both go through this one forward pass.

use temper_core::{Attention, Backend, DType, KvCache, MappedBytes, Tensor};
use temper_loader::gguf::{GgmlType, GgufFile};

use crate::config::ModelConfig;
use crate::error::{ModelError, Result};

type T<B> = Tensor<<B as Backend>::Storage>;

struct Linear<B: Backend> {
    weight: T<B>,
    bias: Option<T<B>>,
}

impl<B: Backend> Linear<B> {
    fn forward(&self, backend: &B, x: &T<B>) -> Result<T<B>> {
        Ok(match &self.bias {
            Some(bias) => backend.matmul_add(x, &self.weight, bias)?,
            None => backend.matmul(x, &self.weight)?,
        })
    }
}

struct Layer<B: Backend> {
    attn_norm: T<B>,
    q: Linear<B>,
    k: Linear<B>,
    v: Linear<B>,
    o: Linear<B>,
    ffn_norm: T<B>,
    gate: T<B>,
    up: T<B>,
    down: T<B>,
}

pub struct Llama<B: Backend> {
    config: ModelConfig,
    token_embd: T<B>,
    layers: Vec<Layer<B>>,
    output_norm: T<B>,
    /// `None` when the head is tied to the embedding table.
    output: Option<T<B>>,
    rope_freqs: T<B>,
}

/// Everything a forward pass computed, for comparing against a reference.
#[derive(Debug, Default)]
pub struct Trace {
    /// `hidden[0]` is the embedding output, `hidden[i]` the output of layer `i - 1`.
    /// Each is `[tokens, dim]`, row-major.
    pub hidden: Vec<Vec<f32>>,
    /// The last hidden state after the final norm, `[tokens, dim]`.
    pub final_norm: Vec<f32>,
    /// Logits for every position, `[tokens, vocab]`.
    pub logits: Vec<f32>,
}

impl<B: Backend> Llama<B> {
    pub fn load(backend: &B, file: &GgufFile) -> Result<Self> {
        let config = ModelConfig::from_gguf(file)?;
        let loader = Loader { backend, file };
        let (dim, ffn, kv) = (config.dim, config.ffn_dim, config.kv_width());

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let name = |suffix: &str| format!("blk.{i}.{suffix}");
            layers.push(Layer {
                attn_norm: loader.vector(&name("attn_norm.weight"), dim)?,
                q: loader.linear(&name("attn_q"), dim, dim)?,
                k: loader.linear(&name("attn_k"), kv, dim)?,
                v: loader.linear(&name("attn_v"), kv, dim)?,
                o: loader.linear(&name("attn_output"), dim, dim)?,
                ffn_norm: loader.vector(&name("ffn_norm.weight"), dim)?,
                gate: loader.matrix(&name("ffn_gate.weight"), ffn, dim)?,
                up: loader.matrix(&name("ffn_up.weight"), ffn, dim)?,
                down: loader.matrix(&name("ffn_down.weight"), dim, ffn)?,
            });
        }

        let output = match config.tied_embeddings {
            true => None,
            false => Some(loader.matrix("output.weight", config.vocab_size, dim)?),
        };
        let rope_freqs = backend.constant_f32(&rope_frequencies(&config, file)?, 1, config.head_dim / 2)?;

        Ok(Self {
            token_embd: loader.matrix("token_embd.weight", config.vocab_size, dim)?,
            layers,
            output_norm: loader.vector("output_norm.weight", dim)?,
            output,
            rope_freqs,
            config,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// A cache for this model holding up to `capacity` tokens.
    pub fn new_cache(&self, backend: &B, capacity: usize) -> Result<KvCache<B>> {
        Ok(KvCache::new(
            backend,
            self.config.n_layers,
            capacity,
            self.config.kv_width(),
        )?)
    }

    /// Runs `tokens` as the continuation of whatever is in `cache` and returns the
    /// logits for the last one. Earlier positions only matter through the cache, so
    /// their logits are never computed.
    pub fn forward(&self, backend: &B, tokens: &[u32], cache: &mut KvCache<B>) -> Result<Vec<f32>> {
        backend.begin_step()?;
        let hidden = self.layers_forward(backend, tokens, cache, None)?;
        let last = backend.row(&hidden, hidden.rows - 1)?;
        let logits = self.head(backend, &last)?.1;
        backend.end_step()?;
        Ok(backend.to_f32(&logits)?)
    }

    /// Like [`forward`](Self::forward), but returns the logits of every position,
    /// `[tokens.len(), vocab_size]` row by row. For scoring text, not for generating.
    pub fn forward_all(&self, backend: &B, tokens: &[u32], cache: &mut KvCache<B>) -> Result<Vec<f32>> {
        backend.begin_step()?;
        let hidden = self.layers_forward(backend, tokens, cache, None)?;
        let logits = self.head(backend, &hidden)?.1;
        backend.end_step()?;
        Ok(backend.to_f32(&logits)?)
    }

    /// Like [`forward`](Self::forward), but keeps every intermediate state and computes
    /// logits for all positions. Slow; only for tests.
    pub fn forward_traced(&self, backend: &B, tokens: &[u32], cache: &mut KvCache<B>) -> Result<Trace> {
        let mut trace = Trace::default();
        backend.begin_step()?;
        let hidden = self.layers_forward(backend, tokens, cache, Some(&mut trace))?;
        let (normed, logits) = self.head(backend, &hidden)?;
        backend.end_step()?;
        trace.final_norm = backend.to_f32(&normed)?;
        trace.logits = backend.to_f32(&logits)?;
        Ok(trace)
    }

    fn layers_forward(
        &self,
        backend: &B,
        tokens: &[u32],
        cache: &mut KvCache<B>,
        mut trace: Option<&mut Trace>,
    ) -> Result<T<B>> {
        if tokens.is_empty() {
            return Err(ModelError::NoTokens);
        }
        let pos = cache.len();
        if tokens.len() > cache.remaining() {
            return Err(ModelError::ContextFull {
                len: pos,
                new: tokens.len(),
                capacity: cache.capacity(),
            });
        }
        let config = &self.config;
        let mut record = |x: &T<B>| -> Result<()> {
            if let Some(trace) = trace.as_deref_mut() {
                trace.hidden.push(backend.to_f32(x)?);
            }
            Ok(())
        };

        let mut x = backend.embed(&self.token_embd, tokens)?;
        record(&x)?;

        for (i, layer) in self.layers.iter().enumerate() {
            // Attention block.
            let h = backend.rms_norm(&x, &layer.attn_norm, config.norm_eps)?;
            let q = layer.q.forward(backend, &h)?;
            let k = layer.k.forward(backend, &h)?;
            let v = layer.v.forward(backend, &h)?;
            let q = backend.rope(&q, &self.rope_freqs, config.rope_layout, config.n_heads, pos)?;
            let k = backend.rope(&k, &self.rope_freqs, config.rope_layout, config.n_kv_heads, pos)?;

            let (k_cache, v_cache) = cache.layer_mut(i);
            backend.kv_write(k_cache, &k, pos)?;
            backend.kv_write(v_cache, &v, pos)?;
            let params = Attention {
                n_heads: config.n_heads,
                n_kv_heads: config.n_kv_heads,
                pos,
            };
            let attn = backend.attention(&q, k_cache, v_cache, params)?;
            let attn = layer.o.forward(backend, &attn)?;
            x = backend.add(&x, &attn)?;

            // MLP block.
            let h = backend.rms_norm(&x, &layer.ffn_norm, config.norm_eps)?;
            let gate = backend.matmul(&h, &layer.gate)?;
            let up = backend.matmul(&h, &layer.up)?;
            let mlp = backend.matmul(&backend.silu_mul(&gate, &up)?, &layer.down)?;
            x = backend.add(&x, &mlp)?;
            record(&x)?;
        }

        cache.advance(tokens.len())?;
        Ok(x)
    }

    /// Final norm and output projection: `(normed, logits)`.
    fn head(&self, backend: &B, hidden: &T<B>) -> Result<(T<B>, T<B>)> {
        let normed = backend.rms_norm(hidden, &self.output_norm, self.config.norm_eps)?;
        let logits = backend.matmul(&normed, self.output.as_ref().unwrap_or(&self.token_embd))?;
        Ok((normed, logits))
    }
}

/// Rotation frequency for each pair of a head: `base^(-2i/d)`, adjusted by whatever
/// scaling the file asks for.
fn rope_frequencies(config: &ModelConfig, file: &GgufFile) -> Result<Vec<f32>> {
    let half = config.head_dim / 2;
    let mut freqs: Vec<f32> = (0..half)
        .map(|i| config.rope_base.powf(-((2 * i) as f32) / config.head_dim as f32))
        .collect();

    // Linear scaling stretches every position by the same factor.
    for freq in &mut freqs {
        *freq /= config.rope_scale;
    }

    // Llama 3.1 scales low frequencies more than high ones. The converter bakes the
    // per-pair factors into a tensor instead of describing the scheme in metadata.
    if let Some(info) = file.tensor("rope_freqs.weight") {
        if info.dtype != GgmlType::F32 || info.dims != [half as u64] {
            return Err(ModelError::TensorShape {
                name: info.name.clone(),
                expected: [1, half],
                found: info.dims.clone(),
            });
        }
        let factors = file
            .data(info)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c));
        for (freq, factor) in freqs.iter_mut().zip(factors) {
            *freq *= factor;
        }
    }
    Ok(freqs)
}

/// Looks weights up by name and checks them against the shape the config implies.
struct Loader<'a, B: Backend> {
    backend: &'a B,
    file: &'a GgufFile,
}

impl<B: Backend> Loader<'_, B> {
    /// A `[rows, cols]` weight. GGUF lists dimensions innermost first, so on disk the
    /// shape reads `[cols, rows]`.
    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<T<B>> {
        self.load(name, &[cols as u64, rows as u64], rows, cols)
    }

    fn vector(&self, name: &str, len: usize) -> Result<T<B>> {
        self.load(name, &[len as u64], 1, len)
    }

    /// A weight matrix and its bias, if the file has one.
    fn linear(&self, prefix: &str, rows: usize, cols: usize) -> Result<Linear<B>> {
        let bias_name = format!("{prefix}.bias");
        let bias = match self.file.tensor(&bias_name) {
            Some(_) => Some(self.vector(&bias_name, rows)?),
            None => None,
        };
        Ok(Linear {
            weight: self.matrix(&format!("{prefix}.weight"), rows, cols)?,
            bias,
        })
    }

    fn load(&self, name: &str, dims: &[u64], rows: usize, cols: usize) -> Result<T<B>> {
        let Some(info) = self.file.tensor(name) else {
            return Err(ModelError::MissingTensor(name.to_owned()));
        };
        if info.dims != dims {
            return Err(ModelError::TensorShape {
                name: name.to_owned(),
                expected: [rows, cols],
                found: info.dims.clone(),
            });
        }
        let dtype = match info.dtype {
            GgmlType::F32 => DType::F32,
            GgmlType::F16 => DType::F16,
            GgmlType::Q8_0 => DType::Q8_0,
            GgmlType::Q4_0 => DType::Q4_0,
            // data_range reports the unsupported type by name.
            GgmlType::Other(_) => return Err(self.file.data_range(info).unwrap_err().into()),
        };
        let data = MappedBytes {
            bytes: self.file.bytes(),
            range: self.file.data_range(info)?,
        };
        Ok(self.backend.from_mmap(data, dtype, rows, cols)?)
    }
}
