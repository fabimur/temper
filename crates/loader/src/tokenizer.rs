//! Tokenizer loading. The tokenization itself is the Hugging Face `tokenizers` crate;
//! this wraps it behind the few operations the engine needs.

use std::path::{Path, PathBuf};

use thiserror::Error;
use tokenizers::{DecodeOptions, EncodeOptions};

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("no tokenizer.json next to {0} (pass one explicitly)")]
    NotFound(PathBuf),

    #[error("failed to load {path}: {reason}")]
    Load { path: PathBuf, reason: String },

    #[error("failed to tokenize: {0}")]
    Encode(String),

    #[error("failed to detokenize: {0}")]
    Decode(String),
}

pub type Result<T> = std::result::Result<T, TokenizerError>;

#[derive(Clone)]
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
}

impl Tokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        match tokenizers::from_file(path) {
            Ok(inner) => Ok(Self { inner }),
            Err(err) => Err(TokenizerError::Load {
                path: path.to_owned(),
                reason: err.to_string(),
            }),
        }
    }

    /// Loads the `tokenizer.json` that sits in the same directory as a model file.
    /// GGUF carries the vocabulary but not the pre-tokenizer rules, so the original
    /// file is what guarantees the same ids as transformers.
    pub fn for_model(model_path: impl AsRef<Path>) -> Result<Self> {
        let model_path = model_path.as_ref();
        let candidate = model_path.with_file_name("tokenizer.json");
        if !candidate.is_file() {
            return Err(TokenizerError::NotFound(model_path.to_owned()));
        }
        Self::from_file(candidate)
    }

    /// Text to ids. Special tokens written out in the text (`<|im_start|>` and
    /// friends) become their ids, which is what a rendered chat template needs.
    /// `add_special_tokens` controls only what the tokenizer adds on its own, BOS for
    /// the models that use one.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let mut options = EncodeOptions::default();
        options.add_special_tokens = add_special_tokens;
        let encodings = self
            .inner
            .encode(text, &options)
            .wait()
            .map_err(|err| TokenizerError::Encode(err.to_string()))?;
        Ok(encodings
            .first()
            .map(|encoding| encoding.ids().to_vec())
            .unwrap_or_default())
    }

    /// Ids to text. Bytes that do not form a complete character come out as U+FFFD.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let options = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        self.inner
            .decode(ids, &options)
            .map_err(|err| TokenizerError::Decode(err.to_string()))
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    /// Size of the vocabulary including added tokens.
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
}
