use temper_loader::gguf::GgufError;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, ModelError>;

#[derive(Debug, Error)]
pub enum ModelError {
    #[error(transparent)]
    Gguf(#[from] GgufError),

    #[error(transparent)]
    Backend(#[from] temper_core::Error),

    #[error("unsupported architecture `{0}` (supported: llama, qwen2)")]
    UnsupportedArchitecture(String),

    #[error("metadata key `{0}` is missing")]
    MissingKey(String),

    #[error("metadata key `{key}`: {reason}")]
    BadKey { key: String, reason: String },

    #[error("tensor `{0}` is missing")]
    MissingTensor(String),

    #[error("tensor `{name}` has shape {found:?}, expected {expected:?}")]
    TensorShape {
        name: String,
        expected: [usize; 2],
        found: Vec<u64>,
    },

    #[error("the context is full: {len} tokens cached, {new} more do not fit in {capacity}")]
    ContextFull { len: usize, new: usize, capacity: usize },

    #[error("forward called with no tokens")]
    NoTokens,
}
