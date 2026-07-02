use thiserror::Error;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Error)]
pub enum Error {
    #[error("{op}: {detail}")]
    Shape { op: &'static str, detail: String },

    #[error("{op}: unsupported dtype {dtype}")]
    UnsupportedDType { op: &'static str, dtype: &'static str },

    #[error("{op}: index {index} is out of range, limit is {limit}")]
    OutOfRange {
        op: &'static str,
        index: usize,
        limit: usize,
    },

    #[error("expected {expected} bytes for a {dtype} tensor of shape [{rows}, {cols}], got {found}")]
    WeightSize {
        dtype: &'static str,
        rows: usize,
        cols: usize,
        expected: usize,
        found: usize,
    },

    #[error("{0}")]
    Backend(String),
}

impl Error {
    pub fn shape(op: &'static str, detail: impl Into<String>) -> Self {
        Self::Shape {
            op,
            detail: detail.into(),
        }
    }
}
