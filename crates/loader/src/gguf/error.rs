//! Errors produced while reading a GGUF file.

use std::io;

use thiserror::Error;

pub type Result<T> = std::result::Result<T, GgufError>;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("i/o error: {0}")]
    Io(#[from] io::Error),

    #[error("unexpected end of file at offset {offset}: needed {needed} bytes, {available} left")]
    UnexpectedEof {
        offset: usize,
        needed: u64,
        available: usize,
    },

    #[error("invalid utf-8 in string at offset {offset}")]
    InvalidUtf8 { offset: usize },

    #[error("not a gguf file (magic {0:02x?})")]
    BadMagic([u8; 4]),

    #[error("unsupported gguf version {0} (only 2 and 3 are supported)")]
    UnsupportedVersion(u32),
}
