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

    #[error("unknown metadata value type {ty} at offset {offset}")]
    UnknownValueType { ty: u32, offset: usize },

    #[error("invalid bool byte {value:#04x} at offset {offset}")]
    InvalidBool { value: u8, offset: usize },

    #[error("metadata arrays nested too deeply at offset {offset}")]
    NestingTooDeep { offset: usize },

    #[error("duplicate metadata key `{0}`")]
    DuplicateKey(String),

    #[error("{what} count {count} cannot fit in the {available} bytes left in the file")]
    CountTooLarge {
        what: &'static str,
        count: u64,
        available: usize,
    },

    #[error("general.alignment must be a non-zero power of two, got {0}")]
    BadAlignment(String),

    #[error("tensor `{name}` has {n_dims} dimensions (max {max})")]
    TooManyDims { name: String, n_dims: u32, max: u32 },

    #[error("tensor `{name}`: shape {dims:?} overflows")]
    ShapeOverflow { name: String, dims: Vec<u64> },

    #[error("duplicate tensor name `{0}`")]
    DuplicateTensor(String),

    #[error("tensor `{name}`: {dtype} needs a row length that is a multiple of {block}, got {row}")]
    BadBlockShape {
        name: String,
        dtype: String,
        block: u64,
        row: u64,
    },

    #[error("tensor `{name}`: offset {offset} is not a multiple of the alignment {alignment}")]
    MisalignedTensor { name: String, offset: u64, alignment: u64 },

    #[error("tensor `{name}`: {size} bytes at offset {offset} do not fit in the data section ({data_len} bytes)")]
    TensorOutOfBounds {
        name: String,
        offset: u64,
        size: u64,
        data_len: u64,
    },

    #[error("tensor `{name}` has unsupported type {dtype}")]
    UnsupportedTensorType { name: String, dtype: String },

    #[error("tensor `{0}` not found")]
    TensorNotFound(String),
}
