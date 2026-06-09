//! GGUF parsing.
//!
//! A GGUF file is, in order: magic, version, tensor count, metadata count, the metadata
//! key-value pairs, the tensor infos, padding up to the alignment, and the tensor data.
//! Everything is little-endian.

mod builder;
mod error;
mod reader;
mod value;

pub use builder::GgufBuilder;
pub use error::{GgufError, Result};
use reader::Reader;
pub use value::{Array, Metadata, Value, ValueType};

pub const MAGIC: [u8; 4] = *b"GGUF";

#[derive(Debug)]
pub struct Gguf {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata: Metadata,
}

impl Gguf {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut r = Reader::new(bytes);

        let magic = r.array::<4>()?;
        if magic != MAGIC {
            return Err(GgufError::BadMagic(magic));
        }
        // v2 has the same layout as v3, it only predates big-endian support.
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count = r.u64()?;
        let metadata_count = r.u64()?;

        let metadata = Metadata::read(&mut r, metadata_count)?;

        Ok(Self {
            version,
            tensor_count,
            metadata,
        })
    }
}

#[cfg(test)]
mod tests;
