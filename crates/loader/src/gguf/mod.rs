//! GGUF parsing.
//!
//! A GGUF file is, in order: magic, version, tensor count, metadata count, the metadata
//! key-value pairs, the tensor infos, padding up to the alignment, and the tensor data.
//! Everything is little-endian.

mod builder;
mod error;
mod file;
mod reader;
mod tensor;
mod value;

use std::collections::HashMap;

pub use builder::GgufBuilder;
pub use error::{GgufError, Result};
pub use file::GgufFile;
use reader::Reader;
pub use tensor::{GgmlType, TensorInfo};
pub use value::{Array, Metadata, Value, ValueType};

pub const MAGIC: [u8; 4] = *b"GGUF";

/// Alignment of the data section and of every tensor in it, unless
/// `general.alignment` says otherwise.
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// Everything in a GGUF file except the tensor data itself.
#[derive(Debug)]
pub struct Gguf {
    pub version: u32,
    pub metadata: Metadata,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    /// Absolute offset of the data section. Tensor offsets are relative to this.
    pub data_offset: u64,
    tensor_index: HashMap<String, usize>,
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
        let alignment = alignment(&metadata)?;

        if tensor_count.saturating_mul(tensor::MIN_TENSOR_INFO_SIZE) > r.remaining() as u64 {
            return Err(GgufError::CountTooLarge {
                what: "tensor",
                count: tensor_count,
                available: r.remaining(),
            });
        }
        let mut tensors = Vec::new();
        let mut tensor_index = HashMap::new();
        for _ in 0..tensor_count {
            let info = TensorInfo::read(&mut r)?;
            if tensor_index.insert(info.name.clone(), tensors.len()).is_some() {
                return Err(GgufError::DuplicateTensor(info.name));
            }
            tensors.push(info);
        }

        let data_offset = (r.position() as u64).next_multiple_of(alignment);
        let data_len = (bytes.len() as u64).saturating_sub(data_offset);
        for info in &tensors {
            info.check_bounds(alignment, data_len)?;
        }

        Ok(Self {
            version,
            metadata,
            tensors,
            alignment,
            data_offset,
            tensor_index,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }
}

fn alignment(metadata: &Metadata) -> Result<u64> {
    let Some(value) = metadata.get("general.alignment") else {
        return Ok(DEFAULT_ALIGNMENT);
    };
    match value.as_u64() {
        // Capped so that rounding an offset up to it cannot overflow.
        Some(alignment) if alignment.is_power_of_two() && alignment <= 1 << 32 => Ok(alignment),
        _ => Err(GgufError::BadAlignment(format!("{value:?}"))),
    }
}

#[cfg(test)]
mod tests;
