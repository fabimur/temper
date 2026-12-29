//! Minimal safetensors reader.
//!
//! The format is an 8 byte little-endian header length, a JSON header mapping tensor
//! names to `{dtype, shape, data_offsets}`, and then the raw tensor bytes. The golden
//! fixtures produced by `tools/golden` are stored this way.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;
use thiserror::Error;

/// Real headers are a few kilobytes. Anything past this is not a safetensors file.
const MAX_HEADER_LEN: u64 = 64 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum SafetensorsError {
    #[error("i/o error")]
    Io(#[from] std::io::Error),

    #[error("file is too short to hold a header")]
    Truncated,

    #[error("header length {0} is larger than the file or the {MAX_HEADER_LEN} byte limit")]
    BadHeaderLen(u64),

    #[error("header is not valid json")]
    Json(#[from] serde_json::Error),

    #[error("tensor `{name}`: unknown dtype {dtype}")]
    UnknownDtype { name: String, dtype: String },

    #[error("tensor `{name}`: data offsets {begin}..{end} do not match shape {shape:?} or fall outside the file")]
    BadOffsets {
        name: String,
        begin: u64,
        end: u64,
        shape: Vec<u64>,
    },

    #[error("tensor `{name}` is {found}, expected {expected}")]
    WrongDtype {
        name: String,
        found: &'static str,
        expected: &'static str,
    },

    #[error("tensor `{0}` not found")]
    NotFound(String),
}

pub type Result<T> = std::result::Result<T, SafetensorsError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F16,
    F32,
    F64,
    I32,
    I64,
    U8,
}

impl Dtype {
    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "F16" => Self::F16,
            "F32" => Self::F32,
            "F64" => Self::F64,
            "I32" => Self::I32,
            "I64" => Self::I64,
            "U8" => Self::U8,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "F16",
            Self::F32 => "F32",
            Self::F64 => "F64",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::U8 => "U8",
        }
    }

    pub fn size(self) -> u64 {
        match self {
            Self::U8 => 1,
            Self::F16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
        }
    }
}

#[derive(Deserialize)]
struct RawEntry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

#[derive(Debug)]
struct Entry {
    dtype: Dtype,
    shape: Vec<usize>,
    range: std::ops::Range<usize>,
}

/// A safetensors file read fully into memory. Fine for fixtures; model weights go
/// through the mmap-backed GGUF loader instead.
#[derive(Debug)]
pub struct SafeTensors {
    bytes: Vec<u8>,
    entries: HashMap<String, Entry>,
}

/// One tensor borrowed from a [`SafeTensors`].
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    name: &'a str,
    pub dtype: Dtype,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

impl SafeTensors {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(std::fs::read(path)?)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let Some(len_bytes) = bytes.first_chunk::<8>() else {
            return Err(SafetensorsError::Truncated);
        };
        let header_len = u64::from_le_bytes(*len_bytes);
        if header_len > MAX_HEADER_LEN || header_len > (bytes.len() - 8) as u64 {
            return Err(SafetensorsError::BadHeaderLen(header_len));
        }
        let data_start = 8 + header_len as usize;
        let data_len = (bytes.len() - data_start) as u64;

        let mut header: HashMap<String, serde_json::Value> = serde_json::from_slice(&bytes[8..data_start])?;
        header.remove("__metadata__");

        let mut entries = HashMap::with_capacity(header.len());
        for (name, raw) in header {
            let raw: RawEntry = serde_json::from_value(raw)?;
            let Some(dtype) = Dtype::parse(&raw.dtype) else {
                return Err(SafetensorsError::UnknownDtype { name, dtype: raw.dtype });
            };
            let [begin, end] = raw.data_offsets;
            let expected = raw
                .shape
                .iter()
                .try_fold(dtype.size(), |acc, &dim| acc.checked_mul(dim));
            if begin > end || end > data_len || expected != Some(end - begin) {
                return Err(SafetensorsError::BadOffsets {
                    name,
                    begin,
                    end,
                    shape: raw.shape,
                });
            }
            let shape = raw.shape.iter().map(|&dim| dim as usize).collect();
            let range = data_start + begin as usize..data_start + end as usize;
            entries.insert(name, Entry { dtype, shape, range });
        }
        Ok(Self { bytes, entries })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let Some((name, entry)) = self.entries.get_key_value(name) else {
            return Err(SafetensorsError::NotFound(name.to_owned()));
        };
        Ok(TensorView {
            name,
            dtype: entry.dtype,
            shape: &entry.shape,
            data: &self.bytes[entry.range.clone()],
        })
    }
}

impl TensorView<'_> {
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        self.expect(Dtype::F32)?;
        Ok(self
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    /// Integer tensors as i64, whichever of the two widths they were saved with.
    pub fn to_i64(&self) -> Result<Vec<i64>> {
        match self.dtype {
            Dtype::I32 => Ok(self
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c).into())
                .collect()),
            _ => {
                self.expect(Dtype::I64)?;
                Ok(self
                    .data
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| i64::from_le_bytes(*c))
                    .collect())
            }
        }
    }

    fn expect(&self, expected: Dtype) -> Result<()> {
        if self.dtype == expected {
            Ok(())
        } else {
            Err(SafetensorsError::WrongDtype {
                name: self.name.to_owned(),
                found: self.dtype.name(),
                expected: expected.name(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        bytes
    }

    #[test]
    fn reads_tensors_by_name() {
        let mut data: Vec<u8> = [1.5f32, -2.0, 0.25, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        data.extend([7i64, -9].iter().flat_map(|v| v.to_le_bytes()));
        let header = r#"{"__metadata__":{"format":"pt"},
            "x":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},
            "ids":{"dtype":"I64","shape":[2],"data_offsets":[16,32]}}"#;
        let st = SafeTensors::from_bytes(file(header, &data)).unwrap();

        let x = st.tensor("x").unwrap();
        assert_eq!((x.dtype, x.shape), (Dtype::F32, [2, 2].as_slice()));
        assert_eq!(x.to_f32().unwrap(), [1.5, -2.0, 0.25, 4.0]);
        assert_eq!(st.tensor("ids").unwrap().to_i64().unwrap(), [7, -9]);
        assert!(matches!(
            st.tensor("ids").unwrap().to_f32(),
            Err(SafetensorsError::WrongDtype { .. })
        ));
        assert!(matches!(st.tensor("y"), Err(SafetensorsError::NotFound(_))));
    }

    #[test]
    fn rejects_offsets_that_do_not_match_the_shape() {
        let header = r#"{"x":{"dtype":"F32","shape":[4],"data_offsets":[0,12]}}"#;
        let err = SafeTensors::from_bytes(file(header, &[0; 16])).unwrap_err();
        assert!(matches!(err, SafetensorsError::BadOffsets { .. }));
        // Right size, but past the end of the file.
        let header = r#"{"x":{"dtype":"F32","shape":[4],"data_offsets":[8,24]}}"#;
        let err = SafeTensors::from_bytes(file(header, &[0; 16])).unwrap_err();
        assert!(matches!(err, SafetensorsError::BadOffsets { .. }));
    }

    #[test]
    fn rejects_bad_headers() {
        assert!(matches!(
            SafeTensors::from_bytes(vec![1, 2, 3]),
            Err(SafetensorsError::Truncated)
        ));
        let mut bytes = u64::MAX.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        assert!(matches!(
            SafeTensors::from_bytes(bytes),
            Err(SafetensorsError::BadHeaderLen(_))
        ));
        assert!(matches!(
            SafeTensors::from_bytes(file("{not json", &[])),
            Err(SafetensorsError::Json(_))
        ));
        let header = r#"{"x":{"dtype":"C64","shape":[1],"data_offsets":[0,8]}}"#;
        assert!(matches!(
            SafeTensors::from_bytes(file(header, &[0; 8])),
            Err(SafetensorsError::UnknownDtype { .. })
        ));
    }
}
