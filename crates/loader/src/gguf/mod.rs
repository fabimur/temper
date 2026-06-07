//! GGUF parsing.
//!
//! A GGUF file is, in order: magic, version, tensor count, metadata count, the metadata
//! key-value pairs, the tensor infos, padding up to the alignment, and the tensor data.
//! Everything is little-endian.

mod error;
mod reader;

pub use error::{GgufError, Result};
use reader::Reader;

pub const MAGIC: [u8; 4] = *b"GGUF";

#[derive(Debug)]
pub struct Gguf {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_count: u64,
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

        Ok(Self {
            version,
            tensor_count,
            metadata_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(magic: &[u8; 4], version: u32) -> Vec<u8> {
        let mut bytes = magic.to_vec();
        bytes.extend_from_slice(&version.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes
    }

    #[test]
    fn parses_an_empty_v3_file() {
        let gguf = Gguf::parse(&header(b"GGUF", 3)).unwrap();
        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.tensor_count, 0);
    }

    #[test]
    fn rejects_bad_magic() {
        assert!(matches!(Gguf::parse(&header(b"GGML", 3)), Err(GgufError::BadMagic(_))));
    }

    #[test]
    fn rejects_unknown_versions() {
        assert!(matches!(
            Gguf::parse(&header(b"GGUF", 1)),
            Err(GgufError::UnsupportedVersion(1))
        ));
        assert!(matches!(
            Gguf::parse(&header(b"GGUF", 4)),
            Err(GgufError::UnsupportedVersion(4))
        ));
    }

    #[test]
    fn rejects_truncated_header() {
        let bytes = header(b"GGUF", 3);
        for len in 0..bytes.len() {
            assert!(matches!(
                Gguf::parse(&bytes[..len]),
                Err(GgufError::UnexpectedEof { .. })
            ));
        }
    }
}
