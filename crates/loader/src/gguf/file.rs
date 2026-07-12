//! A GGUF file mapped into memory.

use std::fs::File;
use std::ops::{Deref, Range};
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use super::error::{GgufError, Result};
use super::{Gguf, TensorInfo};

/// A parsed GGUF file together with the mapping that backs its tensors.
///
/// Opening a file reads the header and nothing else: the weights stay on disk until
/// something touches them, and the page cache is shared with every other process that
/// maps the same file.
#[derive(Debug)]
pub struct GgufFile {
    gguf: Gguf,
    mmap: Arc<Mmap>,
}

impl GgufFile {
    #[allow(unsafe_code)]
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: the mapping is read-only and we never hand out anything but shared
        // slices of it. What we cannot rule out is another process truncating or
        // rewriting the file while it is mapped; that is the usual mmap caveat and model
        // files are not expected to change under a running process.
        let mmap = unsafe { Mmap::map(&file)? };
        let gguf = Gguf::parse(&mmap)?;
        Ok(Self {
            gguf,
            mmap: Arc::new(mmap),
        })
    }

    /// Size of the whole file in bytes.
    pub fn len(&self) -> usize {
        self.mmap.len()
    }

    pub fn is_empty(&self) -> bool {
        self.mmap.is_empty()
    }

    /// Raw bytes of a tensor, straight from the mapping.
    pub fn tensor_data(&self, name: &str) -> Result<&[u8]> {
        let Some(info) = self.gguf.tensor(name) else {
            return Err(GgufError::TensorNotFound(name.to_owned()));
        };
        self.data(info)
    }

    /// Same as [`tensor_data`](Self::tensor_data) for an info that came from this file.
    pub fn data(&self, info: &TensorInfo) -> Result<&[u8]> {
        Ok(&self.mmap[self.data_range(info)?])
    }

    /// The whole file, shared. Together with [`data_range`](Self::data_range) this
    /// lets a backend keep a weight alive without copying it or borrowing from `self`.
    pub fn bytes(&self) -> Arc<dyn AsRef<[u8]> + Send + Sync> {
        self.mmap.clone()
    }

    /// Where a tensor's data sits inside [`bytes`](Self::bytes).
    pub fn data_range(&self, info: &TensorInfo) -> Result<Range<usize>> {
        let n_bytes = match info.n_bytes {
            Some(n_bytes) if info.dtype.is_supported() => n_bytes,
            _ => {
                return Err(GgufError::UnsupportedTensorType {
                    name: info.name.clone(),
                    dtype: info.dtype.name(),
                });
            }
        };
        // Offset and size were checked against the file length when it was parsed, but
        // `info` is a plain struct anyone can build, so this still must not panic.
        let start = self.gguf.data_offset.checked_add(info.offset);
        let end = start.and_then(|start| start.checked_add(n_bytes));
        match (start, end) {
            (Some(start), Some(end)) if end <= self.mmap.len() as u64 => Ok(start as usize..end as usize),
            _ => Err(GgufError::TensorOutOfBounds {
                name: info.name.clone(),
                offset: info.offset,
                size: n_bytes,
                data_len: (self.mmap.len() as u64).saturating_sub(self.gguf.data_offset),
            }),
        }
    }
}

impl Deref for GgufFile {
    type Target = Gguf;

    fn deref(&self) -> &Gguf {
        &self.gguf
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;
    use crate::gguf::{GgmlType, GgufBuilder, Value};

    fn write_temp(bytes: &[u8]) -> tempfile::NamedTempFile {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(bytes).unwrap();
        file.flush().unwrap();
        file
    }

    #[test]
    fn hands_out_the_bytes_of_each_tensor() {
        let a: Vec<u8> = [1.0f32, 2.0, 3.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b = vec![0xab; 34];
        let bytes = GgufBuilder::new()
            .kv("general.name", Value::String("tiny".to_owned()))
            .tensor("a", &[3], GgmlType::F32, a.clone())
            .tensor("b", &[32], GgmlType::Q8_0, b.clone())
            .build();
        let temp = write_temp(&bytes);

        let file = GgufFile::open(temp.path()).unwrap();
        assert_eq!(file.len(), bytes.len());
        assert_eq!(file.metadata.get("general.name").unwrap().as_str(), Some("tiny"));
        assert_eq!(file.tensor_data("a").unwrap(), a);
        assert_eq!(file.tensor_data("b").unwrap(), b);
        assert!(matches!(file.tensor_data("c"), Err(GgufError::TensorNotFound(_))));

        // The shared view outlives the file handle.
        let range = file.data_range(file.tensor("b").unwrap()).unwrap();
        let shared = file.bytes();
        drop(file);
        assert_eq!(&(*shared).as_ref()[range], b);
    }

    #[test]
    fn refuses_data_of_unsupported_types() {
        let bytes = GgufBuilder::new()
            .tensor("k", &[256], GgmlType::Other(12), vec![0; 144])
            .build();
        let temp = write_temp(&bytes);
        let file = GgufFile::open(temp.path()).unwrap();
        assert!(matches!(
            file.tensor_data("k"),
            Err(GgufError::UnsupportedTensorType { dtype, .. }) if dtype == "Q4_K"
        ));
    }

    #[test]
    fn open_reports_missing_and_malformed_files() {
        assert!(matches!(
            GgufFile::open("/nonexistent/model.gguf"),
            Err(GgufError::Io(_))
        ));
        let temp = write_temp(b"not a gguf file at all");
        assert!(matches!(GgufFile::open(temp.path()), Err(GgufError::BadMagic(_))));
        let empty = write_temp(b"");
        assert!(GgufFile::open(empty.path()).is_err());
    }
}
