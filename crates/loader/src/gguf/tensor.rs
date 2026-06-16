//! Tensor infos: name, shape, type and where the data lives.

use super::error::{GgufError, Result};
use super::reader::Reader;

/// ggml never produces more than four dimensions.
const MAX_DIMS: u32 = 4;

/// Smallest possible tensor info: empty name (8), dim count (4), type (4), offset (8).
pub(crate) const MIN_TENSOR_INFO_SIZE: u64 = 24;

/// Tensor element type. Only the four formats temper can run have their own variant;
/// everything else is kept as its raw id so that a file can still be inspected.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    Other(u32),
}

impl GgmlType {
    pub fn from_code(code: u32) -> Self {
        match code {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            other => Self::Other(other),
        }
    }

    /// The id used on disk.
    pub fn code(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 8,
            Self::Other(code) => code,
        }
    }

    pub fn is_supported(self) -> bool {
        !matches!(self, Self::Other(_))
    }

    pub fn name(self) -> String {
        let name = match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q8_0 => "Q8_0",
            Self::Other(code) => match code {
                3 => "Q4_1",
                6 => "Q5_0",
                7 => "Q5_1",
                10 => "Q2_K",
                11 => "Q3_K",
                12 => "Q4_K",
                13 => "Q5_K",
                14 => "Q6_K",
                15 => "Q8_K",
                24 => "I8",
                25 => "I16",
                26 => "I32",
                27 => "I64",
                28 => "F64",
                30 => "BF16",
                _ => return format!("unknown({code})"),
            },
        };
        name.to_owned()
    }

    /// `(elements per block, bytes per block)`. Quantized formats pack 32 weights (256
    /// for k-quants) together with their scales. `None` when the layout is not known.
    pub fn block(self) -> Option<(u64, u64)> {
        Some(match self {
            Self::F32 => (1, 4),
            Self::F16 => (1, 2),
            // f16 scale + 32 nibbles
            Self::Q4_0 => (32, 18),
            // f16 scale + 32 int8
            Self::Q8_0 => (32, 34),
            Self::Other(code) => match code {
                3 => (32, 20),
                6 => (32, 22),
                7 => (32, 24),
                10 => (256, 84),
                11 => (256, 110),
                12 => (256, 144),
                13 => (256, 176),
                14 => (256, 210),
                15 => (256, 292),
                24 => (1, 1),
                25 | 30 => (1, 2),
                26 => (1, 4),
                27 | 28 => (1, 8),
                _ => return None,
            },
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    /// Shape in GGUF order: innermost dimension first, the reverse of how PyTorch
    /// prints it. A `[out, in]` linear weight is stored as `[in, out]`.
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    /// Offset from the start of the data section.
    pub offset: u64,
    pub n_elements: u64,
    /// Size of the data in bytes, `None` for types whose layout is unknown.
    pub n_bytes: Option<u64>,
}

impl TensorInfo {
    pub(crate) fn read(r: &mut Reader) -> Result<Self> {
        let name = r.string()?;
        let n_dims = r.u32()?;
        if n_dims > MAX_DIMS {
            return Err(GgufError::TooManyDims {
                name,
                n_dims,
                max: MAX_DIMS,
            });
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(r.u64()?);
        }
        let dtype = GgmlType::from_code(r.u32()?);
        let offset = r.u64()?;

        let Some(n_elements) = dims.iter().try_fold(1u64, |acc, &dim| acc.checked_mul(dim)) else {
            return Err(GgufError::ShapeOverflow { name, dims });
        };
        let n_bytes = match dtype.block() {
            None => None,
            Some((block_elements, block_bytes)) => {
                // Blocks never straddle rows, so the row length has to be a whole number of them.
                let row = dims.first().copied().unwrap_or(1);
                if !row.is_multiple_of(block_elements) {
                    return Err(GgufError::BadBlockShape {
                        name,
                        dtype: dtype.name(),
                        block: block_elements,
                        row,
                    });
                }
                match (n_elements / block_elements).checked_mul(block_bytes) {
                    Some(n_bytes) => Some(n_bytes),
                    None => return Err(GgufError::ShapeOverflow { name, dims }),
                }
            }
        };

        Ok(Self {
            name,
            dims,
            dtype,
            offset,
            n_elements,
            n_bytes,
        })
    }

    /// Checks that the data lies inside a data section of `data_len` bytes.
    pub(crate) fn check_bounds(&self, alignment: u64, data_len: u64) -> Result<()> {
        if !self.offset.is_multiple_of(alignment) {
            return Err(GgufError::MisalignedTensor {
                name: self.name.clone(),
                offset: self.offset,
                alignment,
            });
        }
        let size = self.n_bytes.unwrap_or(0);
        match self.offset.checked_add(size) {
            Some(end) if end <= data_len => Ok(()),
            _ => Err(GgufError::TensorOutOfBounds {
                name: self.name.clone(),
                offset: self.offset,
                size,
                data_len,
            }),
        }
    }
}
