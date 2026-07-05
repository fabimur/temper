//! Tensor storage for the CPU backend.

use temper_core::{DType, Error, MappedBytes, Result, Tensor};

/// Activations are owned `Vec<f32>`s. Weights are f32 too, either decoded into a
/// `Vec` at load time or, when the file already stores f32, read in place from the
/// mapping.
#[derive(Clone)]
pub enum CpuStorage {
    Owned(Vec<f32>),
    Mapped(MappedBytes),
}

pub type CpuTensor = Tensor<CpuStorage>;

impl CpuStorage {
    pub fn as_f32(&self) -> &[f32] {
        match self {
            Self::Owned(values) => values,
            // Alignment and length were checked when the tensor was created.
            Self::Mapped(mapped) => bytemuck::cast_slice(mapped.as_slice()),
        }
    }
}

impl std::fmt::Debug for CpuStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Owned(values) => write!(f, "Owned({} values)", values.len()),
            Self::Mapped(mapped) => write!(f, "Mapped({:?})", mapped.range),
        }
    }
}

pub(crate) fn owned(rows: usize, cols: usize, values: Vec<f32>) -> CpuTensor {
    debug_assert_eq!(values.len(), rows * cols);
    Tensor::new(rows, cols, DType::F32, CpuStorage::Owned(values))
}

/// Wraps a weight from the model file. f32 is used in place when the mapping is
/// suitably aligned (GGUF aligns tensors to 32 bytes, so in practice always); f16 is
/// widened to f32 once here, since the reference kernels only do f32 math.
pub(crate) fn from_mmap(data: MappedBytes, dtype: DType, rows: usize, cols: usize) -> Result<CpuTensor> {
    let bytes = data.as_slice();
    let expected = dtype.byte_len(rows, cols);
    if expected != Some(bytes.len()) {
        return Err(Error::WeightSize {
            dtype: dtype.name(),
            rows,
            cols,
            expected: expected.unwrap_or(usize::MAX),
            found: bytes.len(),
        });
    }
    match dtype {
        DType::F32 => {
            // Little-endian hosts only, which is every target we build for.
            if bytemuck::try_cast_slice::<u8, f32>(bytes).is_ok() {
                Ok(Tensor::new(rows, cols, DType::F32, CpuStorage::Mapped(data)))
            } else {
                let values = bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Ok(owned(rows, cols, values))
            }
        }
        DType::F16 => {
            let values = bytes
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            Ok(owned(rows, cols, values))
        }
        DType::Q8_0 | DType::Q4_0 => Err(Error::UnsupportedDType {
            op: "from_mmap",
            dtype: dtype.name(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    fn mapped(bytes: Vec<u8>, range: std::ops::Range<usize>) -> MappedBytes {
        MappedBytes {
            bytes: Arc::new(bytes),
            range,
        }
    }

    #[test]
    fn f32_weights_are_used_in_place_when_aligned() {
        let values = [1.0f32, -2.5, 3.25, 0.0, 7.0, 8.0];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let t = from_mmap(mapped(bytes.clone(), 0..24), DType::F32, 2, 3).unwrap();
        assert!(matches!(t.storage, CpuStorage::Mapped(_)));
        assert_eq!(t.storage.as_f32(), values);

        // An odd offset cannot be reinterpreted as f32; it is copied instead.
        let mut shifted = vec![0u8];
        shifted.extend_from_slice(&bytes);
        let t = from_mmap(mapped(shifted, 1..25), DType::F32, 2, 3).unwrap();
        assert!(matches!(t.storage, CpuStorage::Owned(_)));
        assert_eq!(t.storage.as_f32(), values);
    }

    #[test]
    fn f16_weights_are_widened() {
        let values = [0.5f32, -1.0, 1024.0];
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        let t = from_mmap(mapped(bytes, 0..6), DType::F16, 1, 3).unwrap();
        assert_eq!((t.dtype, t.storage.as_f32()), (DType::F32, values.as_slice()));
    }

    #[test]
    fn rejects_the_wrong_number_of_bytes() {
        let err = from_mmap(mapped(vec![0; 20], 0..20), DType::F32, 2, 3).unwrap_err();
        assert!(matches!(
            err,
            Error::WeightSize {
                expected: 24,
                found: 20,
                ..
            }
        ));
    }
}
