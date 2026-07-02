//! Element types a tensor can have.

/// The formats temper can run. Activations are always `F32` (CPU) or `F16` (Metal);
/// the quantized types only ever appear as weights.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    /// Blocks of 32 weights: one f16 scale and 32 int8 values.
    Q8_0,
    /// Blocks of 32 weights: one f16 scale and 32 4-bit values.
    Q4_0,
}

impl DType {
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }

    pub fn is_quantized(self) -> bool {
        matches!(self, Self::Q8_0 | Self::Q4_0)
    }

    /// `(elements per block, bytes per block)`.
    pub fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 => (1, 2),
            Self::Q8_0 => (32, 34),
            Self::Q4_0 => (32, 18),
        }
    }

    /// Bytes needed for a `[rows, cols]` tensor, or `None` if `cols` is not a whole
    /// number of blocks (blocks never straddle rows) or the size overflows.
    pub fn byte_len(self, rows: usize, cols: usize) -> Option<usize> {
        let (block_elements, block_bytes) = self.block();
        if !cols.is_multiple_of(block_elements) {
            return None;
        }
        rows.checked_mul(cols / block_elements)?.checked_mul(block_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_lengths() {
        assert_eq!(DType::F32.byte_len(3, 5), Some(60));
        assert_eq!(DType::F16.byte_len(3, 5), Some(30));
        assert_eq!(DType::Q8_0.byte_len(2, 64), Some(2 * 2 * 34));
        assert_eq!(DType::Q4_0.byte_len(2, 64), Some(2 * 2 * 18));
        assert_eq!(DType::Q4_0.byte_len(2, 48), None);
        assert_eq!(DType::F32.byte_len(usize::MAX, 2), None);
    }
}
