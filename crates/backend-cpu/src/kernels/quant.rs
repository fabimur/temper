//! The block-quantized weight formats of ggml.
//!
//! Both formats cut a row into blocks of 32 weights and store one f16 scale per
//! block. The weights of a block are small integers; the value is integer times scale.

use half::f16;
use temper_core::DType;

/// Weights per block, in every quantized format.
pub const BLOCK: usize = 32;

/// Q8_0: a scale followed by 32 signed bytes. 34 bytes per block.
pub fn dequantize_q8_0(blocks: &[u8], out: &mut [f32]) {
    debug_assert_eq!(blocks.len() / 34 * BLOCK, out.len());
    for (block, values) in blocks.as_chunks::<34>().0.iter().zip(out.as_chunks_mut::<BLOCK>().0) {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        for (value, &q) in values.iter_mut().zip(&block[2..]) {
            *value = f32::from(q as i8) * scale;
        }
    }
}

/// Q4_0: a scale followed by 16 bytes holding 32 4-bit values. 18 bytes per block.
///
/// Byte `j` carries weight `j` in its low nibble and weight `j + 16` in its high one.
/// A nibble `n` stands for the integer `n - 8`.
pub fn dequantize_q4_0(blocks: &[u8], out: &mut [f32]) {
    debug_assert_eq!(blocks.len() / 18 * BLOCK, out.len());
    for (block, values) in blocks.as_chunks::<18>().0.iter().zip(out.as_chunks_mut::<BLOCK>().0) {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let (low, high) = values.split_at_mut(BLOCK / 2);
        for ((lo, hi), &byte) in low.iter_mut().zip(high).zip(&block[2..]) {
            *lo = (f32::from(byte & 0x0f) - 8.0) * scale;
            *hi = (f32::from(byte >> 4) - 8.0) * scale;
        }
    }
}

/// Decodes whole blocks of either format. `dtype` has to be a quantized type.
pub fn dequantize(dtype: DType, blocks: &[u8], out: &mut [f32]) {
    match dtype {
        DType::Q8_0 => dequantize_q8_0(blocks, out),
        DType::Q4_0 => dequantize_q4_0(blocks, out),
        DType::F32 | DType::F16 => unreachable!("{} is not a quantized type", dtype.name()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_is_scale_times_signed_byte() {
        let mut block = f16::from_f32(0.5).to_le_bytes().to_vec();
        block.extend((0..32).map(|i| (i as i8 - 16) as u8));
        let mut out = [0.0; 32];
        dequantize_q8_0(&block, &mut out);
        assert_eq!(out[0], -8.0);
        assert_eq!(out[16], 0.0);
        assert_eq!(out[31], 7.5);

        // -128 and 127 are the ends of the range.
        block[2] = 0x80;
        block[3] = 0x7f;
        dequantize_q8_0(&block, &mut out);
        assert_eq!((out[0], out[1]), (-64.0, 63.5));
    }

    #[test]
    fn q4_0_splits_each_byte_into_two_weights_sixteen_apart() {
        let mut block = f16::from_f32(2.0).to_le_bytes().to_vec();
        // Byte j: low nibble j, high nibble 15 - j.
        block.extend((0..16u8).map(|j| j | ((15 - j) << 4)));
        let mut out = [0.0; 32];
        dequantize_q4_0(&block, &mut out);
        for j in 0..16 {
            assert_eq!(out[j], (j as f32 - 8.0) * 2.0);
            assert_eq!(out[j + 16], (7.0 - j as f32) * 2.0);
        }
    }

    #[test]
    fn several_blocks_and_a_zero_scale() {
        let mut blocks = Vec::new();
        for scale in [1.0f32, 0.0, -0.25] {
            blocks.extend(f16::from_f32(scale).to_le_bytes());
            blocks.extend([3u8; 32]);
        }
        let mut out = [9.0; 96];
        dequantize(DType::Q8_0, &blocks, &mut out);
        assert!(out[..32].iter().all(|&v| v == 3.0));
        assert!(out[32..64].iter().all(|&v| v == 0.0));
        assert!(out[64..].iter().all(|&v| v == -0.75));
    }
}
