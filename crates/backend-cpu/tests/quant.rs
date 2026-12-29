//! Decoding against the reference implementation (T3).
//!
//! The fixture holds blocks quantized by the `gguf` Python package, which is
//! maintained alongside ggml, and what that package decodes them to. Decoding is
//! exact arithmetic on small integers and one multiplication, so the results have to
//! be identical bit for bit, not merely close.

use std::path::PathBuf;

use temper_backend_cpu::kernels::quant;
use temper_core::DType;
use temper_loader::safetensors::SafeTensors;

fn fixture() -> SafeTensors {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/quant-blocks.safetensors");
    SafeTensors::open(path).unwrap()
}

fn decodes_exactly(name: &str, dtype: DType) {
    let fixture = fixture();
    let blocks = fixture.tensor(name).unwrap();
    let want = fixture.tensor(&format!("{name}.decoded")).unwrap().to_f32().unwrap();
    let (block_values, block_bytes) = dtype.block();
    assert_eq!(blocks.data.len() / block_bytes * block_values, want.len());

    let mut got = vec![0.0f32; want.len()];
    quant::dequantize(dtype, blocks.data, &mut got);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{name} value {i}: {g} != {w}");
    }

    // Sanity check on the fixture itself: decoding lands near the original values.
    let original = fixture.tensor("values").unwrap().to_f32().unwrap();
    let steps = if dtype == DType::Q8_0 { 127.0 } else { 7.0 };
    for (row_got, row_original) in got.as_chunks::<32>().0.iter().zip(original.as_chunks::<32>().0) {
        let max = row_original.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (g, o) in row_got.iter().zip(row_original) {
            assert!(
                (g - o).abs() <= max / steps * 1.01 + 1e-9,
                "{name}: {g} is too far from {o}"
            );
        }
    }
}

#[test]
fn q8_0_matches_ggml_bit_for_bit() {
    decodes_exactly("q8_0", DType::Q8_0);
}

#[test]
fn q4_0_matches_ggml_bit_for_bit() {
    decodes_exactly("q4_0", DType::Q4_0);
}
