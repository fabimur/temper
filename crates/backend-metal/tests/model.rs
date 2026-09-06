//! Whole models on the GPU against the CPU reference (NF2), plus the things only
//! the Metal backend does: precompiled kernels, pooled buffers, mapped weights.
#![cfg(target_os = "macos")]

mod common;

use std::io::Write;
use std::path::PathBuf;

use common::{TOLERANCE, cpu, metal};
use temper_backend_metal::{HAS_METALLIB, MetalBackend, ShaderSource};
use temper_core::compare::max_rel_diff;
use temper_core::{Backend, DType, MappedBytes};
use temper_loader::gguf::{GgmlType, GgufBuilder, GgufFile};
use temper_models::Llama;

fn fixture(name: &str) -> GgufFile {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name);
    GgufFile::open(path).unwrap()
}

const TOKENS: [u32; 12] = [1, 17, 200, 45, 45, 9, 131, 77, 250, 3, 64, 128];

fn close(what: &str, got: &[f32], want: &[f32]) {
    let diff = max_rel_diff(got, want);
    assert!(
        diff < TOLERANCE,
        "{what}: relative difference {diff:e} exceeds {TOLERANCE:e}"
    );
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

fn matches_the_cpu_backend(name: &str) {
    let Some(metal) = metal() else { return };
    let cpu = cpu();
    let file = fixture(name);
    let on_gpu = Llama::load(&metal, &file).unwrap();
    let on_cpu = Llama::load(&cpu, &file).unwrap();

    // A whole prompt at once, checked after every layer.
    let got = on_gpu
        .forward_traced(&metal, &TOKENS, &mut on_gpu.new_cache(&metal, 16).unwrap())
        .unwrap();
    let want = on_cpu
        .forward_traced(&cpu, &TOKENS, &mut on_cpu.new_cache(&cpu, 16).unwrap())
        .unwrap();
    assert_eq!(got.hidden.len(), want.hidden.len());
    for (i, (g, w)) in got.hidden.iter().zip(&want.hidden).enumerate() {
        close(&format!("{name} hidden state {i}"), g, w);
    }
    close(&format!("{name} final norm"), &got.final_norm, &want.final_norm);
    close(&format!("{name} logits"), &got.logits, &want.logits);
    assert_eq!(argmax(&got.logits), argmax(&want.logits));

    // Token by token through the KV cache.
    let mut gpu_cache = on_gpu.new_cache(&metal, 16).unwrap();
    let mut cpu_cache = on_cpu.new_cache(&cpu, 16).unwrap();
    for (i, token) in TOKENS.iter().enumerate() {
        let g = on_gpu.forward(&metal, &[*token], &mut gpu_cache).unwrap();
        let w = on_cpu.forward(&cpu, &[*token], &mut cpu_cache).unwrap();
        close(&format!("{name} logits at position {i}"), &g, &w);
    }
}

#[test]
fn tiny_llama_matches_the_cpu_backend() {
    matches_the_cpu_backend("tiny-llama.gguf");
}

#[test]
fn tiny_qwen2_matches_the_cpu_backend() {
    matches_the_cpu_backend("tiny-qwen2.gguf");
}

#[test]
fn quantized_models_match_the_cpu_backend() {
    for name in [
        "tiny-llama-q8_0.gguf",
        "tiny-llama-q4_0.gguf",
        "tiny-qwen2-q8_0.gguf",
        "tiny-qwen2-q4_0.gguf",
    ] {
        matches_the_cpu_backend(name);
    }
}

#[test]
fn precompiled_and_runtime_compiled_kernels_agree() {
    if metal().is_none() {
        return;
    }
    if !HAS_METALLIB {
        eprintln!("skipping, this build has no precompiled kernels");
        assert!(MetalBackend::with_shaders(ShaderSource::Precompiled).is_err());
        return;
    }
    let file = fixture("tiny-qwen2.gguf");
    let logits = |source| {
        let backend = MetalBackend::with_shaders(source).unwrap();
        let model = Llama::load(&backend, &file).unwrap();
        model
            .forward(&backend, &TOKENS, &mut model.new_cache(&backend, 16).unwrap())
            .unwrap()
    };
    let precompiled = logits(ShaderSource::Precompiled);
    let from_source = logits(ShaderSource::Source);
    close("precompiled against source", &precompiled, &from_source);
}

#[test]
fn decoding_stops_allocating_once_the_pool_is_warm() {
    let Some(metal) = metal() else { return };
    let file = fixture("tiny-llama.gguf");
    let model = Llama::load(&metal, &file).unwrap();
    let mut cache = model.new_cache(&metal, 64).unwrap();

    model.forward(&metal, &TOKENS, &mut cache).unwrap();
    for token in 0..4 {
        model.forward(&metal, &[token], &mut cache).unwrap();
    }
    let warm = metal.buffers_allocated();
    for token in 4..40 {
        model.forward(&metal, &[token], &mut cache).unwrap();
    }
    assert_eq!(metal.buffers_allocated(), warm, "decode steps allocated new buffers");
}

#[test]
fn f16_weights_are_used_from_the_mapped_file_without_a_copy() {
    let Some(metal) = metal() else { return };
    let cpu = cpu();
    let (rows, cols) = (300usize, 64usize);
    let values: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 37 % 1000) as f32 / 500.0) - 1.0)
        .collect();
    let f16_bytes: Vec<u8> = values
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect();
    // A second tensor so the first one is followed by more whole pages of file.
    let gguf = GgufBuilder::new()
        .tensor("w", &[cols as u64, rows as u64], GgmlType::F16, f16_bytes)
        .tensor("padding", &[65536], GgmlType::F16, vec![0; 131_072])
        .build();
    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    tmp.write_all(&gguf).unwrap();
    let file = GgufFile::open(tmp.path()).unwrap();

    let info = file.tensor("w").unwrap();
    let mapped = || MappedBytes {
        bytes: file.bytes(),
        range: file.data_range(info).unwrap(),
    };
    let before = metal.buffers_allocated();
    let w_gpu = metal.from_mmap(mapped(), DType::F16, rows, cols).unwrap();
    assert_eq!(metal.mapped_files(), 1, "the weight was copied instead of mapped");
    assert_eq!(metal.buffers_allocated(), before);
    // A second weight from the same file shares the buffer.
    let again = metal.from_mmap(mapped(), DType::F16, rows, cols).unwrap();
    assert_eq!(metal.mapped_files(), 1);

    let w_cpu = cpu.from_mmap(mapped(), DType::F16, rows, cols).unwrap();
    let x: Vec<f32> = (0..2 * cols).map(|i| (i as f32 * 0.3).sin()).collect();
    let want = cpu
        .to_f32(&cpu.matmul(&cpu.from_f32(&x, 2, cols).unwrap(), &w_cpu).unwrap())
        .unwrap();
    for weight in [&w_gpu, &again] {
        let got = metal
            .to_f32(&metal.matmul(&metal.from_f32(&x, 2, cols).unwrap(), weight).unwrap())
            .unwrap();
        close("matmul with a mapped weight", &got, &want);
    }
    assert_eq!(metal.to_f32(&w_gpu).unwrap(), cpu.to_f32(&w_cpu).unwrap());

    // The mapping is read-only: it must never be the target of a write.
    let mut weight = w_gpu;
    let rows_to_write = metal.from_f32(&x[..cols], 1, cols).unwrap();
    assert!(metal.kv_write(&mut weight, &rows_to_write, 0).is_err());

    // Weights outlive the file handle they came from.
    drop(file);
    let got = metal
        .to_f32(&metal.matmul(&metal.from_f32(&x, 2, cols).unwrap(), &weight).unwrap())
        .unwrap();
    close("matmul after the file was dropped", &got, &want);
}

#[test]
fn weights_that_are_not_page_aligned_are_copied() {
    let Some(metal) = metal() else { return };
    let values = [0.5f32, -1.25, 3.0, 8.0, -0.125, 100.0];
    let mut bytes = vec![0u8; 3];
    bytes.extend(values.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()));
    let shared: temper_core::SharedBytes = std::sync::Arc::new(bytes);
    let weight = metal
        .from_mmap(
            MappedBytes {
                bytes: shared,
                range: 3..15,
            },
            DType::F16,
            2,
            3,
        )
        .unwrap();
    assert_eq!(metal.mapped_files(), 0);
    assert_eq!(metal.to_f32(&weight).unwrap(), values);

    // f32 weights are narrowed to f16.
    let f32_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let shared: temper_core::SharedBytes = std::sync::Arc::new(f32_bytes);
    let mapped = MappedBytes {
        bytes: shared.clone(),
        range: 0..24,
    };
    assert_eq!(
        metal
            .to_f32(&metal.from_mmap(mapped, DType::F32, 2, 3).unwrap())
            .unwrap(),
        values
    );
    let wrong_size = MappedBytes {
        bytes: shared,
        range: 0..20,
    };
    assert!(metal.from_mmap(wrong_size, DType::F32, 2, 3).is_err());
}
