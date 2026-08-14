//! Times each kernel on the shapes of a real model.
//!
//!     cargo run --release -p temper-backend-metal --example kernels
//!
//! Prints the GPU time of one call, for one row (decoding) and for a prompt.
#![allow(clippy::print_stdout)]

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use temper_backend_metal::MetalBackend;
    use temper_core::{Attention, Backend, RopeLayout};

    // Qwen2.5-7B: the model the benchmarks in the README use.
    const DIM: usize = 3584;
    const FFN: usize = 18944;
    const HEADS: usize = 28;
    const KV_HEADS: usize = 4;
    const HEAD_DIM: usize = DIM / HEADS;
    const CONTEXT: usize = 1024;
    const REPEATS: usize = 20;

    let metal = MetalBackend::new()?;
    println!("{}", metal.device_name());

    let wave = |len: usize, seed: f32| -> Vec<f32> { (0..len).map(|i| (i as f32 * seed).sin()).collect() };
    let weight = |rows: usize, cols: usize| metal.from_f32(&wave(rows * cols, 0.37), rows, cols);
    let w_up = weight(FFN, DIM)?;
    let w_down = weight(DIM, FFN)?;
    let w_kv = weight(KV_HEADS * HEAD_DIM, DIM)?;
    let norm = weight(1, DIM)?;
    let freqs: Vec<f32> = (0..HEAD_DIM / 2)
        .map(|i| 1e6f32.powf(-(2.0 * i as f32) / HEAD_DIM as f32))
        .collect();
    let freqs = metal.constant_f32(&freqs, 1, HEAD_DIM / 2)?;
    let mut k_cache = metal.alloc(CONTEXT, KV_HEADS * HEAD_DIM)?;
    let mut v_cache = metal.alloc(CONTEXT, KV_HEADS * HEAD_DIM)?;
    let filler = metal.from_f32(&wave(CONTEXT * KV_HEADS * HEAD_DIM, 0.11), CONTEXT, KV_HEADS * HEAD_DIM)?;
    metal.kv_write(&mut k_cache, &filler, 0)?;
    metal.kv_write(&mut v_cache, &filler, 0)?;

    println!("{:<28} {:>12} {:>12}", "", "1 row", "128 rows");
    let time = |name: &str, op: &dyn Fn(usize) -> temper_core::Result<()>| -> temper_core::Result<()> {
        let mut columns = Vec::new();
        for rows in [1usize, 128] {
            op(rows)?; // warm the pool
            metal.sync()?;
            let before = metal.gpu_time();
            metal.begin_step()?;
            for _ in 0..REPEATS {
                op(rows)?;
            }
            metal.end_step()?;
            metal.sync()?;
            let each = (metal.gpu_time() - before).as_secs_f64() / REPEATS as f64;
            columns.push(format!("{:.1} us", each * 1e6));
        }
        println!("{name:<28} {:>12} {:>12}", columns[0], columns[1]);
        Ok(())
    };

    let x = |rows: usize, cols: usize| metal.from_f32(&wave(rows * cols, 0.23), rows, cols);
    let inputs: Vec<_> = [1usize, 128]
        .iter()
        .map(|&rows| (rows, x(rows, DIM), x(rows, FFN)))
        .collect();
    let input = |rows: usize| inputs.iter().find(|(r, ..)| *r == rows).expect("1 or 128");

    time(&format!("matmul {DIM} -> {FFN}"), &|rows| {
        metal
            .matmul(input(rows).1.as_ref().map_err(clone_err)?, &w_up)
            .map(drop)
    })?;
    time(&format!("matmul {FFN} -> {DIM}"), &|rows| {
        metal
            .matmul(input(rows).2.as_ref().map_err(clone_err)?, &w_down)
            .map(drop)
    })?;
    time(&format!("matmul {DIM} -> {}", KV_HEADS * HEAD_DIM), &|rows| {
        metal
            .matmul(input(rows).1.as_ref().map_err(clone_err)?, &w_kv)
            .map(drop)
    })?;
    time("rms_norm", &|rows| {
        metal
            .rms_norm(input(rows).1.as_ref().map_err(clone_err)?, &norm, 1e-6)
            .map(drop)
    })?;
    time("add", &|rows| {
        let x = input(rows).1.as_ref().map_err(clone_err)?;
        metal.add(x, x).map(drop)
    })?;
    time("silu_mul", &|rows| {
        let x = input(rows).2.as_ref().map_err(clone_err)?;
        metal.silu_mul(x, x).map(drop)
    })?;
    time("rope", &|rows| {
        let x = input(rows).1.as_ref().map_err(clone_err)?;
        metal.rope(x, &freqs, RopeLayout::Halves, HEADS, 0).map(drop)
    })?;
    time(&format!("attention over {CONTEXT}"), &|rows| {
        let q = input(rows).1.as_ref().map_err(clone_err)?;
        let params = Attention {
            n_heads: HEADS,
            n_kv_heads: KV_HEADS,
            pos: CONTEXT - rows,
        };
        metal.attention(q, &k_cache, &v_cache, params).map(drop)
    })?;
    Ok(())
}

#[cfg(target_os = "macos")]
fn clone_err(err: &temper_core::Error) -> temper_core::Error {
    temper_core::Error::Backend(err.to_string())
}
