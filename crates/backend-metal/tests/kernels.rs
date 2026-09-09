//! Every kernel against the CPU backend on random shapes and values (T2).
#![cfg(target_os = "macos")]

mod common;

use std::cell::OnceCell;

use common::{TOLERANCE, cpu};
use proptest::prelude::*;
use temper_backend_metal::MetalBackend;
use temper_core::compare::max_rel_diff;
use temper_core::{Attention, Backend, DType, MappedBytes, RopeLayout, Tensor};

thread_local! {
    // The backend is not Send, and compiling the kernels for every case would be slow.
    static METAL: OnceCell<Option<MetalBackend>> = const { OnceCell::new() };
}

/// Runs `test` with both backends, or not at all when there is no GPU.
fn both(
    test: impl FnOnce(&MetalBackend, &temper_backend_cpu::CpuBackend) -> Result<(), TestCaseError>,
) -> Result<(), TestCaseError> {
    METAL.with(|cell| match cell.get_or_init(common::metal) {
        Some(metal) => test(metal, &cpu()),
        None => Ok(()),
    })
}

/// Runs the same computation on both backends and compares the results.
fn agree<F>(compute: F) -> Result<(), TestCaseError>
where
    F: Fn(&dyn Ops) -> Vec<f32>,
{
    both(|metal, cpu| {
        let got = compute(metal);
        let want = compute(cpu);
        let diff = max_rel_diff(&got, &want);
        prop_assert!(
            diff < TOLERANCE,
            "relative difference {diff:e}\n metal {got:?}\n cpu   {want:?}"
        );
        Ok(())
    })
}

/// The part of `Backend` the tests use, with the storage type erased so one closure
/// can drive either backend.
trait Ops {
    fn matmul(&self, x: &Mat, w: &Mat, bias: Option<&Mat>) -> Vec<f32>;
    fn rms_norm(&self, x: &Mat, weight: &Mat, eps: f32) -> Vec<f32>;
    fn add(&self, a: &Mat, b: &Mat) -> Vec<f32>;
    fn silu_mul(&self, a: &Mat, b: &Mat) -> Vec<f32>;
    fn embed(&self, table: &Mat, ids: &[u32]) -> Vec<f32>;
    fn row(&self, x: &Mat, index: usize) -> Vec<f32>;
    fn rope(&self, x: &Mat, freqs: &[f32], layout: RopeLayout, n_heads: usize, pos: usize) -> Vec<f32>;
    fn attention(&self, case: &AttentionCase) -> Vec<f32>;
    fn quantized(&self, case: &QuantCase) -> Vec<f32>;
}

/// A quantized weight as raw blocks, an input for it, and rows to look up.
#[derive(Debug, Clone)]
struct QuantCase {
    dtype: DType,
    rows: usize,
    cols: usize,
    blocks: Vec<u8>,
    x: Mat,
    bias: Option<Mat>,
    ids: Vec<u32>,
}

#[derive(Debug, Clone)]
struct Mat {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

#[derive(Debug, Clone)]
struct AttentionCase {
    n_heads: usize,
    n_kv_heads: usize,
    /// Rows already in the cache, then the rows of this step.
    past: Mat,
    k: Mat,
    v: Mat,
    q: Mat,
    capacity: usize,
}

impl<B: Backend> Ops for B {
    fn matmul(&self, x: &Mat, w: &Mat, bias: Option<&Mat>) -> Vec<f32> {
        let (x, w) = (up(self, x), up(self, w));
        let out = match bias {
            Some(bias) => self.matmul_add(&x, &w, &up(self, bias)),
            None => self.matmul(&x, &w),
        };
        self.to_f32(&out.unwrap()).unwrap()
    }

    fn rms_norm(&self, x: &Mat, weight: &Mat, eps: f32) -> Vec<f32> {
        self.to_f32(&self.rms_norm(&up(self, x), &up(self, weight), eps).unwrap())
            .unwrap()
    }

    fn add(&self, a: &Mat, b: &Mat) -> Vec<f32> {
        self.to_f32(&Backend::add(self, &up(self, a), &up(self, b)).unwrap())
            .unwrap()
    }

    fn silu_mul(&self, a: &Mat, b: &Mat) -> Vec<f32> {
        self.to_f32(&Backend::silu_mul(self, &up(self, a), &up(self, b)).unwrap())
            .unwrap()
    }

    fn embed(&self, table: &Mat, ids: &[u32]) -> Vec<f32> {
        self.to_f32(&Backend::embed(self, &up(self, table), ids).unwrap())
            .unwrap()
    }

    fn row(&self, x: &Mat, index: usize) -> Vec<f32> {
        self.to_f32(&Backend::row(self, &up(self, x), index).unwrap()).unwrap()
    }

    fn rope(&self, x: &Mat, freqs: &[f32], layout: RopeLayout, n_heads: usize, pos: usize) -> Vec<f32> {
        let freqs = self.constant_f32(freqs, 1, freqs.len()).unwrap();
        self.to_f32(&Backend::rope(self, &up(self, x), &freqs, layout, n_heads, pos).unwrap())
            .unwrap()
    }

    fn attention(&self, case: &AttentionCase) -> Vec<f32> {
        let pos = case.past.rows;
        let mut k_cache = self.alloc(case.capacity, case.k.cols).unwrap();
        let mut v_cache = self.alloc(case.capacity, case.v.cols).unwrap();
        // The same rows serve as past keys and past values; all that matters is
        // that both backends see the same cache.
        if pos > 0 {
            self.kv_write(&mut k_cache, &up(self, &case.past), 0).unwrap();
            self.kv_write(&mut v_cache, &up(self, &case.past), 0).unwrap();
        }
        // One step, as the model does it: write the new rows, then attend.
        self.begin_step().unwrap();
        self.kv_write(&mut k_cache, &up(self, &case.k), pos).unwrap();
        self.kv_write(&mut v_cache, &up(self, &case.v), pos).unwrap();
        let params = Attention {
            n_heads: case.n_heads,
            n_kv_heads: case.n_kv_heads,
            pos,
        };
        let out = Backend::attention(self, &up(self, &case.q), &k_cache, &v_cache, params).unwrap();
        self.end_step().unwrap();
        self.to_f32(&out).unwrap()
    }

    /// The matmul, the embedding lookup and the full decode, one after the other.
    fn quantized(&self, case: &QuantCase) -> Vec<f32> {
        let w = quantized_weight(self, case);
        let x = up(self, &case.x);
        let product = match &case.bias {
            Some(bias) => self.matmul_add(&x, &w, &up(self, bias)),
            None => Backend::matmul(self, &x, &w),
        };
        let mut all = self.to_f32(&product.unwrap()).unwrap();
        all.extend(self.to_f32(&Backend::embed(self, &w, &case.ids).unwrap()).unwrap());
        all.extend(self.to_f32(&w).unwrap());
        all
    }
}

fn quantized_weight<B: Backend>(backend: &B, case: &QuantCase) -> Tensor<B::Storage> {
    let bytes: temper_core::SharedBytes = std::sync::Arc::new(case.blocks.clone());
    let mapped = MappedBytes {
        bytes,
        range: 0..case.blocks.len(),
    };
    backend.from_mmap(mapped, case.dtype, case.rows, case.cols).unwrap()
}

fn up<B: Backend + ?Sized>(backend: &B, m: &Mat) -> Tensor<B::Storage> {
    backend.from_f32(&m.data, m.rows, m.cols).unwrap()
}

fn mat(rows: usize, cols: usize, range: f32) -> impl Strategy<Value = Mat> {
    prop::collection::vec(-range..range, rows * cols).prop_map(move |data| Mat { rows, cols, data })
}

fn layout() -> impl Strategy<Value = RopeLayout> {
    prop_oneof![Just(RopeLayout::Interleaved), Just(RopeLayout::Halves)]
}

fn attention_case() -> impl Strategy<Value = AttentionCase> {
    // (kv heads, query heads per kv head, half the head size, past rows, new rows, spare capacity)
    (1usize..4, 1usize..4, 1usize..9, 0usize..12, 1usize..13, 0usize..3).prop_flat_map(
        |(n_kv_heads, group, half, past, new, spare)| {
            let head_dim = 2 * half;
            let n_heads = n_kv_heads * group;
            let kv = n_kv_heads * head_dim;
            (
                mat(past, kv, 2.0),
                mat(new, kv, 2.0),
                mat(new, kv, 2.0),
                mat(new, n_heads * head_dim, 2.0),
            )
                .prop_map(move |(past_rows, k, v, q)| AttentionCase {
                    n_heads,
                    n_kv_heads,
                    past: past_rows,
                    k,
                    v,
                    q,
                    capacity: past + new + spare,
                })
        },
    )
}

fn quant_case() -> impl Strategy<Value = QuantCase> {
    // (type, output rows, blocks per row, input rows, bias?)
    (
        prop_oneof![Just(DType::Q8_0), Just(DType::Q4_0)],
        1usize..40,
        1usize..5,
        1usize..20,
        any::<bool>(),
    )
        .prop_flat_map(|(dtype, rows, blocks_per_row, n, with_bias)| {
            let cols = 32 * blocks_per_row;
            let (_, block_bytes) = dtype.block();
            // Any bytes are valid blocks; only the scales are kept in a sane range.
            let blocks =
                prop::collection::vec(any::<u8>(), rows * blocks_per_row * block_bytes).prop_map(move |mut bytes| {
                    for block in bytes.chunks_exact_mut(block_bytes) {
                        let scale = 0.002 + f32::from(block[0]) / 2000.0;
                        block[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
                    }
                    bytes
                });
            (
                blocks,
                mat(n, cols, 2.0),
                mat(1, rows, 2.0),
                prop::collection::vec(0..rows as u32, 1..6),
            )
                .prop_map(move |(blocks, x, bias, ids)| QuantCase {
                    dtype,
                    rows,
                    cols,
                    blocks,
                    x,
                    bias: with_bias.then_some(bias),
                    ids,
                })
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn matmul(
        (x, w, bias) in (1usize..44, 1usize..80, 1usize..70, any::<bool>())
            // Half the cases get dimensions the tiled kernel accepts.
            .prop_map(|(n, in_dim, out_dim, tiles)| if tiles { (n, in_dim.next_multiple_of(32), out_dim.next_multiple_of(8)) } else { (n, in_dim, out_dim) })
            .prop_flat_map(|(n, in_dim, out_dim)| (mat(n, in_dim, 2.0), mat(out_dim, in_dim, 2.0), mat(1, out_dim, 2.0))),
        with_bias: bool,
    ) {
        agree(|b| b.matmul(&x, &w, with_bias.then_some(&bias)))?;
    }

    #[test]
    fn rms_norm(
        (x, weight) in (1usize..6, 1usize..100).prop_flat_map(|(n, cols)| (mat(n, cols, 8.0), mat(1, cols, 2.0))),
        eps in prop_oneof![Just(1e-5f32), Just(1e-6f32)],
    ) {
        agree(|b| b.rms_norm(&x, &weight, eps))?;
    }

    #[test]
    fn add_and_silu_mul(
        (a, b) in (1usize..5, 1usize..70).prop_flat_map(|(n, cols)| (mat(n, cols, 12.0), mat(n, cols, 4.0))),
    ) {
        agree(|backend| backend.add(&a, &b))?;
        agree(|backend| backend.silu_mul(&a, &b))?;
    }

    #[test]
    fn embed_and_row(
        (table, ids) in (1usize..20, 1usize..40)
            .prop_flat_map(|(rows, cols)| (mat(rows, cols, 4.0), prop::collection::vec(0..rows as u32, 1..12))),
        pick: prop::sample::Index,
    ) {
        agree(|b| b.embed(&table, &ids))?;
        let index = pick.index(table.rows);
        agree(|b| b.row(&table, index))?;
    }

    #[test]
    fn rope(
        (x, freqs, n_heads) in (1usize..5, 1usize..5, 1usize..17).prop_flat_map(|(n, heads, half)| {
            (mat(n, heads * 2 * half, 4.0), prop::collection::vec(1e-4f32..1.0, half), Just(heads))
        }),
        layout in layout(),
        // Far positions are where an imprecise angle would show.
        pos in prop_oneof![0usize..64, 4_000usize..33_000],
    ) {
        agree(|b| b.rope(&x, &freqs, layout, n_heads, pos))?;
    }

    #[test]
    fn quantized_weights(case in quant_case()) {
        agree(|b| b.quantized(&case))?;
    }

    #[test]
    fn attention(case in attention_case()) {
        agree(|b| b.attention(&case))?;
    }
}

#[test]
fn silu_mul_survives_the_extremes() {
    both(|metal, cpu| {
        let gate = Mat {
            rows: 1,
            cols: 6,
            data: vec![-60000.0, -100.0, -20.0, 0.0, 20.0, 30000.0],
        };
        let up_values = Mat {
            rows: 1,
            cols: 6,
            data: vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        };
        let got = Ops::silu_mul(metal, &gate, &up_values);
        let want = Ops::silu_mul(cpu, &gate, &up_values);
        assert!(got.iter().all(|v| v.is_finite()), "{got:?}");
        assert!(max_rel_diff(&got, &want) < TOLERANCE, "{got:?} vs {want:?}");
        Ok(())
    })
    .unwrap();
}

#[test]
fn shape_errors_match_the_cpu_backend() {
    both(|metal, cpu| {
        fn rejects<B: Backend>(b: &B) -> [bool; 6] {
            let t = |rows, cols| b.from_f32(&vec![0.0; rows * cols], rows, cols).unwrap();
            let freqs = b.constant_f32(&[1.0, 0.1], 1, 2).unwrap();
            let mut cache = b.alloc(4, 4).unwrap();
            let bad_heads = Attention {
                n_heads: 4,
                n_kv_heads: 3,
                pos: 0,
            };
            let past_end = Attention {
                n_heads: 4,
                n_kv_heads: 2,
                pos: 4,
            };
            [
                b.matmul(&t(2, 3), &t(4, 2)).is_err(),
                b.matmul_add(&t(2, 3), &t(4, 3), &t(1, 3)).is_err(),
                b.add(&t(2, 3), &t(3, 2)).is_err(),
                b.rope(&t(1, 8), &freqs, RopeLayout::Halves, 4, 0).is_err(),
                b.kv_write(&mut cache, &t(2, 4), 3).is_err(),
                b.attention(&t(1, 8), &cache, &cache, bad_heads).is_err()
                    && b.attention(&t(1, 8), &cache, &cache, past_end).is_err()
                    && b.embed(&t(3, 2), &[3]).is_err()
                    && b.row(&t(3, 2), 3).is_err(),
            ]
        }
        assert_eq!(rejects(metal), [true; 6]);
        assert_eq!(rejects(cpu), [true; 6]);
        Ok(())
    })
    .unwrap();
}
