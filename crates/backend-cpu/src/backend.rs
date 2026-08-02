//! `Backend` implementation on top of the kernels: shape checks and bookkeeping.

use temper_core::{Attention, Backend, DType, Error, MappedBytes, Result, RopeLayout};

use crate::kernels::{act, attention, matmul, norm, rope};
use crate::tensor::{self, CpuStorage, CpuTensor};

/// Threads beyond this stop helping: the matmuls are limited by memory bandwidth,
/// and on Apple Silicon the cores past the first few are efficiency cores.
const MAX_THREADS: usize = 8;

#[derive(Debug, Clone, Copy)]
pub struct CpuBackend {
    threads: usize,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuBackend {
    /// A backend that spreads large matmuls over the available cores.
    pub fn new() -> Self {
        let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        Self::with_threads(cores.min(MAX_THREADS))
    }

    pub fn with_threads(threads: usize) -> Self {
        Self {
            threads: threads.max(1),
        }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }
}

fn same_shape(op: &'static str, a: &CpuTensor, b: &CpuTensor) -> Result<()> {
    if a.shape() == b.shape() {
        Ok(())
    } else {
        Err(Error::shape(op, format!("{:?} and {:?} differ", a.shape(), b.shape())))
    }
}

/// A `[1, cols]` tensor that has to line up with the columns of `x`.
fn row_vector(op: &'static str, what: &str, v: &CpuTensor, cols: usize) -> Result<()> {
    if v.shape() == [1, cols] {
        Ok(())
    } else {
        Err(Error::shape(
            op,
            format!("{what} is {:?}, expected [1, {cols}]", v.shape()),
        ))
    }
}

fn check_matmul(op: &'static str, x: &CpuTensor, w: &CpuTensor) -> Result<()> {
    if x.cols == w.cols {
        Ok(())
    } else {
        Err(Error::shape(
            op,
            format!("input is {:?} but the weight is {:?}", x.shape(), w.shape()),
        ))
    }
}

impl Backend for CpuBackend {
    type Storage = CpuStorage;

    fn name(&self) -> &'static str {
        "cpu"
    }

    fn activation_dtype(&self) -> DType {
        DType::F32
    }

    fn alloc(&self, rows: usize, cols: usize) -> Result<CpuTensor> {
        Ok(tensor::owned(rows, cols, vec![0.0; rows * cols]))
    }

    fn from_mmap(&self, data: MappedBytes, dtype: DType, rows: usize, cols: usize) -> Result<CpuTensor> {
        tensor::from_mmap(data, dtype, rows, cols)
    }

    fn from_f32(&self, data: &[f32], rows: usize, cols: usize) -> Result<CpuTensor> {
        if data.len() != rows * cols {
            return Err(Error::shape(
                "from_f32",
                format!("{} values for [{rows}, {cols}]", data.len()),
            ));
        }
        Ok(tensor::owned(rows, cols, data.to_vec()))
    }

    fn constant_f32(&self, data: &[f32], rows: usize, cols: usize) -> Result<CpuTensor> {
        self.from_f32(data, rows, cols)
    }

    fn to_f32(&self, x: &CpuTensor) -> Result<Vec<f32>> {
        Ok(x.storage.as_f32().to_vec())
    }

    fn begin_step(&self) -> Result<()> {
        Ok(())
    }

    fn end_step(&self) -> Result<()> {
        Ok(())
    }

    fn embed(&self, table: &CpuTensor, ids: &[u32]) -> Result<CpuTensor> {
        let weights = table.storage.as_f32();
        let mut out = Vec::with_capacity(ids.len() * table.cols);
        for &id in ids {
            let id = id as usize;
            if id >= table.rows {
                return Err(Error::OutOfRange {
                    op: "embed",
                    index: id,
                    limit: table.rows,
                });
            }
            out.extend_from_slice(&weights[id * table.cols..(id + 1) * table.cols]);
        }
        Ok(tensor::owned(ids.len(), table.cols, out))
    }

    fn rms_norm(&self, x: &CpuTensor, weight: &CpuTensor, eps: f32) -> Result<CpuTensor> {
        row_vector("rms_norm", "weight", weight, x.cols)?;
        let mut out = vec![0.0; x.len()];
        let weight = weight.storage.as_f32();
        for (x_row, out_row) in x
            .storage
            .as_f32()
            .chunks_exact(x.cols)
            .zip(out.chunks_exact_mut(x.cols))
        {
            norm::rms_norm(x_row, weight, eps, out_row);
        }
        Ok(tensor::owned(x.rows, x.cols, out))
    }

    fn matmul(&self, x: &CpuTensor, w: &CpuTensor) -> Result<CpuTensor> {
        check_matmul("matmul", x, w)?;
        let mut out = vec![0.0; x.rows * w.rows];
        matmul::matmul_parallel(
            x.storage.as_f32(),
            w.storage.as_f32(),
            None,
            w.cols,
            w.rows,
            &mut out,
            self.threads,
        );
        Ok(tensor::owned(x.rows, w.rows, out))
    }

    fn matmul_add(&self, x: &CpuTensor, w: &CpuTensor, bias: &CpuTensor) -> Result<CpuTensor> {
        check_matmul("matmul_add", x, w)?;
        row_vector("matmul_add", "bias", bias, w.rows)?;
        let mut out = vec![0.0; x.rows * w.rows];
        let bias = Some(bias.storage.as_f32());
        matmul::matmul_parallel(
            x.storage.as_f32(),
            w.storage.as_f32(),
            bias,
            w.cols,
            w.rows,
            &mut out,
            self.threads,
        );
        Ok(tensor::owned(x.rows, w.rows, out))
    }

    fn add(&self, a: &CpuTensor, b: &CpuTensor) -> Result<CpuTensor> {
        same_shape("add", a, b)?;
        let out = a
            .storage
            .as_f32()
            .iter()
            .zip(b.storage.as_f32())
            .map(|(x, y)| x + y)
            .collect();
        Ok(tensor::owned(a.rows, a.cols, out))
    }

    fn silu_mul(&self, gate: &CpuTensor, up: &CpuTensor) -> Result<CpuTensor> {
        same_shape("silu_mul", gate, up)?;
        let mut out = vec![0.0; gate.len()];
        act::silu_mul(gate.storage.as_f32(), up.storage.as_f32(), &mut out);
        Ok(tensor::owned(gate.rows, gate.cols, out))
    }

    fn rope(
        &self,
        x: &CpuTensor,
        freqs: &CpuTensor,
        layout: RopeLayout,
        n_heads: usize,
        pos: usize,
    ) -> Result<CpuTensor> {
        let head_dim = 2 * freqs.cols;
        if freqs.rows != 1 || n_heads == 0 || x.cols != n_heads * head_dim {
            return Err(Error::shape(
                "rope",
                format!(
                    "x is {:?}, expected {n_heads} heads of {head_dim} (freqs {:?})",
                    x.shape(),
                    freqs.shape()
                ),
            ));
        }
        let mut out = x.storage.as_f32().to_vec();
        rope::rope(&mut out, n_heads, pos, freqs.storage.as_f32(), layout);
        Ok(tensor::owned(x.rows, x.cols, out))
    }

    fn kv_write(&self, cache: &mut CpuTensor, rows: &CpuTensor, pos: usize) -> Result<()> {
        if rows.cols != cache.cols {
            return Err(Error::shape(
                "kv_write",
                format!("rows are {:?}, cache is {:?}", rows.shape(), cache.shape()),
            ));
        }
        if pos + rows.rows > cache.rows {
            return Err(Error::OutOfRange {
                op: "kv_write",
                index: pos + rows.rows,
                limit: cache.rows,
            });
        }
        let CpuStorage::Owned(dst) = &mut cache.storage else {
            return Err(Error::Backend(
                "kv_write: the cache has to be an allocated tensor, not a weight".into(),
            ));
        };
        dst[pos * cache.cols..(pos + rows.rows) * cache.cols].copy_from_slice(rows.storage.as_f32());
        Ok(())
    }

    fn attention(
        &self,
        q: &CpuTensor,
        k_cache: &CpuTensor,
        v_cache: &CpuTensor,
        params: Attention,
    ) -> Result<CpuTensor> {
        let Attention {
            n_heads,
            n_kv_heads,
            pos,
        } = params;
        if n_heads == 0 || n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) || !q.cols.is_multiple_of(n_heads) {
            return Err(Error::shape(
                "attention",
                format!(
                    "{n_heads} heads over {n_kv_heads} kv heads does not fit q {:?}",
                    q.shape()
                ),
            ));
        }
        let head_dim = q.cols / n_heads;
        if k_cache.cols != n_kv_heads * head_dim || k_cache.shape() != v_cache.shape() {
            return Err(Error::shape(
                "attention",
                format!(
                    "caches are {:?} and {:?}, expected [_, {}]",
                    k_cache.shape(),
                    v_cache.shape(),
                    n_kv_heads * head_dim
                ),
            ));
        }
        if pos + q.rows > k_cache.rows {
            return Err(Error::OutOfRange {
                op: "attention",
                index: pos + q.rows,
                limit: k_cache.rows,
            });
        }
        let heads = attention::Heads {
            n_heads,
            n_kv_heads,
            head_dim,
        };
        let mut out = vec![0.0; q.len()];
        attention::attention(
            q.storage.as_f32(),
            k_cache.storage.as_f32(),
            v_cache.storage.as_f32(),
            heads,
            pos,
            &mut out,
        );
        Ok(tensor::owned(q.rows, q.cols, out))
    }

    fn row(&self, x: &CpuTensor, index: usize) -> Result<CpuTensor> {
        if index >= x.rows {
            return Err(Error::OutOfRange {
                op: "row",
                index,
                limit: x.rows,
            });
        }
        let values = x.storage.as_f32()[index * x.cols..(index + 1) * x.cols].to_vec();
        Ok(tensor::owned(1, x.cols, values))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(non_upper_case_globals)]
    const CpuBackend: super::CpuBackend = super::CpuBackend { threads: 1 };

    fn t(rows: usize, cols: usize, values: &[f32]) -> CpuTensor {
        CpuBackend.from_f32(values, rows, cols).unwrap()
    }

    #[test]
    fn embed_gathers_rows_and_checks_ids() {
        let table = t(3, 2, &[0.0, 1.0, 10.0, 11.0, 20.0, 21.0]);
        let out = CpuBackend.embed(&table, &[2, 0, 2]).unwrap();
        assert_eq!(out.shape(), [3, 2]);
        assert_eq!(CpuBackend.to_f32(&out).unwrap(), [20.0, 21.0, 0.0, 1.0, 20.0, 21.0]);
        assert!(matches!(
            CpuBackend.embed(&table, &[3]),
            Err(Error::OutOfRange { index: 3, limit: 3, .. })
        ));
    }

    #[test]
    fn matmul_shapes() {
        let x = t(2, 3, &[1.0; 6]);
        let w = t(4, 3, &[1.0; 12]);
        assert_eq!(CpuBackend.matmul(&x, &w).unwrap().shape(), [2, 4]);
        assert!(matches!(
            CpuBackend.matmul(&w, &t(2, 2, &[0.0; 4])),
            Err(Error::Shape { .. })
        ));
        let bias = t(1, 4, &[1.0, 2.0, 3.0, 4.0]);
        let out = CpuBackend.matmul_add(&x, &w, &bias).unwrap();
        assert_eq!(
            CpuBackend.to_f32(&out).unwrap(),
            [4.0, 5.0, 6.0, 7.0, 4.0, 5.0, 6.0, 7.0]
        );
        assert!(CpuBackend.matmul_add(&x, &w, &t(1, 3, &[0.0; 3])).is_err());
    }

    #[test]
    fn kv_write_places_rows_and_respects_the_capacity() {
        let mut cache = CpuBackend.alloc(4, 2).unwrap();
        CpuBackend
            .kv_write(&mut cache, &t(2, 2, &[1.0, 2.0, 3.0, 4.0]), 1)
            .unwrap();
        assert_eq!(
            CpuBackend.to_f32(&cache).unwrap(),
            [0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0]
        );
        assert!(matches!(
            CpuBackend.kv_write(&mut cache, &t(2, 2, &[0.0; 4]), 3),
            Err(Error::OutOfRange { index: 5, limit: 4, .. })
        ));
        assert!(CpuBackend.kv_write(&mut cache, &t(1, 3, &[0.0; 3]), 0).is_err());
    }

    #[test]
    fn attention_rejects_inconsistent_head_counts() {
        let q = t(1, 8, &[0.0; 8]);
        let cache = CpuBackend.alloc(4, 4).unwrap();
        let ok = Attention {
            n_heads: 4,
            n_kv_heads: 2,
            pos: 0,
        };
        assert!(CpuBackend.attention(&q, &cache, &cache, ok).is_ok());
        for bad in [
            Attention {
                n_heads: 4,
                n_kv_heads: 3,
                pos: 0,
            },
            Attention {
                n_heads: 3,
                n_kv_heads: 1,
                pos: 0,
            },
            Attention {
                n_heads: 4,
                n_kv_heads: 4,
                pos: 0,
            },
            Attention {
                n_heads: 0,
                n_kv_heads: 0,
                pos: 0,
            },
        ] {
            assert!(CpuBackend.attention(&q, &cache, &cache, bad).is_err(), "{bad:?}");
        }
        let past_the_end = Attention {
            n_heads: 4,
            n_kv_heads: 2,
            pos: 4,
        };
        assert!(matches!(
            CpuBackend.attention(&q, &cache, &cache, past_the_end),
            Err(Error::OutOfRange { .. })
        ));
    }

    #[test]
    fn rope_checks_the_head_size() {
        let freqs = t(1, 2, &[1.0, 0.1]);
        assert!(
            CpuBackend
                .rope(&t(1, 8, &[0.0; 8]), &freqs, RopeLayout::Halves, 2, 0)
                .is_ok()
        );
        assert!(
            CpuBackend
                .rope(&t(1, 8, &[0.0; 8]), &freqs, RopeLayout::Halves, 4, 0)
                .is_err()
        );
    }

    #[test]
    fn kv_cache_tracks_its_length() {
        let mut cache = temper_core::KvCache::new(&CpuBackend, 2, 8, 4).unwrap();
        assert_eq!((cache.len(), cache.capacity(), cache.n_layers()), (0, 8, 2));
        let (k, v) = cache.layer_mut(1);
        assert_eq!((k.shape(), v.shape()), ([8, 4], [8, 4]));

        cache.advance(5).unwrap();
        assert_eq!(cache.remaining(), 3);
        assert!(cache.advance(4).is_err());
        assert_eq!(cache.len(), 5);

        cache.truncate(2);
        assert_eq!(cache.len(), 2);
        cache.truncate(6);
        assert_eq!(cache.len(), 2);
        cache.clear();
        assert!(cache.is_empty());
    }
}
