//! Key/value cache storage.

use crate::{Backend, Error, Result, Tensor};

struct LayerKv<S> {
    k: Tensor<S>,
    v: Tensor<S>,
}

/// The attention keys and values of one sequence, for every layer.
///
/// Each layer owns two `[capacity, kv_width]` tensors allocated once up front; row
/// `i` belongs to the token at position `i`. Decoding appends rows, so the memory is
/// contiguous and nothing is ever moved.
pub struct KvCache<B: Backend> {
    layers: Vec<LayerKv<B::Storage>>,
    len: usize,
    capacity: usize,
}

impl<B: Backend> KvCache<B> {
    /// `kv_width` is `n_kv_heads * head_dim`.
    pub fn new(backend: &B, n_layers: usize, capacity: usize, kv_width: usize) -> Result<Self> {
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(LayerKv {
                k: backend.alloc(capacity, kv_width)?,
                v: backend.alloc(capacity, kv_width)?,
            });
        }
        Ok(Self {
            layers,
            len: 0,
            capacity,
        })
    }

    /// Number of positions currently held.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn remaining(&self) -> usize {
        self.capacity - self.len
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// The key and value tensors of one layer.
    pub fn layer_mut(&mut self, index: usize) -> (&mut Tensor<B::Storage>, &mut Tensor<B::Storage>) {
        let layer = &mut self.layers[index];
        (&mut layer.k, &mut layer.v)
    }

    /// Records that `n` more positions have been written to every layer.
    pub fn advance(&mut self, n: usize) -> Result<()> {
        if n > self.remaining() {
            return Err(Error::OutOfRange {
                op: "kv cache",
                index: self.len + n,
                limit: self.capacity,
            });
        }
        self.len += n;
        Ok(())
    }

    /// Forgets everything from position `len` on. The rows are not cleared: they are
    /// simply overwritten by whatever is decoded next.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }
}
