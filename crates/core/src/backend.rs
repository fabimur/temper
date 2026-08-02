//! The interface between the model code and whatever runs the math.
//!
//! The forward pass is written once against this trait. The CPU backend implements
//! it with plain f32 loops and is the reference everything else is tested against;
//! the Metal backend implements the same operations as compute kernels.

use crate::tensor::MappedBytes;
use crate::{Result, Tensor};

/// Which elements of a head RoPE rotates together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeLayout {
    /// Pairs `(2i, 2i+1)`: the original Llama layout, what GGUF files with the
    /// `llama` architecture expect.
    Interleaved,
    /// Pairs `(i, i + d/2)`: the layout used by transformers, and by GGUF for
    /// Qwen2 and most other architectures.
    Halves,
}

#[derive(Debug, Clone, Copy)]
pub struct Attention {
    pub n_heads: usize,
    /// Key/value heads. Each one is shared by `n_heads / n_kv_heads` query heads.
    pub n_kv_heads: usize,
    /// Position of the first query row. Row `t` attends to cache rows `0..=pos + t`.
    pub pos: usize,
}

// The `from_*` constructors need the backend: on Metal they allocate device buffers.
#[allow(clippy::wrong_self_convention)]
pub trait Backend {
    /// Where this backend keeps tensor data.
    type Storage;

    fn name(&self) -> &'static str;

    /// The element type of activations and of the key/value cache.
    fn activation_dtype(&self) -> crate::DType;

    /// A zeroed activation tensor.
    fn alloc(&self, rows: usize, cols: usize) -> Result<Tensor<Self::Storage>>;

    /// A weight backed by a range of the mapped model file. The backend may keep
    /// using the mapping instead of copying.
    fn from_mmap(
        &self,
        data: MappedBytes,
        dtype: crate::DType,
        rows: usize,
        cols: usize,
    ) -> Result<Tensor<Self::Storage>>;

    /// An activation tensor with the given contents.
    fn from_f32(&self, data: &[f32], rows: usize, cols: usize) -> Result<Tensor<Self::Storage>>;

    /// A table of constants kept in full f32 precision whatever the activation type
    /// is. The RoPE frequencies need this: in f16 the angle of a far away position
    /// would be off by whole radians.
    fn constant_f32(&self, data: &[f32], rows: usize, cols: usize) -> Result<Tensor<Self::Storage>>;

    /// Copies a tensor back to the host, waiting for pending work if there is any.
    fn to_f32(&self, x: &Tensor<Self::Storage>) -> Result<Vec<f32>>;

    /// Marks the start of one forward pass. Backends that batch work (one command
    /// buffer per step on Metal) open the batch here.
    fn begin_step(&self) -> Result<()>;

    /// Submits whatever the step queued. Does not wait for it.
    fn end_step(&self) -> Result<()>;

    /// Rows `ids` of the embedding table: `[ids.len(), table.cols]`.
    fn embed(&self, table: &Tensor<Self::Storage>, ids: &[u32]) -> Result<Tensor<Self::Storage>>;

    /// `x * rsqrt(mean(x²) + eps) * weight` over each row.
    fn rms_norm(
        &self,
        x: &Tensor<Self::Storage>,
        weight: &Tensor<Self::Storage>,
        eps: f32,
    ) -> Result<Tensor<Self::Storage>>;

    /// `x · wᵀ` for `x: [n, in]` and `w: [out, in]`, giving `[n, out]`.
    fn matmul(&self, x: &Tensor<Self::Storage>, w: &Tensor<Self::Storage>) -> Result<Tensor<Self::Storage>>;

    /// [`matmul`](Self::matmul) plus a bias of shape `[1, out]` added to every row.
    fn matmul_add(
        &self,
        x: &Tensor<Self::Storage>,
        w: &Tensor<Self::Storage>,
        bias: &Tensor<Self::Storage>,
    ) -> Result<Tensor<Self::Storage>>;

    /// Element-wise sum of two tensors of the same shape.
    fn add(&self, a: &Tensor<Self::Storage>, b: &Tensor<Self::Storage>) -> Result<Tensor<Self::Storage>>;

    /// `silu(gate) * up`, the inside of a SwiGLU MLP.
    fn silu_mul(&self, gate: &Tensor<Self::Storage>, up: &Tensor<Self::Storage>) -> Result<Tensor<Self::Storage>>;

    /// Rotary position embedding. `x` is `[n, heads * head_dim]`, row `t` is at
    /// position `pos + t`, and `freqs` is a `[1, head_dim / 2]` constant.
    fn rope(
        &self,
        x: &Tensor<Self::Storage>,
        freqs: &Tensor<Self::Storage>,
        layout: RopeLayout,
        n_heads: usize,
        pos: usize,
    ) -> Result<Tensor<Self::Storage>>;

    /// Copies `rows` into `cache` starting at row `pos`.
    fn kv_write(&self, cache: &mut Tensor<Self::Storage>, rows: &Tensor<Self::Storage>, pos: usize) -> Result<()>;

    /// Causal scaled dot-product attention of `q` over the cached keys and values.
    /// The rows for the current step must already have been written to the cache.
    fn attention(
        &self,
        q: &Tensor<Self::Storage>,
        k_cache: &Tensor<Self::Storage>,
        v_cache: &Tensor<Self::Storage>,
        params: Attention,
    ) -> Result<Tensor<Self::Storage>>;

    /// Row `index` of `x` as a `[1, cols]` tensor.
    fn row(&self, x: &Tensor<Self::Storage>, index: usize) -> Result<Tensor<Self::Storage>>;
}
