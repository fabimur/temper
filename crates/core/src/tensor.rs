//! The tensor handle shared by all backends.

use std::ops::Range;
use std::sync::Arc;

use crate::DType;

/// Bytes that outlive whoever borrows them, in practice a memory-mapped model file.
/// Backends keep a clone so that weights can be used in place instead of copied.
pub type SharedBytes = Arc<dyn AsRef<[u8]> + Send + Sync>;

/// A range of a [`SharedBytes`]: where one weight lives inside the model file.
#[derive(Clone)]
pub struct MappedBytes {
    pub bytes: SharedBytes,
    pub range: Range<usize>,
}

impl MappedBytes {
    pub fn as_slice(&self) -> &[u8] {
        &(*self.bytes).as_ref()[self.range.clone()]
    }
}

/// A 2-D tensor: shape and dtype here, the data wherever the backend keeps it.
///
/// Everything in a decoder-only forward pass for one sequence is a matrix (tokens ×
/// width for activations, out × in for weights), so there is no general N-d shape.
/// Vectors such as norm weights and biases are `[1, n]`.
#[derive(Debug, Clone)]
pub struct Tensor<S> {
    pub rows: usize,
    pub cols: usize,
    pub dtype: DType,
    pub storage: S,
}

impl<S> Tensor<S> {
    pub fn new(rows: usize, cols: usize, dtype: DType, storage: S) -> Self {
        Self {
            rows,
            cols,
            dtype,
            storage,
        }
    }

    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }
}
