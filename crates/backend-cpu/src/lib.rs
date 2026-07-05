//! Reference backend: every operation as straightforward f32 code.
//!
//! This is what the Metal kernels are tested against, so the priority here is being
//! obviously correct, not being fast.

pub mod kernels;
mod tensor;

pub use tensor::{CpuStorage, CpuTensor};
