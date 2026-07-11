//! Reference backend: every operation as straightforward f32 code.
//!
//! This is what the Metal kernels are tested against, so the priority here is being
//! obviously correct, not being fast.

mod backend;
pub mod kernels;
mod tensor;

pub use backend::CpuBackend;
pub use tensor::{CpuStorage, CpuTensor};
