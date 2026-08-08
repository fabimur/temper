//! Metal backend: the same operations as the CPU backend, as compute kernels.
//!
//! Activations are f16 and every accumulation runs in f32. The work of one forward
//! pass is encoded into a single command buffer, so the GPU is not waited on between
//! layers. Temporaries come from a buffer pool and f16 weights are used straight from
//! the mapped model file.
//!
//! The crate is empty on anything that is not macOS.
#![cfg(target_os = "macos")]
// Talking to Metal means calling Objective-C. Every unsafe block says why it is sound.
#![allow(unsafe_code)]

mod backend;
mod device;
mod pool;

pub use backend::{MetalBackend, MetalStorage, MetalTensor};
pub use device::{HAS_METALLIB, ShaderSource};
