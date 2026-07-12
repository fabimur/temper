//! Shared vocabulary for the rest of the workspace: dtypes, the tensor handle and
//! the `Backend` trait every kernel implementation has to provide.

mod backend;
pub mod compare;
mod dtype;
mod error;
mod kv;
mod tensor;

pub use backend::{Attention, Backend, RopeLayout};
pub use dtype::DType;
pub use error::{Error, Result};
pub use kv::KvCache;
pub use tensor::{MappedBytes, SharedBytes, Tensor};
