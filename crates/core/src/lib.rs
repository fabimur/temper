//! Shared vocabulary for the rest of the workspace: dtypes, the tensor handle and
//! the `Backend` trait every kernel implementation has to provide.

mod dtype;
mod error;

pub use dtype::DType;
pub use error::{Error, Result};
