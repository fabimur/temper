//! Model architectures: configuration and the hand-written forward pass.

mod config;
mod error;

pub use config::{Architecture, ModelConfig};
pub use error::{ModelError, Result};
