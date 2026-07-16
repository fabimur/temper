//! Model architectures: configuration and the hand-written forward pass.

mod config;
mod error;
mod model;

pub use config::{Architecture, ModelConfig};
pub use error::{ModelError, Result};
pub use model::{Llama, Trace};
