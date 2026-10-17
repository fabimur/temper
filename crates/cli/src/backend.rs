//! Choosing what runs the model.

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendKind {
    /// Reference implementation, runs anywhere
    Cpu,
    /// The GPU, on Apple Silicon
    Metal,
}

pub const DEFAULT_BACKEND: &str = BackendKind::DEFAULT.name();

impl BackendKind {
    pub const DEFAULT: Self = if cfg!(target_os = "macos") {
        Self::Metal
    } else {
        Self::Cpu
    };

    pub const fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Metal => "metal",
        }
    }
}

/// Calls a function that is generic over the backend with the backend that was
/// asked for: `with_backend!(kind, function, args...)` runs
/// `function(&backend, args...)`. The backends are different types, so this cannot
/// be an ordinary function.
macro_rules! with_backend {
    ($kind:expr, $function:path $(, $arg:expr)* $(,)?) => {
        match $kind {
            $crate::backend::BackendKind::Cpu => $function(&temper_backend_cpu::CpuBackend::new() $(, $arg)*),
            $crate::backend::BackendKind::Metal => {
                #[cfg(target_os = "macos")]
                {
                    use anyhow::Context as _;
                    let backend =
                        temper_backend_metal::MetalBackend::new().context("could not start the Metal backend")?;
                    $function(&backend $(, $arg)*)
                }
                #[cfg(not(target_os = "macos"))]
                {
                    anyhow::bail!("the Metal backend only exists on macOS, use --backend cpu")
                }
            }
        }
    };
}
pub(crate) use with_backend;
