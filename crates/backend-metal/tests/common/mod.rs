//! Helpers shared by the Metal tests.
#![allow(dead_code)]

use temper_backend_cpu::CpuBackend;
use temper_backend_metal::MetalBackend;

/// NF2: the Metal backend agrees with the CPU reference to this relative difference.
pub const TOLERANCE: f32 = 1e-2;

/// The GPU, or `None` on machines that have none (CI runners without Metal).
pub fn metal() -> Option<MetalBackend> {
    match MetalBackend::new() {
        Ok(backend) => Some(backend),
        Err(err) => {
            eprintln!("skipping, the Metal backend is not available: {err}");
            None
        }
    }
}

pub fn cpu() -> CpuBackend {
    CpuBackend::with_threads(1)
}
