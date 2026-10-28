//! The device, its command queue and the compiled kernels.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLSize,
};
use temper_core::{Error, Result};

pub(crate) type Device = Retained<ProtocolObject<dyn MTLDevice>>;
pub(crate) type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
pub(crate) type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub(crate) type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
pub(crate) type Encoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;

// MTLCreateSystemDefaultDevice returns nil in a command line program unless
// CoreGraphics is linked.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

const KERNEL_SOURCE: &str = include_str!("../shaders/kernels.metal");

#[cfg(temper_metallib)]
static METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.metallib"));

/// Whether this build carries the kernels precompiled.
pub const HAS_METALLIB: bool = cfg!(temper_metallib);

/// Where the kernels come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderSource {
    /// The .metallib compiled by the build script. Starts faster.
    Precompiled,
    /// Compile the source when the backend starts. Needs no Metal toolchain at build
    /// time, and a kernel can be edited without a full rebuild.
    Source,
}

impl ShaderSource {
    /// Precompiled kernels in release builds that have them, source otherwise.
    pub fn for_this_build() -> Self {
        if HAS_METALLIB && !cfg!(debug_assertions) {
            Self::Precompiled
        } else {
            Self::Source
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kernel {
    Embed,
    RmsNorm,
    Matmul,
    MatmulTiles,
    MatmulTilesQ8,
    MatmulTilesQ4,
    AddBias,
    DequantQ8,
    DequantQ4,
    MatmulQ8,
    MatmulQ4,
    Add,
    SiluMul,
    Copy,
    Rope,
    AttnScores,
    AttnSoftmax,
    AttnOut,
    AttnOutWide,
    AttnOutRows,
}

impl Kernel {
    const ALL: [Self; 20] = [
        Self::Embed,
        Self::RmsNorm,
        Self::Matmul,
        Self::MatmulTiles,
        Self::MatmulTilesQ8,
        Self::MatmulTilesQ4,
        Self::AddBias,
        Self::DequantQ8,
        Self::DequantQ4,
        Self::MatmulQ8,
        Self::MatmulQ4,
        Self::Add,
        Self::SiluMul,
        Self::Copy,
        Self::Rope,
        Self::AttnScores,
        Self::AttnSoftmax,
        Self::AttnOut,
        Self::AttnOutWide,
        Self::AttnOutRows,
    ];

    fn function(self) -> &'static str {
        match self {
            Self::Embed => "embed",
            Self::RmsNorm => "rms_norm",
            Self::Matmul => "matmul",
            Self::MatmulTiles => "matmul_tiles",
            Self::MatmulTilesQ8 => "matmul_tiles_q8_0",
            Self::MatmulTilesQ4 => "matmul_tiles_q4_0",
            Self::AddBias => "add_bias",
            Self::DequantQ8 => "dequant_q8_0",
            Self::DequantQ4 => "dequant_q4_0",
            Self::MatmulQ8 => "matmul_q8_0",
            Self::MatmulQ4 => "matmul_q4_0",
            Self::Add => "add",
            Self::SiluMul => "silu_mul",
            Self::Copy => "copy",
            Self::Rope => "rope",
            Self::AttnScores => "attn_scores",
            Self::AttnSoftmax => "attn_softmax",
            Self::AttnOut => "attn_out",
            Self::AttnOutWide => "attn_out_wide",
            Self::AttnOutRows => "attn_out_rows",
        }
    }
}

pub(crate) struct Pipeline {
    pub state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    width: usize,
    max_threads: usize,
}

impl Pipeline {
    /// Threadgroup size for a grid: as wide as the hardware runs in lockstep, and as
    /// many of those as one group may hold.
    pub fn group(&self, grid: [usize; 3]) -> MTLSize {
        if grid[1] == 1 && grid[2] == 1 {
            MTLSize {
                width: self.max_threads,
                height: 1,
                depth: 1,
            }
        } else {
            MTLSize {
                width: self.width,
                height: (self.max_threads / self.width).max(1),
                depth: 1,
            }
        }
    }
}

impl Pipeline {
    /// Whether a threadgroup of `threads` threads is allowed and is a whole number
    /// of SIMD groups.
    pub fn fits(&self, threads: usize) -> bool {
        threads <= self.max_threads && threads.is_multiple_of(self.width)
    }

    /// A threadgroup that is exactly one SIMD group.
    pub fn simd_group(&self) -> MTLSize {
        MTLSize {
            width: self.width,
            height: 1,
            depth: 1,
        }
    }
}

pub(crate) struct Context {
    pub device: Device,
    pub queue: Queue,
    /// Indexed by `Kernel as usize`. Every pipeline is built up front so that the first
    /// token does not pay for it.
    pipelines: Vec<Pipeline>,
}

pub(crate) fn ns_error(what: &str) -> impl Fn(Retained<NSError>) -> Error + '_ {
    move |err| Error::Backend(format!("{what}: {}", err.localizedDescription()))
}

impl Context {
    pub fn new(source: ShaderSource) -> Result<Self> {
        let device =
            MTLCreateSystemDefaultDevice().ok_or_else(|| Error::Backend("no Metal device available".into()))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| Error::Backend("could not create a Metal command queue".into()))?;
        let library = match source {
            ShaderSource::Source => device
                .newLibraryWithSource_options_error(&NSString::from_str(KERNEL_SOURCE), None)
                .map_err(ns_error("compiling the kernels"))?,
            ShaderSource::Precompiled => precompiled(&device)?,
        };

        let mut pipelines = Vec::with_capacity(Kernel::ALL.len());
        for kernel in Kernel::ALL {
            let name = kernel.function();
            let function = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| Error::Backend(format!("the kernel library has no function {name}")))?;
            let state = device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(ns_error(name))?;
            pipelines.push(Pipeline {
                width: state.threadExecutionWidth().max(1),
                max_threads: state.maxTotalThreadsPerThreadgroup().max(1),
                state,
            });
        }
        Ok(Self {
            device,
            queue,
            pipelines,
        })
    }

    pub fn pipeline(&self, kernel: Kernel) -> &Pipeline {
        &self.pipelines[kernel as usize]
    }
}

#[cfg(temper_metallib)]
fn precompiled(device: &Device) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
    let data = dispatch2::DispatchData::from_static_bytes(METALLIB);
    device
        .newLibraryWithData_error(&data)
        .map_err(ns_error("loading the precompiled kernels"))
}

#[cfg(not(temper_metallib))]
fn precompiled(_: &Device) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
    Err(Error::Backend(
        "this build has no precompiled kernels, the Metal toolchain was missing when it was built".into(),
    ))
}
