//! `Backend` on top of the kernels: shape checks, buffers and command encoding.

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::rc::Rc;
use std::time::Duration;

use half::f16;
use objc2::rc::autoreleasepool;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLDevice,
    MTLResourceOptions, MTLSize,
};
use temper_core::{Attention, Backend, DType, Error, MappedBytes, Result, RopeLayout, SharedBytes, Tensor};

use crate::device::{Buffer, CommandBuffer, Context, Encoder, Kernel, ShaderSource};
use crate::pool::Pool;

pub type MetalTensor = Tensor<MetalStorage>;

/// A device buffer, or a range of one.
pub struct MetalStorage {
    buffer: Buffer,
    /// Where the tensor starts inside the buffer, in bytes.
    offset: usize,
    /// Weights are read-only: they can be pages of the model file.
    writable: bool,
    /// Set for temporaries, which go back to the pool when dropped.
    pool: Option<Rc<Pool>>,
    /// Keeps the model file mapped for as long as a buffer points into it.
    _mapping: Option<SharedBytes>,
}

impl Drop for MetalStorage {
    fn drop(&mut self) {
        // Work that still uses the buffer may be queued. That is fine: whoever gets
        // the buffer next writes it from a kernel encoded after that work, and the
        // host only writes to buffers after waiting for the queue (see `upload`).
        if let Some(pool) = &self.pool {
            pool.give(self.buffer.clone());
        }
    }
}

/// The command buffer being filled, and the last one that was submitted.
#[derive(Default)]
struct Step {
    /// Between `begin_step` and `end_step`. Outside of a step every operation is
    /// submitted on its own.
    open: bool,
    current: Option<(CommandBuffer, Encoder)>,
    submitted: Option<CommandBuffer>,
}

/// A whole-file buffer over a mapped model, shared by every weight in it.
struct Mapping {
    base: usize,
    len: usize,
    buffer: Buffer,
}

pub struct MetalBackend {
    context: Context,
    pool: Rc<Pool>,
    step: RefCell<Step>,
    mappings: RefCell<Vec<Mapping>>,
    page_size: usize,
    gpu_time: Cell<f64>,
}

/// Outputs one SIMD group of the matmul kernel computes. Has to match the shader.
const MATMUL_ROWS: usize = 4;
/// Side of the blocks the tiled matmul kernel works on.
const TILE: usize = 8;
/// Side of the blocks one threadgroup of the tiled kernel stages, and the threads
/// it needs for that. Both have to match the shader.
const STAGE: usize = 32;
const STAGE_THREADS: usize = 128;

type Bound<'a> = (&'a ProtocolObject<dyn MTLBuffer>, usize);

fn bind(tensor: &MetalTensor) -> Bound<'_> {
    (&tensor.storage.buffer, tensor.storage.offset)
}

fn expect(op: &'static str, tensor: &MetalTensor, dtype: DType) -> Result<()> {
    if tensor.dtype == dtype {
        Ok(())
    } else {
        Err(Error::UnsupportedDType {
            op,
            dtype: tensor.dtype.name(),
        })
    }
}

fn same_shape(op: &'static str, a: &MetalTensor, b: &MetalTensor) -> Result<()> {
    if a.shape() == b.shape() {
        Ok(())
    } else {
        Err(Error::shape(op, format!("{:?} and {:?} differ", a.shape(), b.shape())))
    }
}

fn row_vector(op: &'static str, what: &str, v: &MetalTensor, cols: usize) -> Result<()> {
    if v.shape() == [1, cols] {
        Ok(())
    } else {
        Err(Error::shape(
            op,
            format!("{what} is {:?}, expected [1, {cols}]", v.shape()),
        ))
    }
}

/// The kernels index with 32-bit integers.
fn index(op: &'static str, value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::OutOfRange {
        op,
        index: value,
        limit: u32::MAX as usize,
    })
}

impl MetalBackend {
    /// A backend on the system's default GPU.
    pub fn new() -> Result<Self> {
        Self::with_shaders(ShaderSource::for_this_build())
    }

    pub fn with_shaders(source: ShaderSource) -> Result<Self> {
        autoreleasepool(|_| {
            let context = Context::new(source)?;
            let pool = Rc::new(Pool::new(context.device.clone()));
            // SAFETY: getpagesize takes no arguments, has no preconditions and cannot fail.
            let page_size = unsafe { getpagesize() } as usize;
            Ok(Self {
                context,
                pool,
                step: RefCell::default(),
                mappings: RefCell::default(),
                page_size,
                gpu_time: Cell::new(0.0),
            })
        })
    }

    /// The name of the GPU.
    pub fn device_name(&self) -> String {
        self.context.device.name().to_string()
    }

    /// How many device buffers have been allocated since the backend was created.
    /// Stops growing once the pool is warm.
    pub fn buffers_allocated(&self) -> usize {
        self.pool.created()
    }

    /// Time the GPU spent executing the command buffers that were waited for, which
    /// is every forward pass. What is left of the wall clock is encoding and waiting.
    pub fn gpu_time(&self) -> Duration {
        Duration::from_secs_f64(self.gpu_time.get().max(0.0))
    }

    /// How many model files are wrapped as a device buffer without a copy.
    pub fn mapped_files(&self) -> usize {
        self.mappings.borrow().len()
    }

    /// Submits everything that is queued and waits for the GPU to finish it.
    pub fn sync(&self) -> Result<()> {
        let mut step = self.step.borrow_mut();
        submit(&mut step);
        let Some(command_buffer) = step.submitted.take() else {
            return Ok(());
        };
        // The queue runs command buffers in order, so the last one finishing means
        // all of them have.
        command_buffer.waitUntilCompleted();
        self.gpu_time
            .set(self.gpu_time.get() + command_buffer.GPUEndTime() - command_buffer.GPUStartTime());
        match command_buffer.error() {
            Some(err) => Err(Error::Backend(format!(
                "the GPU rejected a command buffer: {}",
                err.localizedDescription()
            ))),
            None => Ok(()),
        }
    }

    /// A temporary f16 tensor from the pool. Its contents are whatever was there.
    fn temporary(&self, rows: usize, cols: usize) -> Result<MetalTensor> {
        let buffer = self.pool.take(rows * cols * 2)?;
        Ok(self.pooled(buffer, rows, cols))
    }

    fn pooled(&self, buffer: Buffer, rows: usize, cols: usize) -> MetalTensor {
        let storage = MetalStorage {
            buffer,
            offset: 0,
            writable: true,
            pool: Some(self.pool.clone()),
            _mapping: None,
        };
        Tensor::new(rows, cols, DType::F16, storage)
    }

    fn owned(buffer: Buffer, rows: usize, cols: usize, dtype: DType, writable: bool) -> MetalTensor {
        Tensor::new(
            rows,
            cols,
            dtype,
            MetalStorage {
                buffer,
                offset: 0,
                writable,
                pool: None,
                _mapping: None,
            },
        )
    }

    /// A pooled buffer filled from the host.
    ///
    /// Waits for the queue first: the buffer may have belonged to a temporary that
    /// queued work still reads, and unlike a kernel the host would write to it now.
    fn upload(&self, bytes: usize, fill: impl FnOnce(&mut [u8])) -> Result<Buffer> {
        self.sync()?;
        let buffer = self.pool.take(bytes)?;
        fill_buffer(&buffer, bytes, fill);
        Ok(buffer)
    }

    /// Encodes one kernel invocation with one thread per grid point. `buffers` are
    /// bound in order, then `params`.
    fn run(&self, kernel: Kernel, buffers: &[Bound<'_>], params: &[u32], grid: [usize; 3]) -> Result<()> {
        self.encode(kernel, buffers, params, grid, None)
    }

    /// Like `run`, but every grid point gets a whole SIMD group whose lanes share
    /// the work, for the kernels that reduce over a row.
    fn run_groups(&self, kernel: Kernel, buffers: &[Bound<'_>], params: &[u32], grid: [usize; 3]) -> Result<()> {
        self.encode(kernel, buffers, params, grid, Some(0))
    }

    fn encode(
        &self,
        kernel: Kernel,
        buffers: &[Bound<'_>],
        params: &[u32],
        grid: [usize; 3],
        // None: a thread per grid point. Some(n): a threadgroup of n threads per grid
        // point, or of one SIMD group when n is 0.
        group_threads: Option<usize>,
    ) -> Result<()> {
        if grid.contains(&0) {
            return Ok(());
        }
        autoreleasepool(|_| {
            let mut step = self.step.borrow_mut();
            if step.current.is_none() {
                let command_buffer = self
                    .context
                    .queue
                    .commandBuffer()
                    .ok_or_else(|| Error::Backend("could not create a command buffer".into()))?;
                let encoder = command_buffer
                    .computeCommandEncoder()
                    .ok_or_else(|| Error::Backend("could not create a compute encoder".into()))?;
                step.current = Some((command_buffer, encoder));
            }
            let (_, encoder) = step.current.as_ref().expect("just created");

            let pipeline = self.context.pipeline(kernel);
            encoder.setComputePipelineState(&pipeline.state);
            for (slot, &(buffer, offset)) in buffers.iter().enumerate() {
                // SAFETY: the buffer is alive (the command buffer retains it) and every
                // caller checked that the kernel stays inside it from this offset.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), offset, slot) };
            }
            if let Some(first) = params.first() {
                // SAFETY: the pointer and length describe `params`, which Metal copies
                // before this call returns.
                unsafe {
                    encoder.setBytes_length_atIndex(
                        NonNull::from(first).cast::<c_void>(),
                        size_of_val(params),
                        buffers.len(),
                    );
                }
            }
            let size = MTLSize {
                width: grid[0],
                height: grid[1],
                depth: grid[2],
            };
            match group_threads {
                None => encoder.dispatchThreads_threadsPerThreadgroup(size, pipeline.group(grid)),
                Some(0) => encoder.dispatchThreadgroups_threadsPerThreadgroup(size, pipeline.simd_group()),
                Some(threads) => {
                    let group = MTLSize {
                        width: threads,
                        height: 1,
                        depth: 1,
                    };
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(size, group);
                }
            }

            if !step.open {
                submit(&mut step);
            }
            Ok(())
        })
    }

    /// A device buffer over a weight the kernels read in the format of the file (f16
    /// or quantized), without copying when the weight lies in whole pages of a mapping.
    fn map_weight(&self, data: MappedBytes, dtype: DType, rows: usize, cols: usize) -> Result<MetalTensor> {
        let whole: &[u8] = (*data.bytes).as_ref();
        let base = whole.as_ptr() as usize;
        // Only whole pages of the mapping are wrapped, so the buffer never reaches
        // past the bytes we were given.
        let len = whole.len() / self.page_size * self.page_size;
        if base.is_multiple_of(self.page_size) && data.range.end <= len && len <= self.context.device.maxBufferLength()
        {
            let mut mappings = self.mappings.borrow_mut();
            let known = mappings
                .iter()
                .find(|m| m.base == base && m.len == len)
                .map(|m| m.buffer.clone());
            let buffer = match known {
                Some(buffer) => Some(buffer),
                None => {
                    let pointer = NonNull::new(base as *mut c_void).expect("a non-empty slice has an address");
                    // SAFETY: the pointer is page aligned and `len` bytes from it are
                    // inside `whole`, which every tensor that uses this buffer keeps
                    // alive through `_mapping`. The memory is never written through the
                    // buffer: weights are only ever bound as kernel inputs, and
                    // `kv_write` refuses tensors that are not writable.
                    let buffer = unsafe {
                        self.context.device.newBufferWithBytesNoCopy_length_options_deallocator(
                            pointer,
                            len,
                            MTLResourceOptions::StorageModeShared,
                            None,
                        )
                    };
                    if let Some(buffer) = &buffer {
                        mappings.push(Mapping {
                            base,
                            len,
                            buffer: buffer.clone(),
                        });
                    }
                    buffer
                }
            };
            if let Some(buffer) = buffer {
                let storage = MetalStorage {
                    buffer,
                    offset: data.range.start,
                    writable: false,
                    pool: None,
                    _mapping: Some(data.bytes.clone()),
                };
                return Ok(Tensor::new(rows, cols, dtype, storage));
            }
        }
        // Not a page-aligned mapping (or Metal would not take it): copy.
        let bytes = data.as_slice();
        let buffer = self.pool.fresh(bytes.len())?;
        fill_buffer(&buffer, bytes.len(), |dst| dst.copy_from_slice(bytes));
        Ok(Self::owned(buffer, rows, cols, dtype, false))
    }
}

unsafe extern "C" {
    fn getpagesize() -> i32;
}

fn submit(step: &mut Step) {
    if let Some((command_buffer, encoder)) = step.current.take() {
        encoder.endEncoding();
        command_buffer.commit();
        step.submitted = Some(command_buffer);
    }
}

/// Lets `fill` write the first `bytes` bytes of a buffer no queued work uses.
fn fill_buffer(buffer: &Buffer, bytes: usize, fill: impl FnOnce(&mut [u8])) {
    debug_assert!(bytes <= buffer.length());
    // SAFETY: the buffer has shared storage, so `contents` is host memory that is
    // valid for its whole length, and `bytes` is within it. The callers only pass
    // buffers that are new or that the GPU is done with, so nothing else reads or
    // writes this memory while the slice exists.
    let dst = unsafe { std::slice::from_raw_parts_mut(buffer.contents().as_ptr().cast::<u8>(), bytes) };
    fill(dst);
}

impl Backend for MetalBackend {
    type Storage = MetalStorage;

    fn name(&self) -> &'static str {
        "metal"
    }

    fn activation_dtype(&self) -> DType {
        DType::F16
    }

    fn alloc(&self, rows: usize, cols: usize) -> Result<MetalTensor> {
        // New buffers are zeroed. This is what the KV cache is made of, so it does
        // not come from (or go back to) the pool.
        let buffer = self.pool.fresh(rows * cols * 2)?;
        Ok(Self::owned(buffer, rows, cols, DType::F16, true))
    }

    fn from_mmap(&self, data: MappedBytes, dtype: DType, rows: usize, cols: usize) -> Result<MetalTensor> {
        let found = data.as_slice().len();
        match dtype.byte_len(rows, cols) {
            Some(expected) if expected == found => {}
            expected => {
                return Err(Error::WeightSize {
                    dtype: dtype.name(),
                    rows,
                    cols,
                    expected: expected.unwrap_or(0),
                    found,
                });
            }
        }
        match dtype {
            DType::F16 | DType::Q8_0 | DType::Q4_0 => self.map_weight(data, dtype, rows, cols),
            DType::F32 => {
                // Norm weights and biases are stored as f32. They are small.
                let buffer = self.pool.fresh(rows * cols * 2)?;
                fill_buffer(&buffer, rows * cols * 2, |dst| {
                    for (out, value) in dst.chunks_exact_mut(2).zip(data.as_slice().chunks_exact(4)) {
                        let value = f32::from_le_bytes([value[0], value[1], value[2], value[3]]);
                        out.copy_from_slice(&f16::from_f32(value).to_le_bytes());
                    }
                });
                Ok(Self::owned(buffer, rows, cols, DType::F16, false))
            }
        }
    }

    fn from_f32(&self, data: &[f32], rows: usize, cols: usize) -> Result<MetalTensor> {
        if data.len() != rows * cols {
            return Err(Error::shape(
                "from_f32",
                format!("{} values for [{rows}, {cols}]", data.len()),
            ));
        }
        let buffer = self.upload(data.len() * 2, |dst| {
            for (out, &value) in dst.chunks_exact_mut(2).zip(data) {
                out.copy_from_slice(&f16::from_f32(value).to_le_bytes());
            }
        })?;
        Ok(self.pooled(buffer, rows, cols))
    }

    fn constant_f32(&self, data: &[f32], rows: usize, cols: usize) -> Result<MetalTensor> {
        if data.len() != rows * cols {
            return Err(Error::shape(
                "constant_f32",
                format!("{} values for [{rows}, {cols}]", data.len()),
            ));
        }
        let buffer = self.pool.fresh(data.len() * 4)?;
        fill_buffer(&buffer, data.len() * 4, |dst| {
            for (out, value) in dst.chunks_exact_mut(4).zip(data) {
                out.copy_from_slice(&value.to_le_bytes());
            }
        });
        Ok(Self::owned(buffer, rows, cols, DType::F32, false))
    }

    fn to_f32(&self, x: &MetalTensor) -> Result<Vec<f32>> {
        if x.dtype.is_quantized() {
            return self.to_f32(&self.dequantize("to_f32", x, None)?);
        }
        let width = match x.dtype {
            DType::F16 => 2,
            DType::F32 => 4,
            other => {
                return Err(Error::UnsupportedDType {
                    op: "to_f32",
                    dtype: other.name(),
                });
            }
        };
        self.sync()?;
        let storage = &x.storage;
        debug_assert!(storage.offset + x.len() * width <= storage.buffer.length());
        // SAFETY: the tensor's bytes lie inside its buffer, whose contents are host
        // memory. The GPU has finished everything that was queued, and nothing new
        // can be encoded while this borrow of the backend's output is being read.
        let bytes = unsafe {
            let start = storage.buffer.contents().as_ptr().cast::<u8>().add(storage.offset);
            std::slice::from_raw_parts(start, x.len() * width)
        };
        Ok(match x.dtype {
            DType::F16 => bytes
                .chunks_exact(2)
                .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            _ => bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        })
    }

    fn begin_step(&self) -> Result<()> {
        self.step.borrow_mut().open = true;
        Ok(())
    }

    fn end_step(&self) -> Result<()> {
        let mut step = self.step.borrow_mut();
        step.open = false;
        submit(&mut step);
        Ok(())
    }

    fn embed(&self, table: &MetalTensor, ids: &[u32]) -> Result<MetalTensor> {
        if let Some(&id) = ids.iter().find(|&&id| id as usize >= table.rows) {
            return Err(Error::OutOfRange {
                op: "embed",
                index: id as usize,
                limit: table.rows,
            });
        }
        let id_buffer = self.upload(ids.len() * 4, |dst| {
            for (out, id) in dst.chunks_exact_mut(4).zip(ids) {
                out.copy_from_slice(&id.to_le_bytes());
            }
        })?;
        let out = if table.dtype.is_quantized() {
            self.dequantize("embed", table, Some((&id_buffer, ids.len())))?
        } else {
            expect("embed", table, DType::F16)?;
            let out = self.temporary(ids.len(), table.cols)?;
            let params = [index("embed", table.cols)?];
            let buffers = [bind(table), (&*id_buffer, 0), bind(&out)];
            self.run(Kernel::Embed, &buffers, &params, [table.cols, ids.len(), 1])?;
            out
        };
        self.pool.give(id_buffer);
        Ok(out)
    }

    fn rms_norm(&self, x: &MetalTensor, weight: &MetalTensor, eps: f32) -> Result<MetalTensor> {
        expect("rms_norm", x, DType::F16)?;
        expect("rms_norm", weight, DType::F16)?;
        row_vector("rms_norm", "weight", weight, x.cols)?;
        let out = self.temporary(x.rows, x.cols)?;
        let params = [index("rms_norm", x.cols)?, eps.to_bits()];
        self.run_groups(
            Kernel::RmsNorm,
            &[bind(x), bind(weight), bind(&out)],
            &params,
            [x.rows, 1, 1],
        )?;
        Ok(out)
    }

    fn matmul(&self, x: &MetalTensor, w: &MetalTensor) -> Result<MetalTensor> {
        self.linear("matmul", x, w, None)
    }

    fn matmul_add(&self, x: &MetalTensor, w: &MetalTensor, bias: &MetalTensor) -> Result<MetalTensor> {
        row_vector("matmul_add", "bias", bias, w.rows)?;
        self.linear("matmul_add", x, w, Some(bias))
    }

    fn add(&self, a: &MetalTensor, b: &MetalTensor) -> Result<MetalTensor> {
        self.elementwise("add", Kernel::Add, a, b)
    }

    fn silu_mul(&self, gate: &MetalTensor, up: &MetalTensor) -> Result<MetalTensor> {
        self.elementwise("silu_mul", Kernel::SiluMul, gate, up)
    }

    fn rope(
        &self,
        x: &MetalTensor,
        freqs: &MetalTensor,
        layout: RopeLayout,
        n_heads: usize,
        pos: usize,
    ) -> Result<MetalTensor> {
        expect("rope", x, DType::F16)?;
        expect("rope", freqs, DType::F32)?;
        let head_dim = 2 * freqs.cols;
        if freqs.rows != 1 || n_heads == 0 || x.cols != n_heads * head_dim {
            return Err(Error::shape(
                "rope",
                format!(
                    "x is {:?}, expected {n_heads} heads of {head_dim} (freqs {:?})",
                    x.shape(),
                    freqs.shape()
                ),
            ));
        }
        let out = self.temporary(x.rows, x.cols)?;
        let params = [
            index("rope", head_dim)?,
            index("rope", n_heads)?,
            index("rope", pos + x.rows)? - x.rows as u32,
            u32::from(layout == RopeLayout::Interleaved),
        ];
        self.run(
            Kernel::Rope,
            &[bind(x), bind(freqs), bind(&out)],
            &params,
            [freqs.cols, n_heads, x.rows],
        )?;
        Ok(out)
    }

    fn kv_write(&self, cache: &mut MetalTensor, rows: &MetalTensor, pos: usize) -> Result<()> {
        expect("kv_write", rows, DType::F16)?;
        expect("kv_write", cache, DType::F16)?;
        if rows.cols != cache.cols {
            return Err(Error::shape(
                "kv_write",
                format!("rows are {:?}, cache is {:?}", rows.shape(), cache.shape()),
            ));
        }
        if pos + rows.rows > cache.rows {
            return Err(Error::OutOfRange {
                op: "kv_write",
                index: pos + rows.rows,
                limit: cache.rows,
            });
        }
        if !cache.storage.writable {
            return Err(Error::Backend(
                "kv_write: the cache has to be an allocated tensor, not a weight".into(),
            ));
        }
        let (buffer, offset) = bind(cache);
        let dst = (buffer, offset + pos * cache.cols * 2);
        self.run(Kernel::Copy, &[bind(rows), dst], &[], [rows.len(), 1, 1])
    }

    fn attention(
        &self,
        q: &MetalTensor,
        k_cache: &MetalTensor,
        v_cache: &MetalTensor,
        params: Attention,
    ) -> Result<MetalTensor> {
        let Attention {
            n_heads,
            n_kv_heads,
            pos,
        } = params;
        for tensor in [q, k_cache, v_cache] {
            expect("attention", tensor, DType::F16)?;
        }
        if n_heads == 0 || n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) || !q.cols.is_multiple_of(n_heads) {
            return Err(Error::shape(
                "attention",
                format!(
                    "{n_heads} heads over {n_kv_heads} kv heads does not fit q {:?}",
                    q.shape()
                ),
            ));
        }
        let head_dim = q.cols / n_heads;
        if k_cache.cols != n_kv_heads * head_dim || k_cache.shape() != v_cache.shape() {
            return Err(Error::shape(
                "attention",
                format!(
                    "caches are {:?} and {:?}, expected [_, {}]",
                    k_cache.shape(),
                    v_cache.shape(),
                    n_kv_heads * head_dim
                ),
            ));
        }
        let total = pos + q.rows;
        if total > k_cache.rows {
            return Err(Error::OutOfRange {
                op: "attention",
                index: total,
                limit: k_cache.rows,
            });
        }

        // One float per (row, head, position).
        let scores = self.pool.take(q.rows * n_heads * total * 4)?;
        let scores_bound: Bound<'_> = (&scores, 0);
        let out = self.temporary(q.rows, q.cols)?;
        let p = [
            index("attention", n_heads)?,
            index("attention", n_kv_heads)?,
            index("attention", head_dim)?,
            index("attention", pos)?,
            index("attention", total)?,
            (1.0 / (head_dim as f32).sqrt()).to_bits(),
        ];
        self.run(
            Kernel::AttnScores,
            &[bind(q), bind(k_cache), scores_bound],
            &p,
            [total, n_heads, q.rows],
        )?;
        self.run_groups(Kernel::AttnSoftmax, &[scores_bound], &p, [n_heads, q.rows, 1])?;
        // Splitting each sum over a SIMD group pays off for a few rows over a long
        // context; a prompt has enough rows to keep the GPU busy with a thread each.
        let out_buffers = [scores_bound, bind(v_cache), bind(&out)];
        let out_grid = [head_dim, n_heads, q.rows];
        if q.rows < TILE {
            self.run_groups(Kernel::AttnOut, &out_buffers, &p, out_grid)?;
        } else {
            self.run(Kernel::AttnOutRows, &out_buffers, &p, out_grid)?;
        }
        self.pool.give(scores);
        Ok(out)
    }

    fn row(&self, x: &MetalTensor, row: usize) -> Result<MetalTensor> {
        expect("row", x, DType::F16)?;
        if row >= x.rows {
            return Err(Error::OutOfRange {
                op: "row",
                index: row,
                limit: x.rows,
            });
        }
        let out = self.temporary(1, x.cols)?;
        let (buffer, offset) = bind(x);
        self.run(
            Kernel::Copy,
            &[(buffer, offset + row * x.cols * 2), bind(&out)],
            &[],
            [x.cols, 1, 1],
        )?;
        Ok(out)
    }
}

impl MetalBackend {
    fn linear(
        &self,
        op: &'static str,
        x: &MetalTensor,
        w: &MetalTensor,
        bias: Option<&MetalTensor>,
    ) -> Result<MetalTensor> {
        expect(op, x, DType::F16)?;
        // One row at a time, the weight is used in whatever format the file has it.
        let row_kernel = match w.dtype {
            DType::F16 => Kernel::Matmul,
            DType::Q8_0 => Kernel::MatmulQ8,
            DType::Q4_0 => Kernel::MatmulQ4,
            DType::F32 => {
                return Err(Error::UnsupportedDType {
                    op,
                    dtype: w.dtype.name(),
                });
            }
        };
        if x.cols != w.cols {
            return Err(Error::shape(
                op,
                format!("input is {:?} but the weight is {:?}", x.shape(), w.shape()),
            ));
        }
        if let Some(bias) = bias {
            expect(op, bias, DType::F16)?;
        }
        let out = self.temporary(x.rows, w.rows)?;
        let params = [
            index(op, w.cols)?,
            index(op, w.rows)?,
            u32::from(bias.is_some()),
            index(op, x.rows / TILE * TILE)?,
        ];

        // Whole blocks of eight rows go through the tiled kernel, when the weight
        // has a shape it can handle. A single row never does.
        let tiles = self.context.pipeline(Kernel::MatmulTiles);
        let tiled = if w.cols.is_multiple_of(STAGE) && w.rows.is_multiple_of(TILE) && tiles.fits(STAGE_THREADS) {
            x.rows / TILE * TILE
        } else {
            0
        };
        if tiled > 0 {
            // The tiled kernel wants f16. Decoding a quantized weight for it costs
            // one pass over the weight, which a prompt's worth of rows pays back
            // many times; the decoded copy is a pooled temporary.
            let decoded;
            let weight = if w.dtype.is_quantized() {
                decoded = self.dequantize(op, w, None)?;
                &decoded
            } else {
                w
            };
            let groups = [w.rows.div_ceil(STAGE), tiled.div_ceil(STAGE), 1];
            let buffers = [bind(x), bind(weight), bind(&out)];
            self.encode(Kernel::MatmulTiles, &buffers, &params, groups, Some(STAGE_THREADS))?;
            if let Some(bias) = bias {
                self.run(Kernel::AddBias, &[bind(bias), bind(&out)], &params, [w.rows, tiled, 1])?;
            }
        }
        if tiled < x.rows {
            let (x_buffer, x_offset) = bind(x);
            let (out_buffer, out_offset) = bind(&out);
            let x_rest = (x_buffer, x_offset + tiled * x.cols * 2);
            let out_rest = (out_buffer, out_offset + tiled * w.rows * 2);
            // Every slot the kernel declares needs a buffer, used or not.
            let bias = bind(bias.unwrap_or(x));
            let groups = [w.rows.div_ceil(MATMUL_ROWS), x.rows - tiled, 1];
            self.run_groups(row_kernel, &[x_rest, bind(w), bias, out_rest], &params, groups)?;
        }
        Ok(out)
    }

    /// Decodes a quantized weight into a temporary f16 tensor: the rows that `ids`
    /// (a buffer of row indices and how many) name, or all of them.
    fn dequantize(&self, op: &'static str, w: &MetalTensor, ids: Option<(&Buffer, usize)>) -> Result<MetalTensor> {
        let kernel = match w.dtype {
            DType::Q8_0 => Kernel::DequantQ8,
            DType::Q4_0 => Kernel::DequantQ4,
            other => {
                return Err(Error::UnsupportedDType {
                    op,
                    dtype: other.name(),
                });
            }
        };
        let blocks = w.cols / 32;
        let rows = ids.map_or(w.rows, |(_, count)| count);
        let out = self.temporary(rows, w.cols)?;
        let params = [index(op, blocks)?, u32::from(ids.is_some())];
        // Without ids the slot still needs a buffer; the kernel does not read it.
        let id_buffer = ids.map_or(bind(w), |(buffer, _)| (&**buffer, 0));
        self.run(kernel, &[bind(w), id_buffer, bind(&out)], &params, [blocks, rows, 1])?;
        Ok(out)
    }

    fn elementwise(&self, op: &'static str, kernel: Kernel, a: &MetalTensor, b: &MetalTensor) -> Result<MetalTensor> {
        expect(op, a, DType::F16)?;
        expect(op, b, DType::F16)?;
        same_shape(op, a, b)?;
        let out = self.temporary(a.rows, a.cols)?;
        self.run(kernel, &[bind(a), bind(b), bind(&out)], &[], [a.len(), 1, 1])?;
        Ok(out)
    }
}
