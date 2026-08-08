//! Reusable device buffers.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};
use temper_core::{Error, Result};

use crate::device::{Buffer, Device};

const MIB: usize = 1024 * 1024;

/// Hands out device buffers and takes them back when a tensor is dropped.
///
/// A forward pass creates a few hundred temporaries, and the same sizes come back on
/// every step. After the first steps every request is served from the free lists and
/// nothing is allocated any more.
pub(crate) struct Pool {
    device: Device,
    /// Free buffers by length.
    free: RefCell<HashMap<usize, Vec<Buffer>>>,
    created: Cell<usize>,
}

/// Sizes are rounded up so that nearby sizes share buffers: to a power of two when
/// small, to a whole MiB above that.
fn size_class(bytes: usize) -> usize {
    if bytes <= MIB {
        bytes.max(4096).next_power_of_two()
    } else {
        bytes.next_multiple_of(MIB)
    }
}

impl Pool {
    pub fn new(device: Device) -> Self {
        Self {
            device,
            free: RefCell::default(),
            created: Cell::new(0),
        }
    }

    /// A buffer of at least `bytes` bytes with unspecified contents.
    pub fn take(&self, bytes: usize) -> Result<Buffer> {
        let class = size_class(bytes);
        if let Some(buffer) = self.free.borrow_mut().get_mut(&class).and_then(Vec::pop) {
            return Ok(buffer);
        }
        self.fresh(class)
    }

    /// A new zeroed buffer that is not meant to come back to the pool.
    pub fn fresh(&self, bytes: usize) -> Result<Buffer> {
        self.created.set(self.created.get() + 1);
        self.device
            .newBufferWithLength_options(bytes.max(1), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::Backend(format!("could not allocate a {bytes} byte Metal buffer")))
    }

    pub fn give(&self, buffer: Buffer) {
        self.free.borrow_mut().entry(buffer.length()).or_default().push(buffer);
    }

    /// How many buffers have been allocated so far.
    pub fn created(&self) -> usize {
        self.created.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_classes() {
        assert_eq!(size_class(0), 4096);
        assert_eq!(size_class(4097), 8192);
        assert_eq!(size_class(MIB), MIB);
        assert_eq!(size_class(MIB + 1), 2 * MIB);
        assert_eq!(size_class(5 * MIB), 5 * MIB);
    }

    #[test]
    fn buffers_come_back() {
        let Some(device) = objc2_metal::MTLCreateSystemDefaultDevice() else {
            eprintln!("no Metal device, skipping");
            return;
        };
        let pool = Pool::new(device);
        let a = pool.take(5000).unwrap();
        assert_eq!(a.length(), 8192);
        pool.give(a);
        let b = pool.take(8000).unwrap();
        let c = pool.take(8000).unwrap();
        assert_eq!(pool.created(), 2);
        pool.give(b);
        pool.give(c);
        for _ in 0..10 {
            let again = pool.take(6000).unwrap();
            pool.give(again);
        }
        assert_eq!(pool.created(), 2);
    }
}
