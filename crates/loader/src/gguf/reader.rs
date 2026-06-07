//! Cursor over a byte slice where every read is checked against the remaining length.
//!
//! GGUF files are untrusted input: lengths and counts come straight from the file, so
//! nothing here indexes or allocates before checking that the bytes actually exist.

use super::error::{GgufError, Result};

pub(crate) struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

macro_rules! read_le {
    ($($name:ident: $ty:ty),* $(,)?) => {
        $(
            pub fn $name(&mut self) -> Result<$ty> {
                Ok(<$ty>::from_le_bytes(self.array()?))
            }
        )*
    };
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    /// Next `n` bytes. `n` is a u64 because that is how lengths are stored in the file;
    /// it is compared against what is left before being narrowed.
    pub fn bytes(&mut self, n: u64) -> Result<&'a [u8]> {
        let available = self.remaining();
        if n > available as u64 {
            return Err(GgufError::UnexpectedEof {
                offset: self.pos,
                needed: n,
                available,
            });
        }
        let n = n as usize;
        let out = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    pub fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let bytes = self.bytes(N as u64)?;
        let mut out = [0u8; N];
        out.copy_from_slice(bytes);
        Ok(out)
    }

    read_le! {
        u8: u8, i8: i8, u16: u16, i16: i16, u32: u32, i32: i32,
        u64: u64, i64: i64, f32: f32, f64: f64,
    }

    /// Length-prefixed string that must be valid UTF-8 (keys and tensor names).
    pub fn string(&mut self) -> Result<String> {
        let offset = self.pos;
        let len = self.u64()?;
        let bytes = self.bytes(len)?;
        match std::str::from_utf8(bytes) {
            Ok(s) => Ok(s.to_owned()),
            Err(_) => Err(GgufError::InvalidUtf8 { offset }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_little_endian_numbers() {
        let mut r = Reader::new(&[0x01, 0x02, 0x03, 0x04, 0xff]);
        assert_eq!(r.u32().unwrap(), 0x0403_0201);
        assert_eq!(r.i8().unwrap(), -1);
        assert_eq!(r.remaining(), 0);
    }

    #[test]
    fn eof_reports_offset_and_does_not_advance() {
        let mut r = Reader::new(&[1, 2, 3]);
        r.u8().unwrap();
        let err = r.u32().unwrap_err();
        assert!(matches!(
            err,
            GgufError::UnexpectedEof {
                offset: 1,
                needed: 4,
                available: 2
            }
        ));
        assert_eq!(r.position(), 1);
    }

    #[test]
    fn string_length_is_checked_before_slicing() {
        // Claims a string of u64::MAX bytes.
        let mut bytes = u64::MAX.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"abc");
        let mut r = Reader::new(&bytes);
        assert!(matches!(r.string(), Err(GgufError::UnexpectedEof { .. })));
    }

    #[test]
    fn string_rejects_invalid_utf8() {
        let mut bytes = 2u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(&[0xc3, 0x28]);
        let mut r = Reader::new(&bytes);
        assert!(matches!(r.string(), Err(GgufError::InvalidUtf8 { offset: 0 })));
    }
}
