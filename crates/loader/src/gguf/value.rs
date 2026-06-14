//! Metadata values: the typed key-value section of a GGUF file.

use std::collections::HashMap;
use std::fmt;

use super::error::{GgufError, Result};
use super::reader::Reader;

/// Arrays can contain arrays; real files never nest, so a small limit is enough to
/// keep a hostile file from recursing until the stack overflows.
const MAX_ARRAY_DEPTH: u32 = 4;

/// Smallest possible encoding of one key-value pair: empty key (8), type (4), one byte.
pub(crate) const MIN_KV_SIZE: u64 = 13;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    String,
    Array,
    U64,
    I64,
    F64,
}

impl ValueType {
    fn read(r: &mut Reader) -> Result<Self> {
        let offset = r.position();
        let ty = r.u32()?;
        Ok(match ty {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::U16,
            3 => Self::I16,
            4 => Self::U32,
            5 => Self::I32,
            6 => Self::F32,
            7 => Self::Bool,
            8 => Self::String,
            9 => Self::Array,
            10 => Self::U64,
            11 => Self::I64,
            12 => Self::F64,
            _ => return Err(GgufError::UnknownValueType { ty, offset }),
        })
    }

    /// The id used on disk.
    pub fn code(self) -> u32 {
        match self {
            Self::U8 => 0,
            Self::I8 => 1,
            Self::U16 => 2,
            Self::I16 => 3,
            Self::U32 => 4,
            Self::I32 => 5,
            Self::F32 => 6,
            Self::Bool => 7,
            Self::String => 8,
            Self::Array => 9,
            Self::U64 => 10,
            Self::I64 => 11,
            Self::F64 => 12,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::I8 => "i8",
            Self::U16 => "u16",
            Self::I16 => "i16",
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::F32 => "f32",
            Self::Bool => "bool",
            Self::String => "str",
            Self::Array => "arr",
            Self::U64 => "u64",
            Self::I64 => "i64",
            Self::F64 => "f64",
        }
    }

    /// Fewest bytes one value of this type can take on disk. Used to reject array
    /// counts that cannot possibly fit in what is left of the file.
    fn min_size(self) -> u64 {
        match self {
            Self::U8 | Self::I8 | Self::Bool => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 | Self::String => 8,
            Self::Array => 12,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Array),
    U64(u64),
    I64(i64),
    F64(f64),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Array {
    pub elem_type: ValueType,
    pub items: Vec<Value>,
}

impl Value {
    fn read(r: &mut Reader, ty: ValueType, depth: u32) -> Result<Self> {
        Ok(match ty {
            ValueType::U8 => Self::U8(r.u8()?),
            ValueType::I8 => Self::I8(r.i8()?),
            ValueType::U16 => Self::U16(r.u16()?),
            ValueType::I16 => Self::I16(r.i16()?),
            ValueType::U32 => Self::U32(r.u32()?),
            ValueType::I32 => Self::I32(r.i32()?),
            ValueType::F32 => Self::F32(r.f32()?),
            ValueType::U64 => Self::U64(r.u64()?),
            ValueType::I64 => Self::I64(r.i64()?),
            ValueType::F64 => Self::F64(r.f64()?),
            ValueType::Bool => {
                let offset = r.position();
                match r.u8()? {
                    0 => Self::Bool(false),
                    1 => Self::Bool(true),
                    value => return Err(GgufError::InvalidBool { value, offset }),
                }
            }
            ValueType::String => Self::String(r.string()?),
            ValueType::Array => {
                let offset = r.position();
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(GgufError::NestingTooDeep { offset });
                }
                let elem_type = ValueType::read(r)?;
                let count = r.u64()?;
                if count.saturating_mul(elem_type.min_size()) > r.remaining() as u64 {
                    return Err(GgufError::CountTooLarge {
                        what: "array element",
                        count,
                        available: r.remaining(),
                    });
                }
                let mut items = Vec::with_capacity(count.min(1 << 16) as usize);
                for _ in 0..count {
                    items.push(Self::read(r, elem_type, depth + 1)?);
                }
                Self::Array(Array { elem_type, items })
            }
        })
    }

    pub fn value_type(&self) -> ValueType {
        match self {
            Self::U8(_) => ValueType::U8,
            Self::I8(_) => ValueType::I8,
            Self::U16(_) => ValueType::U16,
            Self::I16(_) => ValueType::I16,
            Self::U32(_) => ValueType::U32,
            Self::I32(_) => ValueType::I32,
            Self::F32(_) => ValueType::F32,
            Self::Bool(_) => ValueType::Bool,
            Self::String(_) => ValueType::String,
            Self::Array(_) => ValueType::Array,
            Self::U64(_) => ValueType::U64,
            Self::I64(_) => ValueType::I64,
            Self::F64(_) => ValueType::F64,
        }
    }

    /// Any integer that fits in a u64. Writers are not consistent about which integer
    /// width they pick for a key, so callers should not care either.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v.into()),
            Self::U16(v) => Some(v.into()),
            Self::U32(v) => Some(v.into()),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(a) => Some(&a.items),
            _ => None,
        }
    }
}

/// Key-value pairs in file order, with lookup by key.
#[derive(Debug, Default)]
pub struct Metadata {
    entries: Vec<(String, Value)>,
    index: HashMap<String, usize>,
}

impl Metadata {
    pub(crate) fn read(r: &mut Reader, count: u64) -> Result<Self> {
        if count.saturating_mul(MIN_KV_SIZE) > r.remaining() as u64 {
            return Err(GgufError::CountTooLarge {
                what: "metadata",
                count,
                available: r.remaining(),
            });
        }
        let mut metadata = Self::default();
        for _ in 0..count {
            let key = r.string()?;
            let ty = ValueType::read(r)?;
            let value = Value::read(r, ty, 0)?;
            if metadata.index.insert(key.clone(), metadata.entries.len()).is_some() {
                return Err(GgufError::DuplicateKey(key));
            }
            metadata.entries.push((key, value));
        }
        Ok(metadata)
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.index.get(key).map(|&i| &self.entries[i].1)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }
}

/// How many array items and string characters `Display` prints before eliding the rest.
const DISPLAY_ITEMS: usize = 6;
const DISPLAY_CHARS: usize = 96;

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::U8(v) => write!(f, "{v}"),
            Self::I8(v) => write!(f, "{v}"),
            Self::U16(v) => write!(f, "{v}"),
            Self::I16(v) => write!(f, "{v}"),
            Self::U32(v) => write!(f, "{v}"),
            Self::I32(v) => write!(f, "{v}"),
            Self::F32(v) => write!(f, "{v}"),
            Self::Bool(v) => write!(f, "{v}"),
            Self::U64(v) => write!(f, "{v}"),
            Self::I64(v) => write!(f, "{v}"),
            Self::F64(v) => write!(f, "{v}"),
            Self::String(s) => {
                if s.chars().count() <= DISPLAY_CHARS {
                    write!(f, "{s:?}")
                } else {
                    let head: String = s.chars().take(DISPLAY_CHARS).collect();
                    write!(f, "{head:?}... ({} bytes)", s.len())
                }
            }
            Self::Array(a) => {
                write!(f, "[")?;
                for (i, item) in a.items.iter().take(DISPLAY_ITEMS).enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{item}")?;
                }
                if a.items.len() > DISPLAY_ITEMS {
                    write!(f, ", ... ({} items)", a.items.len())?;
                }
                write!(f, "]")
            }
        }
    }
}
