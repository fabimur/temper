use super::*;

fn header(magic: &[u8; 4], version: u32, tensors: u64, kvs: u64) -> Vec<u8> {
    let mut bytes = magic.to_vec();
    bytes.extend_from_slice(&version.to_le_bytes());
    bytes.extend_from_slice(&tensors.to_le_bytes());
    bytes.extend_from_slice(&kvs.to_le_bytes());
    bytes
}

#[test]
fn parses_an_empty_v3_file() {
    let gguf = Gguf::parse(&header(b"GGUF", 3, 0, 0)).unwrap();
    assert_eq!(gguf.version, 3);
    assert!(gguf.metadata.is_empty());
}

#[test]
fn rejects_bad_magic() {
    assert!(matches!(
        Gguf::parse(&header(b"GGML", 3, 0, 0)),
        Err(GgufError::BadMagic(_))
    ));
}

#[test]
fn rejects_unknown_versions() {
    assert!(matches!(
        Gguf::parse(&header(b"GGUF", 1, 0, 0)),
        Err(GgufError::UnsupportedVersion(1))
    ));
    assert!(matches!(
        Gguf::parse(&header(b"GGUF", 4, 0, 0)),
        Err(GgufError::UnsupportedVersion(4))
    ));
}

#[test]
fn rejects_truncated_header() {
    let bytes = header(b"GGUF", 3, 0, 0);
    for len in 0..bytes.len() {
        assert!(matches!(
            Gguf::parse(&bytes[..len]),
            Err(GgufError::UnexpectedEof { .. })
        ));
    }
}

/// One key-value pair with a raw, already encoded value.
fn with_kv(key: &str, ty: u32, value: &[u8]) -> Vec<u8> {
    let mut bytes = header(b"GGUF", 3, 0, 1);
    bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
    bytes.extend_from_slice(key.as_bytes());
    bytes.extend_from_slice(&ty.to_le_bytes());
    bytes.extend_from_slice(value);
    bytes
}

#[test]
fn reads_scalar_values() {
    let gguf = Gguf::parse(&with_kv("general.file_type", 4, &7u32.to_le_bytes())).unwrap();
    assert_eq!(gguf.metadata.get("general.file_type"), Some(&Value::U32(7)));
    assert_eq!(gguf.metadata.get("general.file_type").unwrap().as_u64(), Some(7));
    assert_eq!(gguf.metadata.get("missing"), None);
}

#[test]
fn rejects_bools_other_than_zero_and_one() {
    assert!(matches!(
        Gguf::parse(&with_kv("k", 7, &[2])),
        Err(GgufError::InvalidBool { value: 2, .. })
    ));
}

#[test]
fn rejects_unknown_value_types() {
    assert!(matches!(
        Gguf::parse(&with_kv("k", 13, &[0; 8])),
        Err(GgufError::UnknownValueType { ty: 13, .. })
    ));
}

#[test]
fn rejects_array_counts_larger_than_the_file() {
    // u32 array claiming 2^60 elements.
    let mut value = 4u32.to_le_bytes().to_vec();
    value.extend_from_slice(&(1u64 << 60).to_le_bytes());
    assert!(matches!(
        Gguf::parse(&with_kv("k", 9, &value)),
        Err(GgufError::CountTooLarge {
            what: "array element",
            ..
        })
    ));
}

#[test]
fn rejects_metadata_counts_larger_than_the_file() {
    let bytes = header(b"GGUF", 3, 0, u64::MAX);
    assert!(matches!(
        Gguf::parse(&bytes),
        Err(GgufError::CountTooLarge { what: "metadata", .. })
    ));
}

#[test]
fn rejects_deeply_nested_arrays() {
    // array of array of array ... each with one element.
    let mut value = Vec::new();
    for _ in 0..16 {
        value.extend_from_slice(&9u32.to_le_bytes());
        value.extend_from_slice(&1u64.to_le_bytes());
    }
    value.extend_from_slice(&[0; 64]);
    assert!(matches!(
        Gguf::parse(&with_kv("k", 9, &value)),
        Err(GgufError::NestingTooDeep { .. })
    ));
}

fn strings(items: &[&str]) -> Value {
    Value::Array(Array {
        elem_type: ValueType::String,
        items: items.iter().map(|s| Value::String((*s).to_owned())).collect(),
    })
}

#[test]
fn round_trips_every_value_type() {
    let values = [
        ("a.u8", Value::U8(200)),
        ("a.i8", Value::I8(-3)),
        ("a.u16", Value::U16(65_000)),
        ("a.i16", Value::I16(-300)),
        ("a.u32", Value::U32(4_000_000_000)),
        ("a.i32", Value::I32(-70_000)),
        ("a.f32", Value::F32(1e-5)),
        ("a.bool", Value::Bool(true)),
        ("a.str", Value::String("héllo".to_owned())),
        ("a.u64", Value::U64(u64::MAX)),
        ("a.i64", Value::I64(i64::MIN)),
        ("a.f64", Value::F64(10_000.0)),
        ("a.tokens", strings(&["<s>", "</s>", "▁the"])),
        (
            "a.empty",
            Value::Array(Array {
                elem_type: ValueType::I32,
                items: Vec::new(),
            }),
        ),
    ];
    let mut builder = GgufBuilder::new();
    for (key, value) in &values {
        builder = builder.kv(key, value.clone());
    }
    let gguf = Gguf::parse(&builder.build()).unwrap();

    assert_eq!(gguf.metadata.len(), values.len());
    for (key, value) in &values {
        assert_eq!(gguf.metadata.get(key), Some(value), "{key}");
    }
    // File order is kept.
    let keys: Vec<&str> = gguf.metadata.iter().map(|(k, _)| k).collect();
    assert_eq!(keys, values.iter().map(|(k, _)| *k).collect::<Vec<_>>());
}

#[test]
fn rejects_duplicate_keys() {
    let bytes = GgufBuilder::new().kv("k", Value::U8(1)).kv("k", Value::U8(2)).build();
    assert!(matches!(Gguf::parse(&bytes), Err(GgufError::DuplicateKey(key)) if key == "k"));
}

#[test]
fn accepts_v2_files() {
    let bytes = GgufBuilder::new().version(2).kv("k", Value::U8(1)).build();
    assert_eq!(Gguf::parse(&bytes).unwrap().version, 2);
}

#[test]
fn integer_accessor_ignores_the_stored_width() {
    assert_eq!(Value::U8(7).as_u64(), Some(7));
    assert_eq!(Value::I64(7).as_u64(), Some(7));
    assert_eq!(Value::I32(-1).as_u64(), None);
    assert_eq!(Value::F32(7.0).as_u64(), None);
}
