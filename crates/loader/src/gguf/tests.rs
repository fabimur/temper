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
