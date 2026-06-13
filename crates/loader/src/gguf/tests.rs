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
    assert!(gguf.tensors.is_empty());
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

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Encodes one tensor info by hand, for the cases the builder would refuse to produce.
fn with_tensor_info(name: &str, dims: &[u64], dtype: u32, offset: u64) -> Vec<u8> {
    let mut bytes = header(b"GGUF", 3, 1, 0);
    bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
    bytes.extend_from_slice(name.as_bytes());
    bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for dim in dims {
        bytes.extend_from_slice(&dim.to_le_bytes());
    }
    bytes.extend_from_slice(&dtype.to_le_bytes());
    bytes.extend_from_slice(&offset.to_le_bytes());
    bytes
}

#[test]
fn reads_tensor_infos() {
    let bytes = GgufBuilder::new()
        .kv("general.architecture", Value::String("llama".to_owned()))
        .tensor("token_embd.weight", &[4, 3], GgmlType::F32, f32_bytes(&[0.5; 12]))
        .tensor("blk.0.attn_q.weight", &[32, 2], GgmlType::Q4_0, vec![0; 36])
        .tensor("output_norm.weight", &[4], GgmlType::F16, vec![0; 8])
        .build();
    let gguf = Gguf::parse(&bytes).unwrap();

    assert_eq!(gguf.tensors.len(), 3);
    assert_eq!(gguf.alignment, 32);
    assert_eq!(gguf.data_offset % 32, 0);

    let embd = gguf.tensor("token_embd.weight").unwrap();
    assert_eq!(
        (embd.dims.as_slice(), embd.dtype, embd.offset),
        ([4, 3].as_slice(), GgmlType::F32, 0)
    );
    assert_eq!((embd.n_elements, embd.n_bytes), (12, Some(48)));

    // 48 bytes of f32 round up to 64, then two Q4_0 blocks of 18 bytes round up to 64 more.
    let attn = gguf.tensor("blk.0.attn_q.weight").unwrap();
    assert_eq!((attn.offset, attn.n_elements, attn.n_bytes), (64, 64, Some(36)));
    assert_eq!(gguf.tensor("output_norm.weight").unwrap().offset, 128);
    assert!(gguf.tensor("nope").is_none());
}

#[test]
fn honours_a_custom_alignment() {
    let bytes = GgufBuilder::new()
        .alignment(8)
        .tensor("a", &[1], GgmlType::F32, f32_bytes(&[1.0]))
        .tensor("b", &[1], GgmlType::F32, f32_bytes(&[2.0]))
        .build();
    let gguf = Gguf::parse(&bytes).unwrap();
    assert_eq!(gguf.alignment, 8);
    assert_eq!(gguf.tensor("b").unwrap().offset, 8);
}

#[test]
fn rejects_bad_alignments() {
    for value in [
        Value::U32(0),
        Value::U32(24),
        Value::String("32".to_owned()),
        Value::U64(1 << 40),
    ] {
        let bytes = GgufBuilder::new().kv("general.alignment", value).build();
        assert!(matches!(Gguf::parse(&bytes), Err(GgufError::BadAlignment(_))));
    }
}

#[test]
fn keeps_unknown_tensor_types_inspectable() {
    // Q4_K: known layout, not runnable. 99: nothing known about it.
    let bytes = GgufBuilder::new()
        .tensor("k", &[256], GgmlType::Other(12), vec![0; 144])
        .tensor("x", &[5], GgmlType::Other(99), vec![0; 5])
        .build();
    let gguf = Gguf::parse(&bytes).unwrap();
    let k = gguf.tensor("k").unwrap();
    assert_eq!(
        (k.dtype.name().as_str(), k.dtype.is_supported(), k.n_bytes),
        ("Q4_K", false, Some(144))
    );
    let x = gguf.tensor("x").unwrap();
    assert_eq!((x.dtype.name().as_str(), x.n_bytes), ("unknown(99)", None));
}

#[test]
fn rejects_too_many_dimensions() {
    let bytes = with_tensor_info("t", &[1, 1, 1, 1, 1], 0, 0);
    assert!(matches!(
        Gguf::parse(&bytes),
        Err(GgufError::TooManyDims { n_dims: 5, .. })
    ));
    // The count is checked before the dims are read, so a huge one cannot allocate.
    let mut bytes = header(b"GGUF", 3, 1, 0);
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&u32::MAX.to_le_bytes());
    bytes.extend_from_slice(&[0; 32]);
    assert!(matches!(Gguf::parse(&bytes), Err(GgufError::TooManyDims { .. })));
}

#[test]
fn rejects_shapes_that_overflow() {
    let bytes = with_tensor_info("t", &[1 << 40, 1 << 40], 0, 0);
    assert!(matches!(Gguf::parse(&bytes), Err(GgufError::ShapeOverflow { .. })));
    // Element count fits in a u64, byte count does not.
    let bytes = with_tensor_info("t", &[1 << 62], 0, 0);
    assert!(matches!(Gguf::parse(&bytes), Err(GgufError::ShapeOverflow { .. })));
}

#[test]
fn rejects_quantized_rows_that_are_not_whole_blocks() {
    let bytes = with_tensor_info("t", &[48, 2], 2, 0);
    assert!(matches!(
        Gguf::parse(&bytes),
        Err(GgufError::BadBlockShape { block: 32, row: 48, .. })
    ));
}

#[test]
fn rejects_duplicate_tensor_names() {
    let bytes = GgufBuilder::new()
        .tensor("t", &[1], GgmlType::F32, f32_bytes(&[1.0]))
        .tensor("t", &[1], GgmlType::F32, f32_bytes(&[2.0]))
        .build();
    assert!(matches!(Gguf::parse(&bytes), Err(GgufError::DuplicateTensor(name)) if name == "t"));
}

#[test]
fn rejects_tensor_counts_larger_than_the_file() {
    let bytes = header(b"GGUF", 3, u64::MAX / 2, 0);
    assert!(matches!(
        Gguf::parse(&bytes),
        Err(GgufError::CountTooLarge { what: "tensor", .. })
    ));
}

#[test]
fn rejects_misaligned_tensor_offsets() {
    let mut bytes = with_tensor_info("t", &[1], 0, 4);
    bytes.resize(256, 0);
    assert!(matches!(
        Gguf::parse(&bytes),
        Err(GgufError::MisalignedTensor {
            offset: 4,
            alignment: 32,
            ..
        })
    ));
}

#[test]
fn rejects_tensors_past_the_end_of_the_file() {
    // Offset beyond the data section.
    let mut bytes = with_tensor_info("t", &[1], 0, 1 << 20);
    bytes.resize(256, 0);
    assert!(matches!(Gguf::parse(&bytes), Err(GgufError::TensorOutOfBounds { .. })));
    // Offset fine, data too long.
    let mut bytes = with_tensor_info("t", &[1000], 0, 0);
    bytes.resize(256, 0);
    assert!(matches!(
        Gguf::parse(&bytes),
        Err(GgufError::TensorOutOfBounds { size: 4000, .. })
    ));
    // offset + size overflows.
    let mut bytes = with_tensor_info("t", &[8], 0, u64::MAX - 31);
    bytes.resize(256, 0);
    assert!(matches!(Gguf::parse(&bytes), Err(GgufError::TensorOutOfBounds { .. })));
}

#[test]
fn every_truncation_of_a_valid_file_is_an_error() {
    let bytes = GgufBuilder::new()
        .kv("general.name", Value::String("tiny".to_owned()))
        .kv("tokenizer.ggml.tokens", strings(&["a", "b", "c"]))
        .tensor("a", &[4, 3], GgmlType::F32, f32_bytes(&[1.0; 12]))
        .tensor("b", &[32], GgmlType::Q8_0, vec![7; 34])
        .build();
    let gguf = Gguf::parse(&bytes).unwrap();
    // The builder pads after the last tensor; those bytes are not needed.
    let last = gguf.tensor("b").unwrap();
    let needed = (gguf.data_offset + last.offset + last.n_bytes.unwrap()) as usize;

    for len in 0..needed {
        assert!(Gguf::parse(&bytes[..len]).is_err(), "prefix of {len} bytes parsed");
    }
    assert!(Gguf::parse(&bytes[..needed]).is_ok());
}
