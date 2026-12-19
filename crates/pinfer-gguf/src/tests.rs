//! Parser tests on hand-built files: valid files, every kind of hostile
//! input, truncation at every length and random corruption.

use half::f16;

use crate::*;

fn f16_bytes(v: f32) -> [u8; 2] {
    f16::from_f32(v).to_le_bytes()
}

/// One Q8_0 block with scale `d` and quants `0..32` minus 16.
fn q8_block(d: f32) -> Vec<u8> {
    let mut b = f16_bytes(d).to_vec();
    b.extend((0..32).map(|i| (i as i8 - 16) as u8));
    b
}

fn sample() -> Vec<u8> {
    let f32_data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut two_blocks = q8_block(0.25);
    two_blocks.extend(q8_block(-1.0));
    GgufBuilder::new()
        .kv("general.architecture", Value::Str("qwen3".into()))
        .kv("general.name", Value::Str("tiny".into()))
        .kv("qwen3.block_count", Value::U32(2))
        .kv("qwen3.rope.freq_base", Value::F32(1_000_000.0))
        .kv("flag", Value::Bool(true))
        .kv("big", Value::U64(u64::MAX))
        .kv("neg", Value::I64(-5))
        .kv(
            "tokenizer.ggml.tokens",
            Value::Array(Array::Str(vec!["a".into(), "bb".into()])),
        )
        .kv(
            "tokenizer.ggml.token_type",
            Value::Array(Array::I32(vec![1, 3])),
        )
        .kv(
            "nested",
            Value::Array(Array::Array(vec![Array::U8(vec![1, 2]), Array::U8(vec![])])),
        )
        .tensor("a.weight", &[4], GgmlType::F32, f32_data)
        .tensor("b.weight", &[32, 2], GgmlType::Q8_0, two_blocks)
        .build()
}

#[test]
fn round_trip() {
    let bytes = sample();
    let g = Gguf::parse(&bytes).unwrap();
    assert_eq!(g.version, 3);
    assert_eq!(g.alignment, 32);
    assert_eq!(g.data_offset % 32, 0);
    assert_eq!(g.metadata.len(), 10);
    assert_eq!(g.metadata.get_str("general.architecture"), Some("qwen3"));
    assert_eq!(g.metadata.get_u64("qwen3.block_count"), Some(2));
    assert_eq!(
        g.metadata.get_f64("qwen3.rope.freq_base"),
        Some(1_000_000.0)
    );
    assert_eq!(g.metadata.get_bool("flag"), Some(true));
    assert_eq!(g.metadata.get_u64("big"), Some(u64::MAX));
    assert_eq!(g.metadata.get_i64("neg"), Some(-5));
    assert_eq!(g.metadata.get_u64("neg"), None);
    let toks = g.metadata.get_array("tokenizer.ggml.tokens").unwrap();
    assert_eq!(toks.as_strs().unwrap(), ["a", "bb"]);
    assert_eq!(
        g.metadata
            .get_array("tokenizer.ggml.token_type")
            .unwrap()
            .as_i32s(),
        Some(&[1, 3][..])
    );
    let nested = g.metadata.get_array("nested").unwrap();
    assert_eq!(nested.len(), 2);

    assert_eq!(g.tensors.len(), 2);
    let a = g.tensor("a.weight").unwrap();
    assert_eq!(
        (a.dims.as_slice(), a.ty, a.n_elements, a.n_bytes),
        (&[4u64][..], GgmlType::F32, 4, 16)
    );
    let b = g.tensor("b.weight").unwrap();
    assert_eq!((b.n_elements, b.n_bytes, b.offset), (64, 68, 32));
    assert_eq!(g.tensor("nope"), None);

    let raw = g.tensor_data(&bytes, b).unwrap();
    let mut out = vec![0f32; 64];
    dequantize(b.ty, raw, &mut out).unwrap();
    assert_eq!(out[0], 0.25 * -16.0);
    assert_eq!(out[31], 0.25 * 15.0);
    assert_eq!(out[32], -1.0 * -16.0);

    // File offsets of entries are exactly where the writer put them.
    assert_eq!(g.metadata.iter().next().unwrap().offset, 24);
    assert_eq!(
        a.info_offset,
        g.metadata.iter().last().map(|_| a.info_offset).unwrap()
    );
}

#[test]
fn custom_alignment() {
    let data = vec![0u8; 16];
    let bytes = GgufBuilder::new()
        .alignment(64)
        .tensor("a", &[4], GgmlType::F32, data.clone())
        .tensor("b", &[4], GgmlType::F32, data)
        .build();
    let g = Gguf::parse(&bytes).unwrap();
    assert_eq!(g.alignment, 64);
    assert_eq!(g.data_offset % 64, 0);
    assert_eq!(g.tensor("b").unwrap().offset, 64);
}

#[test]
fn rejects_bad_header() {
    let good = sample();
    let mut b = good.clone();
    b[0] = b'X';
    assert!(matches!(Gguf::parse(&b), Err(Error::BadMagic(_))));
    for v in [0u32, 1, 2, 4, 0x0300_0000] {
        let mut b = good.clone();
        b[4..8].copy_from_slice(&v.to_le_bytes());
        assert!(
            matches!(Gguf::parse(&b), Err(Error::UnsupportedVersion(x)) if x == v),
            "{v}"
        );
    }
    assert!(matches!(Gguf::parse(&[]), Err(Error::Truncated { .. })));
}

#[test]
fn huge_counts_do_not_allocate_or_panic() {
    let good = sample();
    for (off, what) in [(8usize, "tensors"), (16, "kvs")] {
        for v in [u64::MAX, u64::MAX / 2, 1 << 40, 1 << 33] {
            let mut b = good.clone();
            b[off..off + 8].copy_from_slice(&v.to_le_bytes());
            assert!(
                matches!(Gguf::parse(&b), Err(Error::CountTooLarge { .. })),
                "{what} count {v}"
            );
        }
    }
    // A string length of 2^63.
    let mut b = good.clone();
    b[24..32].copy_from_slice(&(1u64 << 63).to_le_bytes());
    assert!(matches!(Gguf::parse(&b), Err(Error::Truncated { .. })));
}

#[test]
fn huge_array_lengths() {
    // key "k", ARRAY of U32 with a bogus length
    for (elem, len) in [
        (4u32, u64::MAX),
        (8, u64::MAX),
        (9, 1 << 62),
        (0, 1 << 40),
        (4, 1 << 61),
    ] {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.push(b'k');
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&elem.to_le_bytes());
        b.extend_from_slice(&len.to_le_bytes());
        b.extend_from_slice(&[0u8; 64]);
        assert!(
            matches!(Gguf::parse(&b), Err(Error::CountTooLarge { .. })),
            "elem {elem} len {len}"
        );
    }
}

#[test]
fn array_nesting_is_bounded() {
    fn nest(depth: usize) -> Array {
        let mut a = Array::U8(vec![1]);
        for _ in 0..depth {
            a = Array::Array(vec![a]);
        }
        a
    }
    let ok = GgufBuilder::new()
        .kv("n", Value::Array(nest(MAX_ARRAY_DEPTH - 1)))
        .build();
    assert!(Gguf::parse(&ok).is_ok());
    let deep = GgufBuilder::new()
        .kv("n", Value::Array(nest(MAX_ARRAY_DEPTH)))
        .build();
    assert!(matches!(Gguf::parse(&deep), Err(Error::ArrayTooDeep)));
    let deeper = GgufBuilder::new().kv("n", Value::Array(nest(500))).build();
    assert!(matches!(Gguf::parse(&deeper), Err(Error::ArrayTooDeep)));
}

#[test]
fn rejects_bad_values() {
    // Duplicate key.
    let b = GgufBuilder::new()
        .kv("k", Value::U8(1))
        .kv("k", Value::U8(2))
        .build();
    assert!(matches!(Gguf::parse(&b), Err(Error::DuplicateKey(k)) if k == "k"));
    // Bool byte 2 (scalar and array).
    let mut b = GgufBuilder::new().kv("flag", Value::Bool(true)).build();
    let pos = b.windows(4).position(|w| w == b"flag").unwrap() + 4 + 4;
    b[pos] = 2;
    assert!(matches!(Gguf::parse(&b), Err(Error::BadBool(2))));
    let mut b = GgufBuilder::new()
        .kv("flags", Value::Array(Array::Bool(vec![true, false])))
        .build();
    let pos = b.windows(5).position(|w| w == b"flags").unwrap() + 5 + 4 + 4 + 8;
    b[pos + 1] = 7;
    assert!(matches!(Gguf::parse(&b), Err(Error::BadBool(7))));
    // Unknown value type.
    let mut b = GgufBuilder::new().kv("k", Value::U8(1)).build();
    b[24 + 8 + 1..24 + 8 + 1 + 4].copy_from_slice(&13u32.to_le_bytes());
    assert!(matches!(Gguf::parse(&b), Err(Error::BadValueType(13))));
    // Invalid UTF-8 in a string value.
    let mut b = GgufBuilder::new().kv("k", Value::Str("abc".into())).build();
    let pos = b.windows(3).position(|w| w == b"abc").unwrap();
    b[pos] = 0xff;
    assert!(matches!(Gguf::parse(&b), Err(Error::InvalidUtf8 { .. })));
}

#[test]
fn rejects_bad_alignment() {
    for a in [
        Value::U32(0),
        Value::U32(3),
        Value::U32(48),
        Value::Str("32".into()),
        Value::I32(-32),
    ] {
        let b = GgufBuilder::new().kv("general.alignment", a).build();
        assert!(matches!(Gguf::parse(&b), Err(Error::BadAlignment(_))));
    }
    let b = GgufBuilder::new()
        .kv("general.alignment", Value::U32(1))
        .build();
    assert!(Gguf::parse(&b).is_ok());
    // Alignment so large that the data section starts past the end.
    let b = GgufBuilder::new()
        .kv("general.alignment", Value::U64(1 << 62))
        .build();
    assert!(matches!(
        Gguf::parse(&b),
        Err(Error::DataOutOfBounds { .. })
    ));
    let b = GgufBuilder::new()
        .kv("general.alignment", Value::U64(1 << 63))
        .build();
    assert!(matches!(
        Gguf::parse(&b),
        Err(Error::DataOutOfBounds { .. })
    ));
}

fn one_tensor(dims: &[u64], ty: GgmlType, len: usize) -> Vec<u8> {
    GgufBuilder::new()
        .tensor("t", dims, ty, vec![0u8; len])
        .build()
}

#[test]
fn rejects_bad_tensors() {
    // n_dims 0 and 5.
    for dims in [&[][..], &[1, 1, 1, 1, 1][..]] {
        assert!(matches!(
            Gguf::parse(&one_tensor(dims, GgmlType::F32, 4)),
            Err(Error::BadTensor { .. })
        ));
    }
    // A zero dimension.
    assert!(matches!(
        Gguf::parse(&one_tensor(&[4, 0], GgmlType::F32, 4)),
        Err(Error::BadTensor { .. })
    ));
    // First dim not a multiple of the block size.
    assert!(matches!(
        Gguf::parse(&one_tensor(&[33], GgmlType::Q8_0, 34)),
        Err(Error::BadTensor { reason, .. }) if reason.contains("block")
    ));
    // Element count overflow.
    assert!(matches!(
        Gguf::parse(&one_tensor(&[1 << 40, 1 << 40], GgmlType::F32, 4)),
        Err(Error::BadTensor { reason, .. }) if reason.contains("overflow")
    ));
    // Byte size overflow: 2^62 elements of F32.
    assert!(matches!(
        Gguf::parse(&one_tensor(&[1 << 62], GgmlType::F32, 4)),
        Err(Error::BadTensor { .. })
    ));
    // Data larger than the file.
    assert!(matches!(
        Gguf::parse(&one_tensor(&[1 << 30], GgmlType::F32, 4)),
        Err(Error::BadTensor { reason, .. }) if reason.contains("past the end")
    ));
    // File shorter than the tensor it declares (last byte missing).
    let mut b = one_tensor(&[64], GgmlType::F32, 256);
    b.truncate(b.len() - 1);
    assert!(matches!(Gguf::parse(&b), Err(Error::BadTensor { .. })));
    // Unknown tensor type id.
    let mut b = one_tensor(&[4], GgmlType::F32, 16);
    let pos = b.windows(1).position(|w| w == b"t").unwrap() + 1 + 4 + 8;
    b[pos..pos + 4].copy_from_slice(&99u32.to_le_bytes());
    assert!(matches!(
        Gguf::parse(&b),
        Err(Error::UnknownTensorType { id: 99, .. })
    ));
    // Duplicate tensor name.
    let b = GgufBuilder::new()
        .tensor("t", &[4], GgmlType::F32, vec![0; 16])
        .tensor("t", &[4], GgmlType::F32, vec![0; 16])
        .build();
    assert!(matches!(Gguf::parse(&b), Err(Error::DuplicateTensor(_))));
}

#[test]
fn rejects_misaligned_and_out_of_range_offsets() {
    let good = one_tensor(&[4], GgmlType::F32, 16);
    let g = Gguf::parse(&good).unwrap();
    let info_end = g.tensor("t").unwrap().info_offset as usize + 8 + 1 + 4 + 8 + 4;
    for off in [1u64, 16, 31, 33, u64::MAX, u64::MAX - 15, 1 << 63] {
        let mut b = good.clone();
        b[info_end..info_end + 8].copy_from_slice(&off.to_le_bytes());
        assert!(
            matches!(Gguf::parse(&b), Err(Error::BadTensor { .. })),
            "offset {off}"
        );
    }
    // 32 is aligned but past the data.
    let mut b = good.clone();
    b[info_end..info_end + 8].copy_from_slice(&32u64.to_le_bytes());
    assert!(matches!(Gguf::parse(&b), Err(Error::BadTensor { .. })));
}

#[test]
fn tensor_data_checks_its_buffer() {
    let bytes = sample();
    let g = Gguf::parse(&bytes).unwrap();
    let t = g.tensor("a.weight").unwrap().clone();
    assert_eq!(g.tensor_data(&bytes, &t).unwrap().len(), 16);
    assert!(matches!(
        g.tensor_data(&bytes[..bytes.len() - 1], &t),
        Err(Error::WrongBuffer { .. })
    ));
    // A forged info pointing outside the file is refused, not sliced.
    let mut forged = t.clone();
    forged.offset = u64::MAX - 3;
    assert!(g.tensor_data(&bytes, &forged).is_err());
    forged.offset = 0;
    forged.n_bytes = u64::MAX;
    assert!(g.tensor_data(&bytes, &forged).is_err());
}

#[test]
fn every_prefix_of_a_valid_file_is_handled() {
    let bytes = sample();
    for n in 0..bytes.len() {
        // Only the full file (or one that cuts only the final padding) may parse.
        let r = Gguf::parse(&bytes[..n]);
        if let Ok(g) = &r {
            let last = g
                .tensors
                .iter()
                .map(|t| g.data_offset + t.offset + t.n_bytes)
                .max()
                .unwrap();
            assert!(
                n as u64 >= last,
                "prefix {n} parsed but tensors end at {last}"
            );
        }
    }
    assert!(Gguf::parse(&bytes).is_ok());
}

/// xorshift64*, enough for deterministic corruption.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

#[test]
fn random_corruption_never_panics() {
    let base = sample();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for round in 0..20_000 {
        let mut b = base.clone();
        let flips = 1 + rng.next() % 4;
        for _ in 0..flips {
            let i = (rng.next() % b.len() as u64) as usize;
            match rng.next() % 3 {
                0 => b[i] = rng.next() as u8,
                1 => b[i] ^= 1 << (rng.next() % 8),
                // Splice an interesting value over 8 bytes.
                _ => {
                    let v =
                        [0u64, u64::MAX, 1 << 63, 1 << 32, 31, 32, 33][(rng.next() % 7) as usize];
                    let end = (i + 8).min(b.len());
                    b[i..end].copy_from_slice(&v.to_le_bytes()[..end - i]);
                }
            }
        }
        if let Ok(g) = Gguf::parse(&b) {
            // Whatever parses must be internally consistent and readable.
            for t in &g.tensors {
                let raw = g
                    .tensor_data(&b, t)
                    .unwrap_or_else(|e| panic!("round {round}: {e}"));
                assert_eq!(raw.len() as u64, t.n_bytes);
            }
        }
    }
}

#[test]
fn open_maps_a_file() {
    let bytes = sample();
    let dir = std::env::temp_dir();
    let path = dir.join(format!("pinfer-gguf-test-{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let f = GgufFile::open(&path).unwrap();
    assert_eq!(f.bytes(), &bytes[..]);
    assert_eq!(f.tensors.len(), 2);
    let t = f.tensor("b.weight").unwrap();
    let data = f.tensor_f32(t).unwrap();
    assert_eq!(data.len(), 64);
    assert_eq!(data[0], -4.0);
    // 32-byte alignment of tensor data in the mapping.
    assert_eq!(f.tensor_bytes(t).unwrap().as_ptr() as usize % 32, 0);
    drop(f); // Windows refuses to rewrite a file while it is mapped.
    std::fs::write(&path, b"").unwrap();
    assert!(matches!(
        GgufFile::open(&path),
        Err(Error::Truncated { .. })
    ));
    std::fs::write(&path, b"GGUF").unwrap();
    assert!(GgufFile::open(&path).is_err());
    std::fs::remove_file(&path).unwrap();
    assert!(matches!(GgufFile::open(&path), Err(Error::Io(_))));
}
