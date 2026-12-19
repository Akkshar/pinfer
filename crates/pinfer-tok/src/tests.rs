//! Tokenizer tests on a tiny hand-made vocabulary. Parity with HF `tokenizers`
//! on the real Qwen3 vocabulary is checked by `harness/tokcheck.py`.

use pinfer_gguf::{Array, Gguf, GgufBuilder, Value};

use super::*;

const END: u32 = 260;
const THINK: u32 = 261;

fn spell(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|&b| BYTE_TO_CHAR[usize::from(b)])
        .collect()
}

/// 256 byte tokens (ids 0..=255 in byte order), four merges, two specials:
/// 256 `th`, 257 `he`, 258 `Ġt`, 259 `Ġthe`, 260 `<|end|>` (control),
/// 261 `<think>` (user defined).
fn tiny_parts() -> (Vec<String>, Vec<String>, Vec<i32>) {
    let mut tokens: Vec<String> = (0..=255u8).map(|b| spell(&[b])).collect();
    tokens.extend(["th", "he", "Ġt", "Ġthe", "<|end|>", "<think>"].map(String::from));
    let merges = ["t h", "h e", "Ġ t", "Ġt he"].map(String::from).to_vec();
    let mut types = vec![1; 256 + 4];
    types.extend([3, 4]);
    (tokens, merges, types)
}

fn tiny() -> Tokenizer {
    let (tokens, merges, types) = tiny_parts();
    let ids = SpecialIds {
        bos: Some(END),
        eos: Some(END),
        pad: None,
        add_bos: false,
    };
    Tokenizer::new(&tokens, &merges, Some(&types), PreKind::Qwen2, ids).unwrap()
}

fn byte_ids(s: &str) -> Vec<u32> {
    s.bytes().map(u32::from).collect()
}

#[test]
fn merges_apply_by_rank() {
    let t = tiny();
    assert_eq!(t.encode("the").unwrap(), [256, u32::from(b'e')]);
    // " the": th (rank 0) goes first, which blocks Ġt (rank 2) and so Ġthe.
    assert_eq!(
        t.encode(" the").unwrap(),
        [u32::from(b' '), 256, u32::from(b'e')]
    );
    assert_eq!(t.encode("he").unwrap(), [257]);
    assert_eq!(t.encode("").unwrap(), Vec::<u32>::new());
}

#[test]
fn ids_of_single_bytes_are_their_byte_values() {
    let t = tiny();
    assert_eq!(t.encode("ab").unwrap(), byte_ids("ab"));
    assert_eq!(t.encode("é").unwrap(), byte_ids("é"));
    assert_eq!(t.find_token(b" the"), Some(259));
    assert_eq!(t.find_token(b"<|end|>"), Some(END));
}

#[test]
fn special_tokens_are_recognised_in_text() {
    let t = tiny();
    assert_eq!(
        t.encode("a<|end|>b").unwrap(),
        [u32::from(b'a'), END, u32::from(b'b')]
    );
    assert_eq!(t.encode("<|end|><think>").unwrap(), [END, THINK]);
    assert_eq!(t.encode("<|end|>").unwrap(), [END]);
    assert_eq!(
        t.encode("<|end|").unwrap(),
        t.encode_with("<|end|", false).unwrap()
    );
    // Turned off, the spelling is ordinary text: "<|", "end", "|>".
    let plain = t.encode_with("<|end|>", false).unwrap();
    assert_eq!(plain, byte_ids("<|end|>"));
    assert!(!plain.contains(&END));
}

#[test]
fn decode_inverts_encode() {
    let t = tiny();
    for s in [
        "",
        "the cat",
        " the  cat\n\n",
        "日本語 🙂 é",
        "a<|end|>b<think>c",
        "\u{0}\u{7f}\t",
    ] {
        let ids = t.encode(s).unwrap();
        assert_eq!(t.decode(&ids, false).unwrap(), s, "round trip of {s:?}");
    }
    assert_eq!(
        t.decode(&t.encode("a<|end|>b").unwrap(), true).unwrap(),
        "ab"
    );
}

#[test]
fn invalid_utf8_is_replaced() {
    let t = tiny();
    let ids = t.encode_lossy(&[b'a', 0xff, b'b', 0xe2, 0x82]).unwrap();
    assert_eq!(t.decode(&ids, false).unwrap(), "a\u{fffd}b\u{fffd}");
    assert_eq!(ids, t.encode("a\u{fffd}b\u{fffd}").unwrap());
}

#[test]
fn decode_rejects_unknown_ids() {
    let t = tiny();
    assert!(matches!(
        t.decode_bytes(&[0, 9999], false),
        Err(Error::UnknownId(9999))
    ));
    assert!(t.token_bytes(262).is_none());
    assert_eq!(t.vocab_size(), 262);
    assert_eq!(t.n_merges(), 4);
    assert_eq!(
        t.special_tokens(),
        [(END, "<|end|>".to_string()), (THINK, "<think>".to_string())]
    );
}

#[test]
fn random_text_never_panics_and_round_trips() {
    let t = tiny();
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let alphabet: Vec<&str> = vec![
        "t", "h", "e", " ", "the", "\n", "\r\n", "<|end|>", "<think>", "<", "|", "é", "日", "🙂",
        "1", ".", "\u{301}", "\u{a0}",
    ];
    for _ in 0..2000 {
        let mut s = String::new();
        for _ in 0..(x % 24) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            s.push_str(alphabet[(x % alphabet.len() as u64) as usize]);
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let ids = t.encode(&s).unwrap();
        assert_eq!(t.decode(&ids, false).unwrap(), s);
    }
}

#[test]
fn raw_bytes_never_panic() {
    let t = tiny();
    let mut x = 0x2545_f491_4f6c_dd1du64;
    for len in 0..300 {
        let bytes: Vec<u8> = (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 24) as u8
            })
            .collect();
        let ids = t.encode_lossy(&bytes).unwrap();
        assert_eq!(
            t.decode_bytes(&ids, false).unwrap(),
            String::from_utf8_lossy(&bytes).as_bytes()
        );
    }
}

#[test]
fn build_errors_are_reported() {
    let (tokens, merges, types) = tiny_parts();
    let ids = SpecialIds::default();
    let build = |tokens: &[String], merges: &[String], types: Option<&[i32]>| {
        Tokenizer::new(tokens, merges, types, PreKind::Qwen2, ids).err()
    };

    // A byte with no token.
    let mut no_byte = tokens.clone();
    no_byte[65] = "unused".into();
    assert!(matches!(
        build(&no_byte, &merges, None),
        Some(Error::MissingByteToken(65))
    ));

    // Bad merge lines.
    for bad in [
        "nospace", "t  h", " h", "t ", "t h e", "t zzz", "zzz h", "t t",
    ] {
        let m = vec![bad.to_string()];
        assert!(
            matches!(
                build(&tokens, &m, None),
                Some(Error::BadMerge { index: 0, .. })
            ),
            "{bad:?}"
        );
    }

    // Token types of the wrong length.
    assert!(matches!(
        build(&tokens, &merges, Some(&types[1..])),
        Some(Error::BadMetadata { .. })
    ));

    // Everything fine.
    assert!(build(&tokens, &merges, Some(&types)).is_none());
    assert!(build(&tokens, &[], None).is_none());
}

#[test]
fn duplicate_merge_rules_use_the_later_rank() {
    let (tokens, _, _) = tiny_parts();
    // "t h" listed twice; the second listing (rank 2) is the one that counts,
    // so "h e" (rank 1) now beats it: "the" -> t, he.
    let merges = ["t h", "h e", "t h"].map(String::from).to_vec();
    let t = Tokenizer::new(
        &tokens,
        &merges,
        None,
        PreKind::Qwen2,
        SpecialIds::default(),
    )
    .unwrap();
    assert_eq!(t.encode("the").unwrap(), [u32::from(b't'), 257]);
}

fn gguf_with(extra: impl FnOnce(GgufBuilder) -> GgufBuilder) -> Vec<u8> {
    let (tokens, merges, types) = tiny_parts();
    let b = GgufBuilder::new()
        .kv("tokenizer.ggml.model", Value::Str("gpt2".into()))
        .kv("tokenizer.ggml.pre", Value::Str("qwen2".into()))
        .kv("tokenizer.ggml.tokens", Value::Array(Array::Str(tokens)))
        .kv("tokenizer.ggml.merges", Value::Array(Array::Str(merges)))
        .kv("tokenizer.ggml.token_type", Value::Array(Array::I32(types)))
        .kv("tokenizer.ggml.bos_token_id", Value::U32(END))
        .kv("tokenizer.ggml.eos_token_id", Value::U32(END));
    extra(b).build()
}

#[test]
fn builds_from_gguf_metadata() {
    let bytes = gguf_with(|b| b.kv("tokenizer.ggml.add_bos_token", Value::Bool(false)));
    let g = Gguf::parse(&bytes).unwrap();
    let t = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(t.bos_id(), Some(END));
    assert_eq!(t.eos_id(), Some(END));
    assert_eq!(t.pad_id(), None);
    assert!(!t.add_bos());
    assert_eq!(t.encode("the<|end|>").unwrap(), [256, u32::from(b'e'), END]);
}

#[test]
fn gguf_metadata_errors() {
    let try_build = |bytes: Vec<u8>| Tokenizer::from_gguf(&Gguf::parse(&bytes).unwrap()).err();

    // Wrong model type, unknown pre-tokeniser (a later kv replaces nothing: use fresh builders).
    let wrong_model = GgufBuilder::new()
        .kv("tokenizer.ggml.model", Value::Str("llama".into()))
        .build();
    assert!(matches!(
        try_build(wrong_model),
        Some(Error::UnsupportedModel(_))
    ));

    let (tokens, merges, _) = tiny_parts();
    let no_pre = GgufBuilder::new()
        .kv("tokenizer.ggml.model", Value::Str("gpt2".into()))
        .kv(
            "tokenizer.ggml.tokens",
            Value::Array(Array::Str(tokens.clone())),
        )
        .kv(
            "tokenizer.ggml.merges",
            Value::Array(Array::Str(merges.clone())),
        )
        .build();
    assert!(matches!(
        try_build(no_pre),
        Some(Error::MissingKey("tokenizer.ggml.pre"))
    ));

    let other_pre = GgufBuilder::new()
        .kv("tokenizer.ggml.model", Value::Str("gpt2".into()))
        .kv("tokenizer.ggml.pre", Value::Str("llama3".into()))
        .kv(
            "tokenizer.ggml.tokens",
            Value::Array(Array::Str(tokens.clone())),
        )
        .kv(
            "tokenizer.ggml.merges",
            Value::Array(Array::Str(merges.clone())),
        )
        .build();
    assert!(matches!(
        try_build(other_pre),
        Some(Error::UnsupportedPre(_))
    ));

    // bos id outside the vocabulary.
    let bad_bos = GgufBuilder::new()
        .kv("tokenizer.ggml.model", Value::Str("gpt2".into()))
        .kv("tokenizer.ggml.pre", Value::Str("qwen2".into()))
        .kv("tokenizer.ggml.tokens", Value::Array(Array::Str(tokens)))
        .kv("tokenizer.ggml.merges", Value::Array(Array::Str(merges)))
        .kv("tokenizer.ggml.bos_token_id", Value::U32(1_000_000))
        .build();
    assert!(matches!(
        try_build(bad_bos),
        Some(Error::BadMetadata { .. })
    ));
}
