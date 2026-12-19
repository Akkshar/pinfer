//! A hostile vocabulary: arbitrary tokens, merge strings and token types. The
//! builder must return `Ok` or `Err`; a tokenizer it accepts must encode and
//! decode arbitrary text without panicking.

#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use pinfer_tok::{BYTE_TO_CHAR, PreKind, SpecialIds, Tokenizer};

#[derive(Debug, Arbitrary)]
struct Input {
    /// Appended after the 256 byte tokens.
    extra_tokens: Vec<String>,
    /// Pairs of token indices: adds the rule "left right" and the merged token.
    pairs: Vec<(u16, u16)>,
    /// Merge lines taken verbatim (mostly malformed).
    raw_merges: Vec<String>,
    /// Per-token types, cycled over the vocabulary; empty means "no types".
    types: Vec<i8>,
    /// With `false`, the 256 byte tokens are left out (the builder must reject).
    with_bytes: bool,
    text: String,
}

fuzz_target!(|input: Input| {
    let mut tokens: Vec<String> = if input.with_bytes {
        BYTE_TO_CHAR.iter().map(|c| c.to_string()).collect()
    } else {
        Vec::new()
    };
    tokens.extend(input.extra_tokens.iter().take(512).cloned());
    let mut merges = Vec::new();
    for &(l, r) in input.pairs.iter().take(512) {
        let n = tokens.len();
        if n == 0 {
            break;
        }
        let (l, r) = (l as usize % n, r as usize % n);
        let joined = format!("{}{}", tokens[l], tokens[r]);
        merges.push(format!("{} {}", tokens[l], tokens[r]));
        tokens.push(joined);
    }
    merges.extend(input.raw_merges.iter().take(256).cloned());

    let types: Option<Vec<i32>> = if input.types.is_empty() {
        None
    } else {
        Some(
            (0..tokens.len())
                .map(|i| i32::from(input.types[i % input.types.len()]))
                .collect(),
        )
    };
    let Ok(tok) = Tokenizer::new(
        &tokens,
        &merges,
        types.as_deref(),
        PreKind::Qwen2,
        SpecialIds::default(),
    ) else {
        return;
    };
    let ids = tok.encode(&input.text).expect("encode");
    let _ = tok.decode_bytes(&ids, false).expect("decode of our own ids");
    let _ = tok.encode_with(&input.text, false).expect("encode");
    // An id past the vocabulary is an error, not a panic.
    assert!(tok.decode_bytes(&[u32::MAX], false).is_err());
});
