//! Arbitrary bytes as text, through a fixed tokenizer whose merge table has
//! deep merge chains. Encoding must never panic, and decoding the ids must
//! give the text back byte for byte.

#![no_main]

use std::sync::OnceLock;

use libfuzzer_sys::fuzz_target;
use pinfer_tok::{BYTE_TO_CHAR, PreKind, SpecialIds, Tokenizer};

/// 256 byte tokens, ~3000 pseudo-random merges (each merged token is the
/// concatenation of two earlier tokens), and three special tokens.
fn build() -> Tokenizer {
    let mut tokens: Vec<String> = BYTE_TO_CHAR.iter().map(|c| c.to_string()).collect();
    let mut seen: std::collections::HashSet<String> = tokens.iter().cloned().collect();
    let mut merges = Vec::new();
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    // Favour common letters, spaces and recent tokens so chains get long.
    let hot: Vec<usize> = b" etaoinshrdlu.,\n0123456789"
        .iter()
        .map(|&b| usize::from(b))
        .collect();
    while merges.len() < 3000 {
        let n = tokens.len() as u64;
        let pick = |r: u64, r2: u64| -> usize {
            match r % 3 {
                0 => hot[(r2 % hot.len() as u64) as usize],
                1 => (r2 % n) as usize,
                _ => (n as usize - 1).saturating_sub((r2 % 64) as usize),
            }
        };
        let (a, b) = (pick(next(), next()), pick(next(), next()));
        let joined = format!("{}{}", tokens[a], tokens[b]);
        if seen.insert(joined.clone()) {
            merges.push(format!("{} {}", tokens[a], tokens[b]));
            tokens.push(joined);
        }
    }
    let mut types = vec![1; tokens.len()];
    for s in ["<|a|>", "<|b|>", "<think>"] {
        tokens.push(s.to_string());
        types.push(if s == "<think>" { 4 } else { 3 });
    }
    Tokenizer::new(&tokens, &merges, Some(&types), PreKind::Qwen2, SpecialIds::default())
        .expect("the fuzz vocabulary is valid")
}

fuzz_target!(|data: &[u8]| {
    static TOK: OnceLock<Tokenizer> = OnceLock::new();
    let tok = TOK.get_or_init(build);

    let ids = tok.encode_lossy(data).expect("encode_lossy never fails here");
    let text = String::from_utf8_lossy(data);
    assert_eq!(tok.decode_bytes(&ids, false).unwrap(), text.as_bytes());

    // Without special-token parsing the spellings are ordinary text.
    let plain = tok.encode_with(&text, false).unwrap();
    assert_eq!(tok.decode_bytes(&plain, false).unwrap(), text.as_bytes());
    assert!(plain.iter().all(|&id| !tok.is_special(id)));
});
