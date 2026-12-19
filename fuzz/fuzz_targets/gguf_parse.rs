//! Arbitrary bytes as a GGUF file: the parser must return `Ok` or `Err`, and
//! whatever it accepts must be safe to use (every tensor in bounds, dequant
//! and the tokenizer builder must not panic either).

#![no_main]

use libfuzzer_sys::fuzz_target;
use pinfer_gguf::{Array, Gguf, dequantize};

fuzz_target!(|data: &[u8]| {
    let Ok(g) = Gguf::parse(data) else { return };

    // What the parser accepted must hold together.
    for t in &g.tensors {
        let bytes = g
            .tensor_data(data, t)
            .expect("an accepted tensor is inside the data section");
        assert_eq!(bytes.len() as u64, t.n_bytes);
        // Dequantise small tensors (the work is linear in their size).
        if t.n_elements <= 1 << 16 {
            let mut out = vec![0f32; t.n_elements as usize];
            let _ = dequantize(t.ty, bytes, &mut out);
        }
    }
    for e in g.metadata.iter() {
        assert!(g.metadata.get(&e.key).is_some());
    }

    // The tokenizer builder reads arbitrary metadata; keep the vocabulary small
    // so one input stays fast (each build compiles the pre-tokeniser regex).
    let small = g
        .metadata
        .get_array("tokenizer.ggml.tokens")
        .is_some_and(|a: &Array| a.len() <= 2048);
    if small {
        let _ = pinfer_tok::Tokenizer::from_gguf(&g);
    }
});
