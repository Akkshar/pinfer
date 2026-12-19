//! Bit-exact dequantisation against the `gguf` Python package (PLAN M2).
//!
//! `harness/dequant_check.py` writes one `.npy` per tensor with the reference
//! f32 values and runs this test with two environment variables:
//!
//! * `PINFER_REF_GGUF`: the model file;
//! * `PINFER_REF_DIR`: the directory of `<index>__<tensor name>.npy` files.
//!
//! Without them the test does nothing, so plain `cargo test` stays offline.
//! Every element is compared by bit pattern, so a wrong sign of zero or a
//! different NaN payload counts as a mismatch.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use pinfer_gguf::GgufFile;

/// Read a version 1 or 2 `.npy` holding little-endian f32 values in C order.
/// Returns the shape and the raw data.
fn read_npy_f32(path: &Path) -> Result<(Vec<usize>, Vec<f32>), String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = |what: &str| format!("{}: {what}", path.display());
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(bad("not an .npy file"));
    }
    let (header_len, data_start) = match bytes[6] {
        1 => (usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), 10),
        2 | 3 => {
            let h: [u8; 4] = bytes
                .get(8..12)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| bad("truncated header"))?;
            (u32::from_le_bytes(h) as usize, 12)
        }
        v => return Err(bad(&format!("unsupported .npy version {v}"))),
    };
    let header = bytes
        .get(data_start..data_start + header_len)
        .and_then(|h| std::str::from_utf8(h).ok())
        .ok_or_else(|| bad("bad header"))?;
    if !header.contains("'descr': '<f4'") {
        return Err(bad(&format!("expected '<f4', header is {header}")));
    }
    if !header.contains("'fortran_order': False") {
        return Err(bad("fortran order is not supported"));
    }
    let shape_text = header
        .split("'shape': (")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .ok_or_else(|| bad("no shape"))?;
    let shape = shape_text
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|_| bad("bad shape")))
        .collect::<Result<Vec<_>, _>>()?;
    let n: usize = shape.iter().product();
    let data = &bytes[data_start + header_len..];
    if data.len() != n * 4 {
        return Err(bad(&format!("{} data bytes for {n} elements", data.len())));
    }
    let (chunks, _) = data.as_chunks::<4>();
    let values = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
    Ok((shape, values))
}

fn ref_path(dir: &Path, index: usize, name: &str) -> PathBuf {
    dir.join(format!("{index:04}__{name}.npy"))
}

#[test]
fn dequant_matches_gguf_package_bit_for_bit() {
    let (Some(model), Some(dir)) = (
        env::var_os("PINFER_REF_GGUF"),
        env::var_os("PINFER_REF_DIR"),
    ) else {
        eprintln!(
            "PINFER_REF_GGUF / PINFER_REF_DIR not set: skipping (run harness/dequant_check.py)"
        );
        return;
    };
    let dir = PathBuf::from(dir);
    let file = GgufFile::open(&model).expect("open model");

    // Per storage type: tensors, elements.
    let mut totals: BTreeMap<&'static str, (usize, u64)> = BTreeMap::new();
    let mut failures = Vec::new();
    for (index, t) in file.tensors.iter().enumerate() {
        let path = ref_path(&dir, index, &t.name);
        let (shape, want) = match read_npy_f32(&path) {
            Ok(v) => v,
            Err(e) => {
                failures.push(e);
                continue;
            }
        };
        // numpy shapes are the ggml dims in reverse order.
        let dims_rev: Vec<usize> = t.dims.iter().rev().map(|&d| d as usize).collect();
        if shape != dims_rev {
            failures.push(format!(
                "{}: shape {shape:?}, gguf dims reversed {dims_rev:?}",
                t.name
            ));
            continue;
        }
        let got = file.tensor_f32(t).expect("dequantise");
        assert_eq!(got.len(), want.len(), "{}: element count", t.name);
        let mut bad = 0u64;
        let mut first = None;
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            if g.to_bits() != w.to_bits() {
                bad += 1;
                first.get_or_insert((i, *g, *w));
            }
        }
        if let Some((i, g, w)) = first {
            failures.push(format!(
                "{} ({}): {bad} of {} elements differ; first at {i}: pinfer {g:e} ({:#010x}), gguf {w:e} ({:#010x})",
                t.name,
                t.ty.name(),
                got.len(),
                g.to_bits(),
                w.to_bits()
            ));
        }
        let e = totals.entry(t.ty.name()).or_default();
        e.0 += 1;
        e.1 += got.len() as u64;
    }

    println!("model: {}", Path::new(&model).display());
    for (ty, (tensors, elements)) in &totals {
        println!("  {ty:>5}: {tensors} tensors, {elements} elements compared");
    }
    let checked: usize = totals.values().map(|v| v.0).sum();
    println!(
        "  {checked} of {} tensors compared, {} failed",
        file.tensors.len(),
        failures.len()
    );
    for f in failures.iter().take(20) {
        println!("  FAIL {f}");
    }
    assert!(
        failures.is_empty(),
        "{} tensors differ from the gguf package",
        failures.len()
    );
    assert_eq!(checked, file.tensors.len());
}
