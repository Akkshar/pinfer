//! Golden checks against Hugging Face fp32 (PLAN.md §4.6) on the CI fixtures.
//!
//! `PINFER_GOLDEN_DIR` names a directory built by `harness/make_fixtures.py`:
//! each sub-directory with a `golden/` (written by `harness/reference.py` or
//! `harness/make_tiny.py`) and one `.gguf` file is a case. Without the
//! variable the test prints a note and passes, so `cargo test` works on a
//! machine without the fixtures; CI sets it. `PINFER_GOLDEN_CASES` (comma
//! separated case names) restricts the run, e.g. to the tiny model under QEMU.
//!
//! Per case and prompt the forward pass must match the golden within
//! NMSE < 1e-6 at every position, with identical top-1 at every position,
//! an identical greedy continuation (the same tokens, and top-k logits within
//! 1e-6 at each step), and every residual-stream stage within 1e-6.

use std::fs;
use std::path::{Path, PathBuf};

use pinfer_model::{LogitsAt, Model, Taps, argmax, greedy_continue, npy};

const LIMIT: f64 = 1e-6;

/// False for NaN as well as for values at or above the limit.
fn within(n: f64) -> bool {
    n < LIMIT
}

fn nmse(reference: &[f32], got: &[f32]) -> f64 {
    assert_eq!(reference.len(), got.len());
    let (mut num, mut den) = (0f64, 0f64);
    for (&r, &g) in reference.iter().zip(got) {
        let (r, g) = (f64::from(r), f64::from(g));
        num += (g - r) * (g - r);
        den += r * r;
    }
    if den > 0.0 {
        num / den
    } else if num > 0.0 {
        f64::INFINITY
    } else {
        0.0
    }
}

fn load_f32(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let a = npy::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    (a.shape.clone(), a.into_f32().expect("f32 array"))
}

fn load_ints(path: &Path) -> (Vec<usize>, Vec<i64>) {
    let a = npy::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    (a.shape.clone(), a.into_i64().expect("integer array"))
}

/// Check one prompt; returns the failures found.
fn check_prompt(model: &Model, dir: &Path) -> Vec<String> {
    let mut fails = Vec::new();
    let name = dir.file_name().unwrap().to_string_lossy().into_owned();
    let cfg = model.config().clone();
    let (_, ids) = load_ints(&dir.join("ids.npy"));
    let tokens: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
    let t = tokens.len();
    let (lshape, ref_logits) = load_f32(&dir.join("logits.npy"));
    assert_eq!(lshape, [t, cfg.vocab], "{name}: golden logits shape");
    let (hshape, ref_hidden) = load_f32(&dir.join("hidden.npy"));
    assert_eq!(
        hshape,
        [cfg.n_layers + 2, t, cfg.n_embd],
        "{name}: golden hidden shape"
    );

    let greedy = dir.join("greedy_ids.npy").exists();
    let capacity = t + if greedy {
        load_ints(&dir.join("greedy_ids.npy")).1.len()
    } else {
        0
    };
    let mut cache = model.new_cache(capacity);
    let mut taps = Taps::default();
    let logits = model
        .forward(&mut cache, &tokens, LogitsAt::All, Some(&mut taps))
        .unwrap_or_else(|e| panic!("{name}: forward: {e}"));

    let mut worst = 0f64;
    let mut over = 0;
    let mut top1_bad = Vec::new();
    for p in 0..t {
        let r = &ref_logits[p * cfg.vocab..(p + 1) * cfg.vocab];
        let g = &logits[p * cfg.vocab..(p + 1) * cfg.vocab];
        let n = nmse(r, g);
        worst = worst.max(n);
        if !within(n) {
            over += 1;
        }
        if argmax(r).unwrap() != argmax(g).unwrap() {
            top1_bad.push(p);
        }
    }
    if over > 0 {
        fails.push(format!(
            "{name}: {over}/{t} positions with logits NMSE >= {LIMIT:e} (worst {worst:e})"
        ));
    }
    if !top1_bad.is_empty() {
        fails.push(format!("{name}: top-1 differs at positions {top1_bad:?}"));
    }

    // Residual-stream stages: embedding, each layer, final norm.
    let stage = t * cfg.n_embd;
    let mut stages: Vec<&[f32]> = vec![&taps.embed];
    stages.extend(taps.layers.iter().map(Vec::as_slice));
    stages.push(&taps.final_norm);
    let mut worst_stage = (0usize, 0f64);
    for (s, got) in stages.iter().enumerate() {
        let n = nmse(&ref_hidden[s * stage..(s + 1) * stage], got);
        if n > worst_stage.1 {
            worst_stage = (s, n);
        }
    }
    if !within(worst_stage.1) {
        fails.push(format!(
            "{name}: stage {} NMSE {:e} >= {LIMIT:e}",
            worst_stage.0, worst_stage.1
        ));
    }

    let mut decode_worst = 0f64;
    if greedy {
        let (_, want) = load_ints(&dir.join("greedy_ids.npy"));
        let (kshape, want_top_ids) = load_ints(&dir.join("greedy_top_ids.npy"));
        let (_, want_top) = load_f32(&dir.join("greedy_top_logits.npy"));
        let k = kshape[1];
        let last = &logits[(t - 1) * cfg.vocab..];
        let steps = greedy_continue(model, &mut cache, last, want.len(), k)
            .unwrap_or_else(|e| panic!("{name}: greedy: {e}"));
        for (i, s) in steps.iter().enumerate() {
            if i64::from(s.token) != want[i] {
                fails.push(format!(
                    "{name}: greedy token {i} is {} but the golden has {}",
                    s.token, want[i]
                ));
                break;
            }
            let got_top: Vec<f32> = s.top.iter().map(|&(_, v)| v).collect();
            let n = nmse(&want_top[i * k..(i + 1) * k], &got_top);
            decode_worst = decode_worst.max(n);
            let ids_match = s
                .top
                .iter()
                .zip(&want_top_ids[i * k..(i + 1) * k])
                .all(|(&(id, _), &w)| i64::from(id) == w);
            if !within(n) || !ids_match {
                fails.push(format!(
                    "{name}: decode step {i}: top-{k} logits NMSE {n:e}, same candidates: {ids_match}"
                ));
                break;
            }
        }
    }
    eprintln!(
        "  {name}: {t} tokens, logits NMSE max {worst:.2e}, worst stage {} at {:.2e}, decode NMSE max {decode_worst:.2e}",
        worst_stage.0, worst_stage.1
    );
    fails
}

fn cases(root: &Path) -> Vec<(String, PathBuf, PathBuf)> {
    let mut out = Vec::new();
    let mut dirs: Vec<_> = fs::read_dir(root)
        .unwrap_or_else(|e| panic!("{}: {e}", root.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("golden").is_dir())
        .collect();
    dirs.sort();
    for d in dirs {
        let ggufs: Vec<PathBuf> = fs::read_dir(&d)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "gguf"))
            .collect();
        assert_eq!(
            ggufs.len(),
            1,
            "{}: expected exactly one .gguf",
            d.display()
        );
        let name = d.file_name().unwrap().to_string_lossy().into_owned();
        out.push((name, ggufs[0].clone(), d.join("golden")));
    }
    out
}

#[test]
fn forward_matches_hugging_face_golden() {
    let Some(root) = std::env::var_os("PINFER_GOLDEN_DIR") else {
        eprintln!("PINFER_GOLDEN_DIR is not set: skipping the golden checks");
        return;
    };
    let mut list = cases(Path::new(&root));
    if let Ok(only) = std::env::var("PINFER_GOLDEN_CASES") {
        let want: Vec<&str> = only.split(',').map(str::trim).collect();
        for w in &want {
            assert!(
                list.iter().any(|(n, ..)| n == w),
                "PINFER_GOLDEN_CASES: no case {w:?}"
            );
        }
        list.retain(|(n, ..)| want.contains(&n.as_str()));
    }
    assert!(
        !list.is_empty(),
        "no golden cases under {}",
        Path::new(&root).display()
    );
    let mut fails = Vec::new();
    for (name, gguf, golden) in list {
        eprintln!("case {name}:");
        let model = Model::open(&gguf).unwrap_or_else(|e| panic!("{}: {e}", gguf.display()));
        let mut prompts: Vec<PathBuf> = fs::read_dir(&golden)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.join("ids.npy").exists())
            .collect();
        prompts.sort();
        assert!(
            !prompts.is_empty(),
            "{name}: no prompts in {}",
            golden.display()
        );
        for p in prompts {
            fails.extend(
                check_prompt(&model, &p)
                    .into_iter()
                    .map(|f| format!("{name}/{f}")),
            );
        }
    }
    assert!(fails.is_empty(), "golden mismatches:\n{}", fails.join("\n"));
}
