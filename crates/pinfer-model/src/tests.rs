//! Unit tests. The forward pass is checked against an independent naive f64
//! implementation (written the Hugging Face way: explicit matrices,
//! `rotate_half`, repeated KV heads) on small random models; the real
//! reference is the HF golden harness (`tests/golden.rs`).

use std::collections::HashMap;

use pinfer_gguf::{GgmlType, GgufBuilder, Value, dequantize};

use crate::generate::{argmax, greedy_continue, top_k};
use crate::ops::{RopeTable, dot, rmsnorm, rope, silu, softmax};
use crate::{Error, Fusions, KvType, LogitsAt, Model, Numerics, RopeKind, Taps};

// ---------------------------------------------------------------- fixtures

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        // xorshift64*, mapped to [-1, 1).
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let r = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        (r as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// The bits, because `==` on floats takes +0 and -0 as equal.
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[derive(Clone)]
struct Tiny {
    arch: &'static str,
    n_layers: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    vocab: usize,
    theta: f32,
    eps: f32,
    tied: bool,
}

impl Tiny {
    fn qwen3() -> Tiny {
        Tiny {
            arch: "qwen3",
            n_layers: 2,
            n_embd: 32,
            n_ff: 64,
            n_head: 4,
            n_kv: 2,
            head_dim: 16, // not n_embd / n_head: Qwen3 decouples them
            vocab: 50,
            theta: 1_000_000.0,
            eps: 1e-6,
            tied: true,
        }
    }

    fn llama() -> Tiny {
        Tiny {
            arch: "llama",
            head_dim: 8,
            theta: 10_000.0,
            eps: 1e-5,
            ..Tiny::qwen3()
        }
    }

    fn qk_norm(&self) -> bool {
        self.arch == "qwen3"
    }

    fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    fn kv_dim(&self) -> usize {
        self.n_kv * self.head_dim
    }

    /// Names, `[rows][cols]` shapes and random values of every tensor.
    fn weights(&self, seed: u64) -> Vec<(String, usize, usize, Vec<f32>)> {
        let mut rng = Rng(seed | 1);
        let mut out = Vec::new();
        let mut add = |name: String, rows: usize, cols: usize, norm: bool| {
            let v: Vec<f32> = (0..rows * cols)
                .map(|_| {
                    let r = rng.next();
                    if norm { 1.0 + 0.3 * r } else { 0.35 * r }
                })
                .collect();
            out.push((name, rows, cols, v));
        };
        add("token_embd.weight".into(), self.vocab, self.n_embd, false);
        add("output_norm.weight".into(), 1, self.n_embd, true);
        if !self.tied {
            add("output.weight".into(), self.vocab, self.n_embd, false);
        }
        for l in 0..self.n_layers {
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            add(n("attn_norm"), 1, self.n_embd, true);
            add(n("attn_q"), self.q_dim(), self.n_embd, false);
            add(n("attn_k"), self.kv_dim(), self.n_embd, false);
            add(n("attn_v"), self.kv_dim(), self.n_embd, false);
            add(n("attn_output"), self.n_embd, self.q_dim(), false);
            if self.qk_norm() {
                add(n("attn_q_norm"), 1, self.head_dim, true);
                add(n("attn_k_norm"), 1, self.head_dim, true);
            }
            add(n("ffn_norm"), 1, self.n_embd, true);
            add(n("ffn_gate"), self.n_ff, self.n_embd, false);
            add(n("ffn_up"), self.n_ff, self.n_embd, false);
            add(n("ffn_down"), self.n_embd, self.n_ff, false);
        }
        out
    }

    fn builder(&self) -> GgufBuilder {
        let p = self.arch;
        let u = |v: usize| Value::U32(v as u32);
        GgufBuilder::new()
            .kv("general.architecture", Value::Str(p.into()))
            .kv(&format!("{p}.block_count"), u(self.n_layers))
            .kv(&format!("{p}.embedding_length"), u(self.n_embd))
            .kv(&format!("{p}.feed_forward_length"), u(self.n_ff))
            .kv(&format!("{p}.attention.head_count"), u(self.n_head))
            .kv(&format!("{p}.attention.head_count_kv"), u(self.n_kv))
            .kv(&format!("{p}.attention.key_length"), u(self.head_dim))
            .kv(&format!("{p}.attention.value_length"), u(self.head_dim))
            .kv(
                &format!("{p}.attention.layer_norm_rms_epsilon"),
                Value::F32(self.eps),
            )
            .kv(&format!("{p}.rope.freq_base"), Value::F32(self.theta))
            .kv(&format!("{p}.context_length"), u(128))
    }

    /// The GGUF bytes with every matrix stored as `ty` (norms stay F32).
    fn gguf(&self, seed: u64, ty: GgmlType) -> Vec<u8> {
        let mut b = self.builder();
        for (name, rows, cols, v) in self.weights(seed) {
            let is_norm = rows == 1;
            if is_norm {
                b = b.tensor(&name, &[cols as u64], GgmlType::F32, f32_bytes(&v));
            } else if ty == GgmlType::F32 {
                b = b.tensor(&name, &[cols as u64, rows as u64], ty, f32_bytes(&v));
            } else if ty == GgmlType::Q4_0 {
                b = b.tensor(&name, &[cols as u64, rows as u64], ty, quantize_q4_0(&v));
            } else {
                b = b.tensor(&name, &[cols as u64, rows as u64], ty, quantize_q8_0(&v));
            }
        }
        b.build()
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A plain Q8_0 quantiser (scale = max|x| / 127, round to nearest).
fn quantize_q8_0(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for blk in v.as_chunks::<32>().0 {
        let amax = blk.iter().fold(0f32, |m, x| m.max(x.abs()));
        let d = amax / 127.0;
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        out.extend(blk.iter().map(|x| (x * inv).round() as i8 as u8));
    }
    out
}

/// ggml's reference Q4_0 quantiser: `d = m / -8` with `m` the value of
/// largest magnitude, `q = min(15, trunc(x / d + 8.5))`.
fn quantize_q4_0(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for blk in v.as_chunks::<32>().0 {
        let (mut amax, mut max) = (0f32, 0f32);
        for &x in blk {
            if x.abs() > amax {
                amax = x.abs();
                max = x;
            }
        }
        let d = max / -8.0;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        let q = |x: f32| ((x * id + 8.5) as i8).min(15) as u8;
        out.extend((0..16).map(|j| q(blk[j]) | (q(blk[j + 16]) << 4)));
    }
    out
}

fn model(t: &Tiny, seed: u64, ty: GgmlType) -> Model {
    Model::from_bytes(t.gguf(seed, ty)).unwrap()
}

// ------------------------------------------------- the naive f64 reference

type Mat64 = Vec<Vec<f64>>;

struct Naive {
    t: Tiny,
    w: HashMap<String, (usize, usize, Vec<f64>)>,
}

impl Naive {
    fn new(t: &Tiny, weights: Vec<(String, usize, usize, Vec<f32>)>) -> Naive {
        let w = weights
            .into_iter()
            .map(|(n, r, c, v)| (n, (r, c, v.into_iter().map(f64::from).collect())))
            .collect();
        Naive { t: t.clone(), w }
    }

    fn matvec(&self, name: &str, x: &[f64]) -> Vec<f64> {
        let (rows, cols, v) = &self.w[name];
        assert_eq!(*cols, x.len(), "{name}");
        (0..*rows)
            .map(|r| (0..*cols).map(|c| v[r * cols + c] * x[c]).sum())
            .collect()
    }

    fn norm(&self, name: &str, x: &[f64]) -> Vec<f64> {
        let g = &self.w[name].2;
        let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let r = 1.0 / (ms + f64::from(self.t.eps)).sqrt();
        x.iter().zip(g).map(|(v, g)| g * (v * r)).collect()
    }

    /// RoPE of one head at `pos`, the Hugging Face way for NeoX (`x * cos +
    /// rotate_half(x) * sin` over the full vector) and by explicit pairs for
    /// the interleaved layout.
    fn rope(&self, x: &[f64], pos: usize) -> Vec<f64> {
        let d = x.len();
        let half = d / 2;
        let ang = |i: usize| pos as f64 * f64::from(self.t.theta).powf(-2.0 * i as f64 / d as f64);
        if self.t.arch == "qwen3" {
            let rot: Vec<f64> = x[half..]
                .iter()
                .map(|v| -v)
                .chain(x[..half].iter().copied())
                .collect();
            (0..d)
                .map(|j| x[j] * ang(j % half).cos() + rot[j] * ang(j % half).sin())
                .collect()
        } else {
            let mut out = vec![0.0; d];
            for i in 0..half {
                let (c, s) = (ang(i).cos(), ang(i).sin());
                out[2 * i] = x[2 * i] * c - x[2 * i + 1] * s;
                out[2 * i + 1] = x[2 * i] * s + x[2 * i + 1] * c;
            }
            out
        }
    }

    /// Logits at every position.
    fn forward(&self, tokens: &[u32]) -> Mat64 {
        let t = &self.t;
        let (hd, group) = (t.head_dim, t.n_head / t.n_kv);
        let embd = &self.w["token_embd.weight"];
        let mut x: Mat64 = tokens
            .iter()
            .map(|&tok| embd.2[tok as usize * embd.1..(tok as usize + 1) * embd.1].to_vec())
            .collect();
        for l in 0..t.n_layers {
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            let (mut qs, mut ks, mut vs) = (Vec::new(), Vec::new(), Vec::new());
            for (pos, xi) in x.iter().enumerate() {
                let h = self.norm(&n("attn_norm"), xi);
                let (q, k, v) = (
                    self.matvec(&n("attn_q"), &h),
                    self.matvec(&n("attn_k"), &h),
                    self.matvec(&n("attn_v"), &h),
                );
                let prep = |m: Vec<f64>, norm: &str| -> Vec<Vec<f64>> {
                    m.chunks(hd)
                        .map(|head| {
                            let head = if t.qk_norm() {
                                self.norm(&n(norm), head)
                            } else {
                                head.to_vec()
                            };
                            self.rope(&head, pos)
                        })
                        .collect()
                };
                qs.push(prep(q, "attn_q_norm"));
                ks.push(prep(k, "attn_k_norm"));
                vs.push(v.chunks(hd).map(<[f64]>::to_vec).collect::<Vec<_>>());
            }
            for i in 0..x.len() {
                let mut cat = Vec::new();
                for (h, qh) in qs[i].iter().enumerate() {
                    let kvh = h / group;
                    let mut s: Vec<f64> = (0..=i)
                        .map(|j| {
                            qh.iter().zip(&ks[j][kvh]).map(|(a, b)| a * b).sum::<f64>()
                                / (hd as f64).sqrt()
                        })
                        .collect();
                    let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    s.iter_mut().for_each(|v| *v = (*v - m).exp());
                    let z: f64 = s.iter().sum();
                    cat.extend((0..hd).map(|d| {
                        s.iter()
                            .zip(&vs)
                            .map(|(sj, vj)| sj / z * vj[kvh][d])
                            .sum::<f64>()
                    }));
                }
                let o = self.matvec(&n("attn_output"), &cat);
                x[i].iter_mut().zip(&o).for_each(|(a, b)| *a += b);
                let h = self.norm(&n("ffn_norm"), &x[i]);
                let (g, u) = (
                    self.matvec(&n("ffn_gate"), &h),
                    self.matvec(&n("ffn_up"), &h),
                );
                let act: Vec<f64> = g
                    .iter()
                    .zip(&u)
                    .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                    .collect();
                let d = self.matvec(&n("ffn_down"), &act);
                x[i].iter_mut().zip(&d).for_each(|(a, b)| *a += b);
            }
        }
        let head = if t.tied {
            "token_embd.weight"
        } else {
            "output.weight"
        };
        x.iter()
            .map(|xi| {
                let h = self.norm("output_norm.weight", xi);
                let (rows, _, v) = &self.w[head];
                (0..*rows)
                    .map(|r| {
                        v[r * h.len()..(r + 1) * h.len()]
                            .iter()
                            .zip(&h)
                            .map(|(a, b)| a * b)
                            .sum()
                    })
                    .collect()
            })
            .collect()
    }
}

fn nmse(got: &[f32], want: &[f64]) -> f64 {
    let num: f64 = got
        .iter()
        .zip(want)
        .map(|(&a, &b)| (f64::from(a) - b).powi(2))
        .sum();
    let den: f64 = want.iter().map(|b| b * b).sum();
    num / den
}

const PROMPT: [u32; 7] = [3, 17, 49, 0, 22, 22, 8];

// ------------------------------------------------------------------- tests

#[test]
fn qwen3_forward_matches_naive_f64() {
    let t = Tiny::qwen3();
    let m = model(&t, 7, GgmlType::F32);
    let naive = Naive::new(&t, t.weights(7));
    let mut cache = m.new_cache(16);
    let logits = m.forward(&mut cache, &PROMPT, LogitsAt::All, None).unwrap();
    let want = naive.forward(&PROMPT);
    for (i, w) in want.iter().enumerate() {
        let e = nmse(&logits[i * t.vocab..(i + 1) * t.vocab], w);
        assert!(e < 1e-11, "position {i}: nmse {e}");
    }
}

#[test]
fn llama_forward_matches_naive_f64_with_untied_head() {
    let t = Tiny {
        tied: false,
        ..Tiny::llama()
    };
    let m = model(&t, 11, GgmlType::F32);
    assert!(!m.tied_head());
    let naive = Naive::new(&t, t.weights(11));
    let mut cache = m.new_cache(16);
    let logits = m.forward(&mut cache, &PROMPT, LogitsAt::All, None).unwrap();
    for (i, w) in naive.forward(&PROMPT).iter().enumerate() {
        let e = nmse(&logits[i * t.vocab..(i + 1) * t.vocab], w);
        assert!(e < 1e-11, "position {i}: nmse {e}");
    }
}

#[test]
fn config_is_read_from_metadata() {
    let m = model(&Tiny::qwen3(), 1, GgmlType::F32);
    let c = m.config();
    assert_eq!(
        (c.n_layers, c.n_embd, c.n_ff, c.n_head, c.n_kv_head),
        (2, 32, 64, 4, 2)
    );
    assert_eq!((c.head_dim, c.n_rot, c.vocab), (16, 16, 50));
    assert_eq!(c.rope, RopeKind::Neox);
    assert!(c.qk_norm && m.tied_head());
    assert_eq!(c.rope_theta, 1_000_000.0);
    let c = model(&Tiny::llama(), 1, GgmlType::F32).config().clone();
    assert_eq!(c.rope, RopeKind::Norm);
    assert!(!c.qk_norm);
}

#[test]
fn incremental_decode_equals_prefill_bit_for_bit() {
    let t = Tiny::qwen3();
    let m = model(&t, 3, GgmlType::F32);
    let mut c1 = m.new_cache(16);
    let all = m.forward(&mut c1, &PROMPT, LogitsAt::All, None).unwrap();
    let mut c2 = m.new_cache(16);
    let mut one_by_one = Vec::new();
    for &tok in &PROMPT {
        one_by_one.extend(m.forward(&mut c2, &[tok], LogitsAt::Last, None).unwrap());
    }
    assert_eq!(all, one_by_one);
    // Prefill in two chunks.
    let mut c3 = m.new_cache(16);
    let mut chunked = m
        .forward(&mut c3, &PROMPT[..3], LogitsAt::All, None)
        .unwrap();
    chunked.extend(
        m.forward(&mut c3, &PROMPT[3..], LogitsAt::All, None)
            .unwrap(),
    );
    assert_eq!(all, chunked);
    assert_eq!(c3.len(), PROMPT.len());
}

#[test]
fn thread_count_does_not_change_a_bit() {
    let t = Tiny::qwen3();
    let mut m = model(&t, 5, GgmlType::F32);
    let mut cache = m.new_cache(16);
    let one = m.forward(&mut cache, &PROMPT, LogitsAt::All, None).unwrap();
    m.set_threads(3);
    m.par_min_macs = 0; // force the parallel paths on this tiny model
    let mut cache = m.new_cache(16);
    let three = m.forward(&mut cache, &PROMPT, LogitsAt::All, None).unwrap();
    assert_eq!(one, three);
    let mut c = m.new_cache(16);
    m.forward(&mut c, &PROMPT, LogitsAt::None, None).unwrap();
    let step = m.forward(&mut c, &[9], LogitsAt::Last, None).unwrap();
    m.set_threads(1);
    let mut c = m.new_cache(16);
    m.forward(&mut c, &PROMPT, LogitsAt::None, None).unwrap();
    assert_eq!(step, m.forward(&mut c, &[9], LogitsAt::Last, None).unwrap());
}

#[test]
fn q8_0_weights_equal_forward_on_the_dequantised_f32_weights() {
    let t = Tiny::qwen3();
    // The F32 model that holds exactly the values the Q8_0 file decodes to.
    let mut b = t.builder();
    for (name, rows, cols, v) in t.weights(13) {
        if rows == 1 {
            b = b.tensor(&name, &[cols as u64], GgmlType::F32, f32_bytes(&v));
        } else {
            let mut deq = vec![0f32; v.len()];
            dequantize(GgmlType::Q8_0, &quantize_q8_0(&v), &mut deq).unwrap();
            b = b.tensor(
                &name,
                &[cols as u64, rows as u64],
                GgmlType::F32,
                f32_bytes(&deq),
            );
        }
    }
    let f32_model = Model::from_bytes(b.build()).unwrap();
    let q_model = model(&t, 13, GgmlType::Q8_0);
    let (mut c1, mut c2) = (f32_model.new_cache(16), q_model.new_cache(16));
    let a = f32_model
        .forward(&mut c1, &PROMPT, LogitsAt::All, None)
        .unwrap();
    let q = q_model
        .forward(&mut c2, &PROMPT, LogitsAt::All, None)
        .unwrap();
    assert_eq!(a, q);
    // And Q8_0 stays close to the unquantised model.
    let orig = model(&t, 13, GgmlType::F32);
    let mut c3 = orig.new_cache(16);
    let o = orig.forward(&mut c3, &PROMPT, LogitsAt::All, None).unwrap();
    let want: Vec<f64> = o.iter().map(|&v| f64::from(v)).collect();
    assert!(nmse(&q, &want) < 1e-3);
}

#[test]
fn taps_have_the_documented_shapes() {
    let t = Tiny::qwen3();
    let m = model(&t, 2, GgmlType::F32);
    let mut cache = m.new_cache(16);
    let mut taps = Taps::default();
    m.forward(&mut cache, &PROMPT, LogitsAt::None, Some(&mut taps))
        .unwrap();
    let n = PROMPT.len() * t.n_embd;
    assert_eq!(taps.embed.len(), n);
    assert_eq!(taps.layers.len(), t.n_layers);
    assert!(taps.layers.iter().all(|l| l.len() == n));
    assert_eq!(taps.final_norm.len(), n);
    // The embed tap really is the embedding rows.
    let w = t.weights(2);
    let embd = &w[0].3;
    assert_eq!(&taps.embed[..t.n_embd], &embd[3 * t.n_embd..4 * t.n_embd]);
}

#[test]
fn greedy_continue_equals_a_manual_loop() {
    let t = Tiny::qwen3();
    let m = model(&t, 4, GgmlType::F32);
    let mut cache = m.new_cache(32);
    let last = m
        .forward(&mut cache, &PROMPT, LogitsAt::Last, None)
        .unwrap();
    let steps = greedy_continue(&m, &mut cache, &last, 6, 3).unwrap();
    let mut ids = PROMPT.to_vec();
    for s in &steps {
        let mut c = m.new_cache(32);
        let l = m.forward(&mut c, &ids, LogitsAt::Last, None).unwrap();
        assert_eq!(s.token as usize, argmax(&l).unwrap());
        assert_eq!(s.top, top_k(&l, 3));
        assert_eq!(s.top[0].0, s.token);
        ids.push(s.token);
    }
}

#[test]
fn errors_are_reported_not_panicked() {
    let t = Tiny::qwen3();
    let m = model(&t, 1, GgmlType::F32);
    let mut cache = m.new_cache(4);
    assert!(matches!(
        m.forward(&mut cache, &[], LogitsAt::Last, None),
        Err(Error::EmptyInput)
    ));
    assert!(matches!(
        m.forward(&mut cache, &[50], LogitsAt::Last, None),
        Err(Error::TokenOutOfRange {
            token: 50,
            vocab: 50
        })
    ));
    assert!(matches!(
        m.forward(&mut cache, &[1, 2, 3, 4, 5], LogitsAt::Last, None),
        Err(Error::ContextFull {
            needed: 5,
            capacity: 4
        })
    ));
    assert!(cache.is_empty(), "a failed call must not advance the cache");
    m.forward(&mut cache, &[1, 2, 3, 4], LogitsAt::None, None)
        .unwrap();
    assert!(matches!(
        m.forward(&mut cache, &[1], LogitsAt::Last, None),
        Err(Error::ContextFull { .. })
    ));
    cache.truncate(2);
    m.forward(&mut cache, &[1], LogitsAt::Last, None).unwrap();
}

#[test]
fn bad_models_are_rejected() {
    let t = Tiny::qwen3();
    // Unknown architecture.
    let b = GgufBuilder::new().kv("general.architecture", Value::Str("gpt2".into()));
    assert!(matches!(
        Model::from_bytes(b.build()),
        Err(Error::UnsupportedArch(_))
    ));
    // Missing tensor.
    let mut b = t.builder();
    for (name, rows, cols, v) in t.weights(1) {
        if name != "blk.1.ffn_up.weight" {
            let dims = if rows == 1 {
                vec![cols as u64]
            } else {
                vec![cols as u64, rows as u64]
            };
            b = b.tensor(&name, &dims, GgmlType::F32, f32_bytes(&v));
        }
    }
    assert!(
        matches!(Model::from_bytes(b.build()), Err(Error::MissingTensor(n)) if n == "blk.1.ffn_up.weight")
    );
    // Wrong shape (a transposed matrix).
    let mut b = t.builder();
    for (name, rows, cols, v) in t.weights(1) {
        let dims = if name == "blk.0.attn_q.weight" {
            vec![rows as u64, cols as u64]
        } else if rows == 1 {
            vec![cols as u64]
        } else {
            vec![cols as u64, rows as u64]
        };
        b = b.tensor(&name, &dims, GgmlType::F32, f32_bytes(&v));
    }
    assert!(matches!(
        Model::from_bytes(b.build()),
        Err(Error::BadTensor { .. })
    ));
    // Features the forward pass does not implement.
    for (key, val) in [
        ("qwen3.rope.scaling.type", Value::Str("yarn".into())),
        ("qwen3.attention.sliding_window", Value::U32(64)),
        ("qwen3.expert_count", Value::U32(8)),
    ] {
        let mut b = t.builder().kv(key, val);
        for (name, rows, cols, v) in t.weights(1) {
            let dims = if rows == 1 {
                vec![cols as u64]
            } else {
                vec![cols as u64, rows as u64]
            };
            b = b.tensor(&name, &dims, GgmlType::F32, f32_bytes(&v));
        }
        assert!(
            matches!(Model::from_bytes(b.build()), Err(Error::BadConfig(_))),
            "{key}"
        );
    }
}

// --------------------------------------------------------------------- ops

#[test]
fn dot_matches_a_plain_sum() {
    for n in [0usize, 1, 7, 8, 9, 31, 128, 131] {
        let a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).cos()).collect();
        let want: f64 = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        assert!((f64::from(dot(&a, &b)) - want).abs() < 1e-4, "n={n}");
    }
}

#[test]
fn rmsnorm_softmax_silu_known_values() {
    let mut out = [0f32; 3];
    rmsnorm(&mut out, &[3.0, 0.0, 4.0], &[1.0, 2.0, 0.5], 0.0);
    let r = (25.0f64 / 3.0).sqrt();
    assert!((f64::from(out[0]) - 3.0 / r).abs() < 1e-6);
    assert_eq!(out[1], 0.0);
    assert!((f64::from(out[2]) - 0.5 * 4.0 / r).abs() < 1e-6);
    let mut s = [1.0f32, 2.0, 3.0, 1000.0];
    softmax(&mut s);
    assert!((s.iter().sum::<f32>() - 1.0).abs() < 1e-6 && s[3] > 0.999);
    assert_eq!(silu(0.0), 0.0);
    assert!((silu(20.0) - 20.0).abs() < 1e-6 && silu(-20.0).abs() < 1e-6);
    assert!((silu(1.0) - 0.731_058_6).abs() < 1e-6);
}

#[test]
fn rope_layouts_rotate_the_right_pairs() {
    // Position 0: identity. Position p, frequency 1 (i = 0): a plain rotation.
    let table = RopeTable::new(10_000.0, 4, 0, 3);
    let (c0, s0) = table.row(0);
    assert!(c0.iter().all(|&c| c == 1.0) && s0.iter().all(|&s| s == 0.0));
    let (c2, s2) = table.row(2);
    let ang = 2.0f64; // position 2 * frequency 10000^0
    assert!(
        (f64::from(c2[0]) - ang.cos()).abs() < 1e-6 && (f64::from(s2[0]) - ang.sin()).abs() < 1e-6
    );
    // NeoX pairs (0,2) and (1,3); the interleaved layout pairs (0,1) and (2,3).
    let mut neox = [1.0f32, 0.0, 0.0, 0.0];
    rope(RopeKind::Neox, &mut neox, c2, s2);
    assert!((f64::from(neox[0]) - ang.cos()).abs() < 1e-6);
    assert!((f64::from(neox[2]) - ang.sin()).abs() < 1e-6 && neox[1] == 0.0 && neox[3] == 0.0);
    let mut norm = [1.0f32, 0.0, 0.0, 0.0];
    rope(RopeKind::Norm, &mut norm, c2, s2);
    assert!((f64::from(norm[0]) - ang.cos()).abs() < 1e-6);
    assert!((f64::from(norm[1]) - ang.sin()).abs() < 1e-6 && norm[2] == 0.0 && norm[3] == 0.0);
}

#[test]
fn argmax_and_top_k_semantics() {
    assert_eq!(
        argmax(&[1.0, 5.0, 5.0, 2.0]).unwrap(),
        1,
        "first maximum on ties"
    );
    assert!(matches!(
        argmax(&[1.0, f32::NAN]),
        Err(Error::NonFinite { position: 1 })
    ));
    assert!(matches!(
        argmax(&[f32::INFINITY]),
        Err(Error::NonFinite { .. })
    ));
    let l = [0.5f32, 2.0, 2.0, -1.0, 3.0];
    assert_eq!(top_k(&l, 3), vec![(4, 3.0), (1, 2.0), (2, 2.0)]);
    assert_eq!(top_k(&l, 9).len(), 5);
    assert!(top_k(&l, 0).is_empty());
}

// ------------------------------------------- quantised numerics (M4)

fn quant_model(t: &Tiny, seed: u64, ty: GgmlType) -> Model {
    let mut m = model(t, seed, ty);
    m.set_numerics(Numerics::Quant);
    m
}

/// Every Q8_0/Q4_0 product of the quantised path equals, to f32 rounding,
/// the f64 product of the dequantised weights with the Q8_0-quantised
/// input: checks the row indexing, the batch transpose and the threads.
#[test]
fn quant_matmul_equals_f64_on_the_quantised_operands() {
    use pinfer_kernels::quant::{QK, quantize_row_q8_0};
    let t = Tiny::qwen3();
    for ty in [GgmlType::Q8_0, GgmlType::Q4_0] {
        let mut m = quant_model(&t, 21, ty);
        let w = m.layers[0].w_down;
        let (rows, cols) = (w.rows, w.cols);
        let mut deq = vec![0f32; rows * cols];
        dequantize(ty, m.mat_bytes(&w), &mut deq).unwrap();
        let n = 5;
        let mut rng = Rng(99);
        let x: Vec<f32> = (0..n * cols).map(|_| rng.next() * 3.0).collect();
        let mut want = vec![0f64; n * rows];
        for ti in 0..n {
            let (mut d, mut q) = (vec![0f32; cols / QK], vec![0i8; cols]);
            quantize_row_q8_0(&x[ti * cols..(ti + 1) * cols], &mut d, &mut q);
            for r in 0..rows {
                want[ti * rows + r] = (0..cols)
                    .map(|c| f64::from(deq[r * cols + c]) * f64::from(d[c / QK]) * f64::from(q[c]))
                    .sum();
            }
        }
        for threads in [1, 3] {
            m.set_threads(threads);
            m.par_min_macs = 0;
            let mut got = vec![0f32; n * rows];
            m.matmul(&w, &x, n, &mut got);
            for (g, wv) in got.iter().zip(&want) {
                assert!(
                    (f64::from(*g) - wv).abs() <= 1e-5 * (1.0 + wv.abs()),
                    "{ty}: {g} vs {wv}"
                );
            }
            let mut one = vec![0f32; rows];
            m.matmul(&w, &x[2 * cols..3 * cols], 1, &mut one);
            assert_eq!(
                one,
                got[2 * rows..3 * rows],
                "{ty}: t=1 differs from a batch row"
            );
        }
    }
}

#[test]
fn quant_numerics_stay_close_to_the_reference() {
    let t = Tiny::qwen3();
    for ty in [GgmlType::Q8_0, GgmlType::Q4_0] {
        let r = model(&t, 13, ty);
        let q = quant_model(&t, 13, ty);
        let mut cr = r.new_cache(16);
        let mut cq = q.new_cache(16);
        assert_eq!((cr.kv_type(), cq.kv_type()), (KvType::F32, KvType::F16));
        let lr = r.forward(&mut cr, &PROMPT, LogitsAt::All, None).unwrap();
        let lq = q.forward(&mut cq, &PROMPT, LogitsAt::All, None).unwrap();
        assert_ne!(lr, lq);
        let want: Vec<f64> = lr.iter().map(|&v| f64::from(v)).collect();
        let e = nmse(&lq, &want);
        assert!(e < 1e-3, "{ty}: nmse {e}");
    }
}

#[test]
fn quant_numerics_are_batch_and_thread_independent() {
    let t = Tiny::qwen3();
    let mut m = quant_model(&t, 3, GgmlType::Q4_0);
    let mut c1 = m.new_cache(16);
    let all = m.forward(&mut c1, &PROMPT, LogitsAt::All, None).unwrap();
    let mut c2 = m.new_cache(16);
    let mut one_by_one = Vec::new();
    for &tok in &PROMPT {
        one_by_one.extend(m.forward(&mut c2, &[tok], LogitsAt::Last, None).unwrap());
    }
    assert_eq!(all, one_by_one);
    m.set_threads(3);
    m.par_min_macs = 0;
    let mut c3 = m.new_cache(16);
    let three = m.forward(&mut c3, &PROMPT, LogitsAt::All, None).unwrap();
    assert_eq!(all, three);
}

#[test]
fn quant_numerics_leave_f32_weights_on_the_reference_products() {
    let t = Tiny::qwen3();
    let r = model(&t, 8, GgmlType::F32);
    let q = quant_model(&t, 8, GgmlType::F32);
    let mut cr = r.new_cache(16);
    let mut cq = q.new_cache_typed(16, KvType::F32);
    let lr = r.forward(&mut cr, &PROMPT, LogitsAt::All, None).unwrap();
    let lq = q.forward(&mut cq, &PROMPT, LogitsAt::All, None).unwrap();
    assert_eq!(lr, lq);
}

#[test]
fn f16_cache_is_close_to_f32_and_rounds_to_nearest_even() {
    let t = Tiny::qwen3();
    let m = model(&t, 6, GgmlType::F32);
    let mut c32 = m.new_cache(16);
    let mut c16 = m.new_cache_typed(16, KvType::F16);
    let a = m.forward(&mut c32, &PROMPT, LogitsAt::All, None).unwrap();
    let b = m.forward(&mut c16, &PROMPT, LogitsAt::All, None).unwrap();
    assert_ne!(a, b);
    let want: Vec<f64> = a.iter().map(|&v| f64::from(v)).collect();
    let e = nmse(&b, &want);
    assert!(e < 1e-5, "nmse {e}");
    // Store and read back one row: values are f16(x) with ties to even.
    let mut c = m.new_cache_typed(2, KvType::F16);
    let kv_dim = m.config().kv_dim();
    // 1 + 2^-11 is halfway between two f16 values: ties to even gives 1.
    let mut k = vec![1.0 + 2f32.powi(-11); kv_dim];
    k[1] = 1.0 + 3.0 * 2f32.powi(-11); // ties to even rounds up
    let v = vec![65504.0f32; kv_dim];
    c.put(0, 0, &k, &v);
    match c.layer(0) {
        crate::cache::KvLayer::F16(kc, vc) => {
            assert_eq!(half::f16::from_bits(kc[0]).to_f32(), 1.0);
            assert_eq!(half::f16::from_bits(kc[1]).to_f32(), 1.0 + 2f32.powi(-9));
            assert_eq!(half::f16::from_bits(vc[0]).to_f32(), 65504.0);
        }
        crate::cache::KvLayer::F32(..) => panic!("expected an f16 cache"),
    }
}

#[test]
fn trailing_unit_dims_are_ignored() {
    use crate::config::shape;
    assert_eq!(shape(&[1024, 151936, 1, 1]), &[1024, 151936]);
    assert_eq!(shape(&[1024, 1, 1, 1]), &[1024]);
    assert_eq!(shape(&[1, 1]), &[1]);
    assert_eq!(shape(&[3, 1, 2]), &[3, 1, 2]);
}

// -------------------------------------------- repacked weights (M5)

/// Logits of a whole-prompt pass and of one decode step after it.
fn prompt_and_step(m: &Model) -> (Vec<u32>, Vec<u32>) {
    let mut c = m.new_cache(16);
    let all = m.forward(&mut c, &PROMPT, LogitsAt::All, None).unwrap();
    let step = m.forward(&mut c, &[9], LogitsAt::Last, None).unwrap();
    (bits(&all), bits(&step))
}

/// Repacking changes where the weights are read from, never a result: in
/// quantised numerics (the packed kernels) and in reference numerics (rows
/// unpacked again), for Q8_0 and Q4_0, tied and untied heads, any thread
/// count and any fused weight layout.
#[test]
fn repack_does_not_change_a_bit() {
    let untied = Tiny {
        tied: false,
        ..Tiny::qwen3()
    };
    let layouts = [
        Fusions::NONE,
        Fusions {
            qkv: true,
            ..Fusions::NONE
        },
        Fusions {
            gate_up: true,
            ..Fusions::NONE
        },
        Fusions::ALL,
    ];
    for ty in [GgmlType::Q8_0, GgmlType::Q4_0] {
        for t in [Tiny::qwen3(), untied.clone(), Tiny::llama()] {
            for numerics in [Numerics::Quant, Numerics::Reference] {
                for f in layouts {
                    let mut m = model(&t, 17, ty);
                    m.set_numerics(numerics);
                    let want = prompt_and_step(&m);
                    m.repack_with(f).unwrap();
                    // A fused layout is one array for q, k, v (or gate, up).
                    let arrays = 7 * t.n_layers + 1 + usize::from(!t.tied)
                        - if f.qkv { 2 * t.n_layers } else { 0 }
                        - if f.gate_up { t.n_layers } else { 0 };
                    assert_eq!(m.repacked_matrices(), arrays, "{ty} {f}");
                    assert!(m.src.bytes().is_empty(), "the source was not released");
                    assert_eq!(want, prompt_and_step(&m), "{ty} {f}");
                    m.set_threads(3);
                    m.set_pinning(true);
                    m.par_min_macs = 0;
                    assert_eq!(want, prompt_and_step(&m), "{ty} {f} threads");
                    // A second call has nothing left to do.
                    m.repack_with(f).unwrap();
                    assert_eq!(m.repacked_matrices(), arrays);
                }
            }
        }
    }
}

/// Matrices of other types stay in the source, which is then kept.
#[test]
fn repack_leaves_other_types_in_the_source() {
    let t = Tiny::qwen3();
    let mut m = quant_model(&t, 4, GgmlType::F32);
    let want = prompt_and_step(&m);
    m.repack_with(Fusions::ALL).unwrap();
    assert_eq!(m.repacked_matrices(), 0);
    assert!(!m.src.bytes().is_empty());
    assert_eq!(want, prompt_and_step(&m));
}

// ------------------------------------------------ decode path and fusions (M6)

/// A prompt, then single-token steps (the decode path), as last-position
/// logits.
fn decode_run(m: &Model) -> Vec<Vec<u32>> {
    let mut c = m.new_cache(32);
    let mut out = vec![m.forward(&mut c, &PROMPT, LogitsAt::Last, None).unwrap()];
    for tok in [9u32, 3, 7, 5, 1] {
        out.push(m.forward(&mut c, &[tok], LogitsAt::Last, None).unwrap());
    }
    out.iter().map(|v| bits(v)).collect()
}

fn fusion_subsets() -> Vec<Fusions> {
    (0..32u32)
        .map(|b| Fusions {
            norm_quant: b & 1 != 0,
            qkv: b & 2 != 0,
            gate_up: b & 4 != 0,
            rope_kv: b & 8 != 0,
            head: b & 16 != 0,
        })
        .collect()
}

/// The decode fast path, with every subset of the fusions, one thread or
/// several, produces the logits of the general forward pass bit for bit.
#[test]
fn decode_path_equals_the_general_pass_for_every_fusion_subset() {
    let untied = Tiny {
        tied: false,
        ..Tiny::qwen3()
    };
    for ty in [GgmlType::Q8_0, GgmlType::Q4_0] {
        for t in [Tiny::qwen3(), untied.clone(), Tiny::llama()] {
            let mut reference = model(&t, 23, ty);
            reference.set_numerics(Numerics::Quant);
            assert!(!reference.decode_fast());
            let want = decode_run(&reference);
            for f in fusion_subsets() {
                let mut m = model(&t, 23, ty);
                m.set_numerics(Numerics::Quant);
                m.repack_with(f).unwrap();
                assert!(m.decode_fast(), "{ty} {f}");
                assert_eq!(want, decode_run(&m), "{ty} {f}");
                m.set_threads(3);
                m.par_min_macs = 0;
                assert_eq!(want, decode_run(&m), "{ty} {f} threads");
                // And the general pass on the same repacked weights.
                m.set_decode_fast(false);
                assert_eq!(want, decode_run(&m), "{ty} {f} general");
            }
        }
    }
}

/// Generating a token uses the decode threads for every product, and only
/// them, whichever fusions are on; a prompt uses the general threads. (The
/// attention output projection and the head once ignored the setting.)
#[test]
fn decode_threads_apply_to_every_job() {
    use crate::GemmCfg;
    use crate::forward::MAX_JOB_THREADS;
    use crate::prefill::LAST_ACTIVE;
    let untied = Tiny {
        tied: false,
        ..Tiny::qwen3()
    };
    // From one token on, a generated token's products take the GEMM too.
    for min_tokens in [GemmCfg::default().min_tokens, 1] {
        for f in fusion_subsets() {
            let mut m = quant_model(&untied, 23, GgmlType::Q8_0);
            m.repack_with(f).unwrap();
            m.set_gemm(GemmCfg {
                min_tokens,
                ..m.gemm()
            });
            m.par_min_macs = 0;
            let want = decode_run(&m);
            for (general, decode) in [(4, 1), (4, 2), (1, 3)] {
                m.set_threads(general);
                m.set_decode_threads(Some(decode));
                let label = format!("{f} -t {general} decode {decode} min {min_tokens}");
                assert_eq!(want, decode_run(&m), "{label}");
                let mut c = m.new_cache(32);
                let max = |job: &mut dyn FnMut()| {
                    MAX_JOB_THREADS.set(0);
                    job();
                    MAX_JOB_THREADS.get()
                };
                let prompt = max(&mut || {
                    m.forward(&mut c, &PROMPT, LogitsAt::Last, None).unwrap();
                });
                assert_eq!(prompt, general, "prompt, {label}");
                let token = max(&mut || {
                    m.forward(&mut c, &[9], LogitsAt::Last, None).unwrap();
                });
                assert_eq!(token, decode, "token, {label}");
                assert!(LAST_ACTIVE.get() <= decode, "attention, {label}");
                let greedy = max(&mut || {
                    m.forward_topk(&mut c, &[3], 1).unwrap();
                });
                assert_eq!(greedy, decode, "greedy, {label}");
            }
        }
    }
}

/// The cache's memory order never shows in the output: a prompt in chunks,
/// then generated tokens up to a full cache, gives the bits of the general
/// pass fed one token at a time. For caches of other capacities, copied,
/// shortened and reused ones, both storage types, and 8 KV heads split 3/3/2.
#[test]
fn cache_state_never_changes_a_bit() {
    use crate::cache::{KvCache, KvType};
    const FULL: usize = 75;
    const PROMPT_LEN: usize = 67;
    let t = Tiny {
        n_head: 16,
        n_kv: 8,
        ..Tiny::qwen3()
    };
    let toks: Vec<u32> = (0..FULL).map(|i| ((i * 17 + 5) % t.vocab) as u32).collect();
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let step = |m: &Model, c: &mut KvCache, x: &[u32]| {
        bits(m.forward(c, x, LogitsAt::Last, None).unwrap())
    };
    // The prompt in chunks of 32, then the rest one by one, to a full cache.
    let run = |m: &Model, c: &mut KvCache, toks: &[u32]| {
        let mut out = Vec::new();
        for x in toks[..PROMPT_LEN].chunks(32) {
            out = vec![step(m, c, x)];
        }
        for x in toks[PROMPT_LEN..].chunks(1) {
            out.push(step(m, c, x));
        }
        out
    };
    for kv in [KvType::F32, KvType::F16] {
        let reference = quant_model(&t, 41, GgmlType::Q8_0);
        assert!(!reference.decode_fast());
        let mut c = KvCache::with_type(&reference.cfg, FULL, kv);
        let all: Vec<_> = toks
            .chunks(1)
            .map(|x| step(&reference, &mut c, x))
            .collect();
        let want = all[PROMPT_LEN - 1..].to_vec();

        for threads in [1, 3, 4] {
            let mut m = quant_model(&t, 41, GgmlType::Q8_0);
            m.repack_with(Fusions::ALL).unwrap();
            m.set_threads(threads);
            m.par_min_macs = 0;
            let new = |cap| KvCache::with_type(&m.cfg, cap, kv);

            let mut exact = new(FULL);
            assert_eq!(want, run(&m, &mut exact, &toks), "T={threads}");
            assert!(m.forward(&mut exact, &[1], LogitsAt::Last, None).is_err());

            // Another capacity, holding another text first.
            let mut c = new(FULL + 21);
            let other: Vec<u32> = toks.iter().map(|x| (x + 7) % t.vocab as u32).collect();
            assert_ne!(want, run(&m, &mut c, &other));
            c.clear();
            assert_eq!(want, run(&m, &mut c, &toks), "reused, T={threads}");

            // Shortened, then the same tokens again.
            c.truncate(PROMPT_LEN);
            let mut copy = c.clone();
            for c in [&mut c, &mut copy] {
                for (i, x) in toks[PROMPT_LEN..].chunks(1).enumerate() {
                    assert_eq!(want[i + 1], step(&m, c, x), "token {i}, T={threads}");
                }
            }
        }
    }
}

/// A generated token's attention is split over the KV heads, so it runs on
/// more than one thread. (It was once handed to the pool as a single chunk.)
#[test]
fn generation_attention_uses_the_threads() {
    use crate::prefill::LAST_ACTIVE;
    let mut m = quant_model(&Tiny::qwen3(), 23, GgmlType::Q8_0);
    m.repack_with(Fusions::ALL).unwrap();
    assert!(m.decode_fast());
    m.par_min_macs = 0;
    let n_kv = m.cfg.n_kv_head;
    assert!(n_kv > 1);
    for threads in [1, 2, 4] {
        m.set_threads(threads);
        let mut c = m.new_cache(16);
        m.forward(&mut c, &PROMPT, LogitsAt::None, None).unwrap();
        LAST_ACTIVE.set(0);
        m.forward(&mut c, &[9], LogitsAt::Last, None).unwrap();
        assert_eq!(LAST_ACTIVE.get(), threads.min(n_kv));
    }
}

/// `forward_topk`, streaming or not, equals the top-k of the logits.
#[test]
fn forward_topk_equals_top_k_of_the_logits() {
    for ty in [GgmlType::Q8_0, GgmlType::Q4_0] {
        let t = Tiny {
            tied: false,
            ..Tiny::qwen3()
        };
        for head in [false, true] {
            for threads in [1, 3] {
                let mut m = model(&t, 29, ty);
                m.set_numerics(Numerics::Quant);
                m.repack_with(Fusions {
                    head,
                    ..Fusions::NONE
                })
                .unwrap();
                m.set_threads(threads);
                m.par_min_macs = 0;
                for k in [1usize, 3, 50] {
                    let (mut ca, mut cb) = (m.new_cache(32), m.new_cache(32));
                    m.forward(&mut ca, &PROMPT, LogitsAt::Last, None).unwrap();
                    m.forward_topk(&mut cb, &PROMPT, k).unwrap();
                    for tok in [9u32, 3, 7, 5, 1] {
                        let logits = m.forward(&mut ca, &[tok], LogitsAt::Last, None).unwrap();
                        let got = m.forward_topk(&mut cb, &[tok], k).unwrap();
                        assert_eq!(top_k(&logits, k), got, "{ty} head {head} k {k}");
                    }
                }
            }
        }
    }
}

#[test]
fn skewed_worker_starts_do_not_change_the_product() {
    use crate::SyntheticGemv;
    use pinfer_gguf::GgmlType;
    // 1000 rows is not a multiple of the threads' slices, so the wrap-around
    // starts land at different offsets in every slice.
    for ty in [GgmlType::Q8_0, GgmlType::Q4_0] {
        let mut w = SyntheticGemv::new(ty, 1000, 256).unwrap();
        let x: Vec<f32> = (0..256).map(|i| (i % 13) as f32 * 0.3 - 1.7).collect();
        let mut want = vec![0f32; 1000];
        w.set_threads(1, false);
        w.run(&x, &mut want);
        for threads in [2, 3, 4] {
            w.set_threads(threads, false);
            for skew in [0, 1, 3] {
                crate::set_skew_pages(skew);
                let mut got = vec![0f32; 1000];
                w.run(&x, &mut got);
                assert_eq!(got, want, "{ty:?} T={threads} skew={skew}");
            }
        }
    }
    crate::set_skew_pages(0);
}

// ------------------------------------------------- prefill GEMM (M7)

/// A prompt, a second prefill call after it (keys before the call), then
/// three single-token steps.
fn prefill_and_steps(m: &Model, prompt: &[u32]) -> Vec<Vec<u32>> {
    let mut c = m.new_cache(48);
    let mut out = vec![m.forward(&mut c, prompt, LogitsAt::All, None).unwrap()];
    out.push(
        m.forward(&mut c, &prompt[..5], LogitsAt::All, None)
            .unwrap(),
    );
    for tok in [4, 41, 4] {
        out.push(m.forward(&mut c, &[tok], LogitsAt::Last, None).unwrap());
    }
    out.iter().map(|v| bits(v)).collect()
}

/// The prefill GEMM gives the GEMV's bits (`min_tokens: 0`) for every
/// blocking, thread grid and thread count, for Q8_0 and Q4_0, plain and
/// fused layouts, with several blocks per row (`kc` below and above the row
/// length), ragged groups and ragged panels; and decode on fewer threads
/// than prefill changes nothing either.
#[test]
fn prefill_gemm_equals_the_gemv_bit_for_bit() {
    use crate::{Blocking, GemmCfg};
    let t = Tiny {
        n_embd: 96,
        n_ff: 160,
        head_dim: 24,
        ..Tiny::qwen3()
    };
    let prompt: Vec<u32> = (0..19).map(|i| (i * 7 + 3) % 50).collect();
    let b = |gm, pn, nc, kc| Blocking { gm, pn, nc, kc };
    let blockings = [
        Blocking::DEFAULT,
        b(1, 2, 64, 64),
        b(1, 1, 4, 1),
        b(3, 2, 8, 2),
        b(2, 2, 12, 64),
        b(3, 1, 64, 3),
        b(1, 2, 5, 4),
    ];
    let grids = [
        (1, None),
        (3, None),
        (4, Some((2, 2))),
        (3, Some((1, 3))),
        (2, Some((5, 1))),
    ];
    for ty in [GgmlType::Q8_0, GgmlType::Q4_0] {
        for f in [Fusions::NONE, Fusions::ALL] {
            let mut m = quant_model(&t, 23, ty);
            m.repack_with(f).unwrap();
            m.set_gemm(GemmCfg {
                min_tokens: 0,
                ..GemmCfg::DEFAULT
            });
            let want = prefill_and_steps(&m, &prompt);
            m.par_min_macs = 0;
            for blocking in blockings {
                for (threads, grid) in grids {
                    m.set_threads(threads);
                    m.set_gemm(GemmCfg {
                        min_tokens: 2,
                        blocking,
                        grid,
                    });
                    let got = prefill_and_steps(&m, &prompt);
                    assert_eq!(want, got, "{ty} {f} {blocking:?} T={threads} {grid:?}");
                }
            }
            m.set_gemm(GemmCfg::DEFAULT);
            for (threads, decode) in [(4, Some(2)), (2, Some(4)), (3, Some(1)), (3, None)] {
                m.set_threads(threads);
                m.set_decode_threads(decode);
                assert_eq!(m.decode_threads(), decode.unwrap_or(threads));
                assert_eq!(
                    want,
                    prefill_and_steps(&m, &prompt),
                    "{ty} {f} T={threads} decode {decode:?}"
                );
            }
        }
    }
}

/// The steps between the products (norms, RoPE, cache write, residuals,
/// SiLU) split their rows over the threads: the same logits and the same
/// cache for any thread count, both cache types, more threads than rows, and
/// a second call that starts past position 0.
#[test]
fn row_steps_are_thread_independent_bit_for_bit() {
    use crate::KvType;
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let long: Vec<u32> = (0..13).map(|i| (i * 7 + 3) % 50).collect();
    for t in [Tiny::qwen3(), Tiny::llama()] {
        let mut m = model(&t, 31, GgmlType::F32);
        for kv in [KvType::F32, KvType::F16] {
            let mut want = None;
            for threads in [1, 2, 3, 4, 7] {
                m.set_threads(threads);
                m.par_min_macs = if threads == 1 { usize::MAX } else { 0 };
                let mut c = m.new_cache_typed(32, kv);
                let mut got = Vec::new();
                for call in [&long[..], &long[..5], &long[..2]] {
                    let out = m.forward(&mut c, call, LogitsAt::All, None).unwrap();
                    got.push(bits(&out));
                }
                for li in 0..m.cfg.n_layers {
                    match c.layer(li) {
                        crate::cache::KvLayer::F32(k, v) => got.extend([bits(k), bits(v)]),
                        crate::cache::KvLayer::F16(k, v) => {
                            got.extend([k, v].map(|x| x.iter().map(|&h| u32::from(h)).collect()));
                        }
                    }
                }
                assert_eq!(
                    want.get_or_insert_with(|| got.clone()),
                    &got,
                    "{kv:?} T={threads}"
                );
            }
        }
    }
}

/// The tiled prefill attention is `attend` with the loops interchanged: the
/// same bits for several row blocks, keys before the call, f32 and f16
/// caches, and any thread count.
#[test]
fn tiled_attention_equals_attend_bit_for_bit() {
    use crate::forward::{Attn, attend};
    use crate::prefill::attend_tiled;
    use half::f16;
    // (heads, queries per KV head, head size, keys before the call, rows):
    // whole and ragged tiles, key blocks and groups of four; head sizes with
    // a tail.
    for (n_head, group, hd, pos0, t) in [
        (6, 3, 24, 5, 37),
        (4, 2, 128, 0, 48),
        (4, 2, 32, 30, 35),
        (3, 1, 20, 17, 19),
        (4, 4, 9, 0, 2),
        (2, 2, 16, 15, 1),
        // A generated token in Qwen3-1.7B's shape: 8 KV heads, 3/3/2 on 3 threads.
        (16, 2, 128, 2048, 1),
    ] {
        let (q_dim, kv_dim) = (n_head * hd, n_head / group * hd);
        let n_keys_max = pos0 + t;
        let capacity = n_keys_max + 3;
        let mut s = 0x9E37_79B9u32;
        let mut val = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s % 2001) as f32 / 1000.0 - 1.0
        };
        let q: Vec<f32> = (0..t * q_dim).map(|_| val()).collect();
        let k: Vec<f32> = (0..n_keys_max * kv_dim).map(|_| val()).collect();
        let v: Vec<f32> = (0..n_keys_max * kv_dim).map(|_| val()).collect();
        let k16: Vec<u16> = k.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let v16: Vec<u16> = v.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let g = Attn {
            pos0,
            n_head,
            group,
            hd,
            q_dim,
            head_stride: capacity * hd,
            scale: 0.2,
        };
        // The cache's order, `[kv_head][position][head_dim]`, NaN past the keys.
        let cached = |x: &[f32]| {
            let mut c = vec![f32::NAN; capacity * kv_dim];
            for (p, row) in x.chunks_exact(kv_dim).enumerate() {
                for (h, head) in row.chunks_exact(hd).enumerate() {
                    c[(h * capacity + p) * hd..][..hd].copy_from_slice(head);
                }
            }
            c
        };
        let (kc, vc) = (cached(&k), cached(&v));
        let half =
            |x: &[f32]| -> Vec<u16> { x.iter().map(|&x| f16::from_f32(x).to_bits()).collect() };
        let (kc16, vc16) = (half(&kc), half(&vc));
        let mut want32 = vec![0f32; t * q_dim];
        attend(&g, &k, &v, &q, 0, &mut want32);
        let mut want16 = vec![0f32; t * q_dim];
        attend(&g, &k16, &v16, &q, 0, &mut want16);
        for threads in [1, 2, 3, 4] {
            let pool = pinfer_pool::Pool::new(threads, false);
            let mut got = vec![f32::NAN; t * q_dim];
            attend_tiled(&pool, threads, &g, &kc, &vc, &q, t, &mut got);
            assert_eq!(got, want32, "f32 T={threads}");
            let mut got = vec![f32::NAN; t * q_dim];
            attend_tiled(&pool, threads, &g, &kc16, &vc16, &q, t, &mut got);
            assert_eq!(got, want16, "f16 T={threads}");
        }
    }
}

/// `--repack-backing file:DIR`: the repacked weights move to a file mapping
/// with the same bytes, so prefill and decode give the same bits.
#[test]
fn file_backed_repacked_weights_give_the_same_bits() {
    let t = Tiny {
        n_embd: 96,
        n_ff: 160,
        head_dim: 24,
        ..Tiny::qwen3()
    };
    let prompt: Vec<u32> = (0..19).map(|i| (i * 5 + 1) % 50).collect();
    let dir = std::env::temp_dir().join(format!("pinfer-backing-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for ty in [GgmlType::Q8_0, GgmlType::Q4_0] {
        let mut m = quant_model(&t, 29, ty);
        m.repack_with(Fusions::ALL).unwrap();
        let want = prefill_and_steps(&m, &prompt);
        assert_eq!(m.file_backed_matrices(), 0);
        m.move_packed_to_files(&dir).unwrap();
        assert_eq!(m.file_backed_matrices(), m.repacked_matrices());
        assert_eq!(prefill_and_steps(&m, &prompt), want, "{ty}");
    }
    let left = std::fs::read_dir(&dir).unwrap().count();
    std::fs::remove_dir(&dir).unwrap();
    assert_eq!(left, 0, "the backing files are removed once mapped");
}

/// `gemv --layout/--mem`: the backing does not change the bits, and the
/// repacked and stored layouts agree (both keep the GEMV's block order).
#[test]
fn synthetic_gemv_layouts_and_backings_agree() {
    use crate::{GemvLayout, GemvMem, SyntheticGemv};
    let dir = std::env::temp_dir().join(format!("pinfer-gemv-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (rows, cols) = (52, 160);
    let x: Vec<f32> = (0..cols).map(|i| (i % 13) as f32 * 0.3 - 1.7).collect();
    for ty in [GgmlType::Q8_0, GgmlType::Q4_0] {
        let mut ys = Vec::new();
        for layout in [GemvLayout::Packed, GemvLayout::Stored] {
            for mem in [GemvMem::Anon, GemvMem::File(dir.clone())] {
                let mut w = SyntheticGemv::with(ty, rows, cols, layout, &mem).unwrap();
                w.set_threads(3, false);
                let mut y = vec![0f32; rows];
                w.run(&x, &mut y);
                ys.push((layout, mem, y));
            }
        }
        for (layout, mem, y) in &ys[1..] {
            assert_eq!(y, &ys[0].2, "{ty} {layout:?} {mem:?}");
        }
    }
    let left = std::fs::read_dir(&dir).unwrap().count();
    std::fs::remove_dir(&dir).unwrap();
    assert_eq!(left, 0);
}

/// With the `prof` feature, a prefill call is timed op by op: one "token"
/// per call, the GEMM products with their weight bytes and operations.
#[cfg(feature = "prof")]
#[test]
fn prefill_is_profiled_per_op() {
    let t = Tiny::qwen3();
    let mut m = quant_model(&t, 31, GgmlType::Q8_0);
    m.repack_with(Fusions::ALL).unwrap();
    let mut cache = m.new_cache(32);
    m.prof_reset();
    let prompt: Vec<u32> = (0..9).collect();
    m.forward(&mut cache, &prompt, LogitsAt::Last, None)
        .unwrap();
    let r = m.prof_report().unwrap();
    assert_eq!(r.tokens, 1);
    let op = |n: &str| r.ops.iter().find(|o| o.name == n).unwrap().clone();
    let layers = m.config().n_layers as u64;
    assert_eq!(op("quantize_panels").calls, 4 * layers);
    assert_eq!(op("proj_qkv").calls, layers);
    assert!(op("proj_qkv").ops > 0 && op("proj_qkv").bytes > 0);
    assert_eq!(op("attention").calls, layers);
    assert_eq!(op("head").calls, 1);
}

/// `pinfer gemm`'s synthetic GEMM computes, bit for bit, what the synthetic
/// GEMV gives token by token (same matrix), for any blocking and threads.
#[test]
fn synthetic_gemm_equals_the_synthetic_gemv() {
    use crate::{Blocking, GemmCfg, SyntheticGemm, SyntheticGemv};
    let (rows, cols, tokens) = (44, 192, 11);
    let x: Vec<f32> = (0..tokens * cols)
        .map(|i| ((i * 11) % 29) as f32 * 0.13 - 1.8)
        .collect();
    for ty in [GgmlType::Q8_0, GgmlType::Q4_0] {
        let v = SyntheticGemv::new(ty, rows, cols).unwrap();
        let mut want = vec![0f32; tokens * rows];
        for (xt, yt) in x.chunks_exact(cols).zip(want.chunks_exact_mut(rows)) {
            v.run(xt, yt);
        }
        let mut g = SyntheticGemm::new(ty, rows, cols, tokens).unwrap();
        for (threads, blocking, grid) in [
            (1, Blocking::DEFAULT, None),
            (
                3,
                Blocking {
                    gm: 3,
                    pn: 2,
                    nc: 8,
                    kc: 2,
                },
                None,
            ),
            (
                4,
                Blocking {
                    gm: 1,
                    pn: 2,
                    nc: 5,
                    kc: 64,
                },
                Some((2, 2)),
            ),
        ] {
            g.set_threads(threads, false);
            g.quantize(&x);
            g.set_gemm(GemmCfg {
                blocking,
                grid,
                ..GemmCfg::DEFAULT
            });
            let mut out = vec![f32::NAN; tokens * rows];
            g.run(&mut out);
            assert_eq!(bits(&out), bits(&want), "{ty} T={threads} {blocking:?}");
        }
    }
}
