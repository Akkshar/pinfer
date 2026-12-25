//! The scalar forward pass (PLAN.md §3.5). With [`Numerics::Reference`]
//! (milestone M3) it is the f32 reference the optimised engine is checked
//! against, itself checked against Hugging Face fp32 by the golden harness.
//! With [`Numerics::Quant`] (M4) Q8_0/Q4_0 products quantise the
//! activations to Q8_0 and use integer block dots as ggml does.
//!
//! One code path serves prefill (many tokens) and decode (one token): the
//! tokens of a call are appended to the KV cache and attend to everything
//! before them. Each output element is computed by the same instructions
//! whatever the batch size or thread count.

use pinfer_gguf::{GgmlType, dequantize};
use pinfer_kernels::gemm::Panels;
use pinfer_kernels::quant::{QK, quantize_row_q8_0, vec_dot_q4_0_q8_0, vec_dot_q8_0_q8_0};
use pinfer_kernels::{q4x4, q8x4};
use pinfer_pool::Pool;

use crate::cache::{KvCache, KvLayer};
use crate::error::{Error, Result};
use crate::ops::{RopeTable, dot, rmsnorm, rmsnorm_inplace, rope, silu};
use crate::packed::{Kind, Packed, ROWS};
use crate::prefill::attend_tiled;
use crate::prof::Op;
use crate::weights::{Mat, Model, Numerics, Rows};

/// Weight rows dequantised at a time; they stay in L2 while every token
/// of the call is multiplied with them.
const ROW_BLOCK: usize = 16;
/// Products below this many multiply-adds are not worth a thread fork.
pub(crate) const PAR_MIN_MACS: usize = 1 << 15;

/// For which of the call's positions to compute logits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogitsAt {
    /// Every position (`tokens.len() * vocab` values).
    All,
    /// Only the last position (`vocab` values).
    Last,
    /// None (the cache is filled and an empty vector is returned).
    None,
}

/// The residual stream at the stage boundaries, for the per-layer golden
/// comparison. Every field is `[tokens][n_embd]`, flattened.
#[derive(Clone, Debug, Default)]
pub struct Taps {
    /// The token embeddings (the input of layer 0).
    pub embed: Vec<f32>,
    /// The output of each transformer layer.
    pub layers: Vec<Vec<f32>>,
    /// After the final RMSNorm (the input of the output head).
    pub final_norm: Vec<f32>,
}

impl Model {
    /// Run `tokens` through the model, appending them to `cache`.
    ///
    /// Returns the logits for the positions selected by `at`, row-major
    /// `[positions][vocab]`. If `taps` is given it is filled with the
    /// hidden states of this call.
    pub fn forward(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        at: LogitsAt,
        mut taps: Option<&mut Taps>,
    ) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let t = tokens.len();
        if t == 0 {
            return Err(Error::EmptyInput);
        }
        if let Some(&bad) = tokens.iter().find(|&&tok| tok as usize >= c.vocab) {
            return Err(Error::TokenOutOfRange {
                token: bad,
                vocab: c.vocab,
            });
        }
        cache.ensure(t)?;
        if t == 1 && taps.is_none() && self.decode_ok() {
            return self.decode_logits(cache, tokens[0], at);
        }
        let pos0 = cache.len();
        let (n_embd, hd) = (c.n_embd, c.head_dim);
        let (q_dim, kv_dim) = (c.q_dim(), c.kv_dim());
        // Profiler (the `prof` feature; nothing otherwise): weight bytes and
        // operations of a product, the layer index of the ops after them.
        let call = self.prof.start();
        let mb = |m: &Mat| (m.rows * m.row_bytes) as u64;
        let mo = |m: &Mat| 2 * (m.rows * m.cols * t) as u64;
        let nl = c.n_layers;

        // Token embeddings.
        let tk = self.prof.start();
        let mut x = vec![0f32; t * n_embd];
        {
            let rows = self.rows_of(&self.embd);
            let rb = self.embd.row_bytes;
            let mut buf = vec![0u8; rb];
            for (row, &tok) in x.chunks_exact_mut(n_embd).zip(tokens) {
                dequantize(self.embd.ty, rows.get(tok as usize, rb, &mut buf), row)?;
            }
        }
        self.prof
            .stop(tk, Op::Embed, nl, (t * self.embd.row_bytes) as u64, 0);
        if let Some(tp) = taps.as_deref_mut() {
            tp.embed = x.clone();
            tp.layers.clear();
        }

        let table = RopeTable::new(c.rope_theta, c.n_rot, pos0, t);
        let scale = (hd as f64).powf(-0.5) as f32;
        let group = c.n_head / c.n_kv_head;
        let n_keys_max = pos0 + t;

        let mut xn = vec![0f32; t * n_embd];
        let mut q = vec![0f32; t * q_dim];
        let mut k = vec![0f32; t * kv_dim];
        let mut v = vec![0f32; t * kv_dim];
        let mut attn = vec![0f32; t * q_dim];
        let mut proj = vec![0f32; t * n_embd];
        let mut gate = vec![0f32; t * c.n_ff];
        let mut up = vec![0f32; t * c.n_ff];
        // The quantised input of the GEMM products (M7), shared by the
        // products that read the same input.
        let mut pan = Panels::default();

        for (li, ly) in self.layers.iter().enumerate() {
            // Attention block.
            let tk = self.prof.start();
            self.norm_rows(&x, &ly.attn_norm, &mut xn);
            self.prof.stop(tk, Op::AttnNorm, li, 0, 0);
            let tk = self.prof.start();
            let px = self.panels_for(&ly.wq, &xn, t, &mut pan);
            self.prof.stop(tk, Op::Panels, li, 0, 0);
            let tk = self.prof.start();
            self.matmul_p(&ly.wq, &xn, t, &mut q, px);
            self.matmul_p(&ly.wk, &xn, t, &mut k, px);
            self.matmul_p(&ly.wv, &xn, t, &mut v, px);
            let qkv = [&ly.wq, &ly.wk, &ly.wv];
            let (b, o) = (qkv.map(mb).iter().sum(), qkv.map(mo).iter().sum());
            self.prof.stop(tk, Op::ProjQkv, li, b, o);
            let tk = self.prof.start();
            // Qwen3 normalises each head's vector before RoPE; other
            // architectures have neither norm.
            let (qn, kn) = match (&ly.q_norm, &ly.k_norm) {
                (Some(qn), Some(kn)) => (Some(&qn[..]), Some(&kn[..])),
                _ => (None, None),
            };
            self.norm_rope_rows(&mut q, q_dim, qn, &table);
            self.norm_rope_rows(&mut k, kv_dim, kn, &table);
            let threads = self.row_threads(t, kv_dim);
            cache.put_rows(&self.pool, threads, li, pos0, &k, &v);
            self.prof.stop(tk, Op::QkRope, li, 0, 0);
            let tk = self.prof.start();
            let geom = Attn {
                pos0,
                n_head: c.n_head,
                group,
                hd,
                q_dim,
                head_stride: cache.head_stride(),
                scale,
            };
            let threads = self.attn_threads(t, n_keys_max, self.threads);
            // Tiled (M7): the same bits as `attend` per query row.
            match cache.layer(li) {
                KvLayer::F32(kc, vc) => {
                    attend_tiled(&self.pool, threads, &geom, kc, vc, &q, t, &mut attn)
                }
                KvLayer::F16(kc, vc) => {
                    attend_tiled(&self.pool, threads, &geom, kc, vc, &q, t, &mut attn)
                }
            }
            // Score and value passes: 2 * 2 * hd per (query head, key).
            let pairs = t * pos0 + t * (t + 1) / 2;
            self.prof
                .stop(tk, Op::Attn, li, 0, (4 * c.n_head * hd * pairs) as u64);
            let tk = self.prof.start();
            let pa = self.panels_for(&ly.wo, &attn, t, &mut pan);
            self.prof.stop(tk, Op::Panels, li, 0, 0);
            let tk = self.prof.start();
            self.matmul_p(&ly.wo, &attn, t, &mut proj, pa);
            self.prof.stop(tk, Op::ProjO, li, mb(&ly.wo), mo(&ly.wo));
            let tk = self.prof.start();
            self.add_rows(&mut x, &proj, n_embd);
            self.prof.stop(tk, Op::ResidualAttn, li, 0, 0);

            // Feed-forward block (SwiGLU).
            let tk = self.prof.start();
            self.norm_rows(&x, &ly.ffn_norm, &mut xn);
            self.prof.stop(tk, Op::FfnNorm, li, 0, 0);
            let tk = self.prof.start();
            let px = self.panels_for(&ly.w_gate, &xn, t, &mut pan);
            self.prof.stop(tk, Op::Panels, li, 0, 0);
            let tk = self.prof.start();
            self.matmul_p(&ly.w_gate, &xn, t, &mut gate, px);
            self.matmul_p(&ly.w_up, &xn, t, &mut up, px);
            let (b, o) = (mb(&ly.w_gate) + mb(&ly.w_up), mo(&ly.w_gate) + mo(&ly.w_up));
            self.prof.stop(tk, Op::ProjGateUp, li, b, o);
            let tk = self.prof.start();
            self.silu_mul_rows(&mut gate, &up, c.n_ff);
            self.prof.stop(tk, Op::Silu, li, 0, 0);
            let tk = self.prof.start();
            let pg = self.panels_for(&ly.w_down, &gate, t, &mut pan);
            self.prof.stop(tk, Op::Panels, li, 0, 0);
            let tk = self.prof.start();
            self.matmul_p(&ly.w_down, &gate, t, &mut proj, pg);
            self.prof
                .stop(tk, Op::ProjDown, li, mb(&ly.w_down), mo(&ly.w_down));
            let tk = self.prof.start();
            self.add_rows(&mut x, &proj, n_embd);
            self.prof.stop(tk, Op::ResidualFfn, li, 0, 0);
            if let Some(tp) = taps.as_deref_mut() {
                tp.layers.push(x.clone());
            }
        }
        cache.advance(t);

        // Final norm and output head.
        let tk = self.prof.start();
        self.norm_rows(&x, &self.output_norm, &mut xn);
        self.prof.stop(tk, Op::FinalNorm, nl, 0, 0);
        if let Some(tp) = taps {
            tp.final_norm = xn.clone();
        }
        let (rows, first) = match at {
            LogitsAt::All => (t, 0),
            LogitsAt::Last => (1, t - 1),
            LogitsAt::None => {
                self.prof.token_done(call);
                return Ok(Vec::new());
            }
        };
        let tk = self.prof.start();
        let head = self.output.as_ref().unwrap_or(&self.embd);
        let mut logits = vec![0f32; rows * c.vocab];
        self.matmul(
            head,
            &xn[first * n_embd..(first + rows) * n_embd],
            rows,
            &mut logits,
        );
        let o = 2 * (head.rows * head.cols * rows) as u64;
        self.prof.stop(tk, Op::Head, nl, mb(head), o);
        self.prof.token_done(call);
        Ok(logits)
    }

    /// The threads for a step that handles `t` rows of `width` values one by
    /// one: 1 if there is too little to split.
    fn row_threads(&self, t: usize, width: usize) -> usize {
        if 8 * t * width < self.par_min_macs {
            1
        } else {
            self.threads
        }
    }

    /// `out[i] = rmsnorm(x[i])` for each row. A thread takes whole rows, and
    /// no row depends on another, so the thread count cannot change a bit;
    /// this holds for the other `_rows` steps too.
    fn norm_rows(&self, x: &[f32], w: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), out.len());
        let n = self.cfg.n_embd;
        let threads = self.row_threads(x.len() / n, n);
        self.pool.par_chunks_mut(out, n, threads, |first, part| {
            let x = &x[first * n..];
            for (o, i) in part.chunks_exact_mut(n).zip(x.chunks_exact(n)) {
                rmsnorm(o, i, w, self.cfg.rms_eps);
            }
        });
    }

    /// `x += y`, by rows of `n`.
    fn add_rows(&self, x: &mut [f32], y: &[f32], n: usize) {
        debug_assert_eq!(x.len(), y.len());
        let threads = self.row_threads(x.len() / n, n);
        self.pool.par_chunks_mut(x, n, threads, |first, part| {
            for (xv, yv) in part.iter_mut().zip(&y[first * n..]) {
                *xv += *yv;
            }
        });
    }

    /// `gate = silu(gate) * up`, by rows of `n`.
    fn silu_mul_rows(&self, gate: &mut [f32], up: &[f32], n: usize) {
        debug_assert_eq!(gate.len(), up.len());
        let threads = self.row_threads(gate.len() / n, n);
        self.pool.par_chunks_mut(gate, n, threads, |first, part| {
            for (g, u) in part.iter_mut().zip(&up[first * n..]) {
                *g = silu(*g) * *u;
            }
        });
    }

    /// Normalise each head's vector by `norm` (if any), then rotate it to the
    /// position of its row, for rows of `dim` values (queries or keys).
    fn norm_rope_rows(&self, x: &mut [f32], dim: usize, norm: Option<&[f32]>, table: &RopeTable) {
        let c = &self.cfg;
        let threads = self.row_threads(x.len() / dim, dim);
        self.pool.par_chunks_mut(x, dim, threads, |first, part| {
            for (j, row) in part.chunks_exact_mut(dim).enumerate() {
                let (cos, sin) = table.row(first + j);
                for head in row.chunks_exact_mut(c.head_dim) {
                    if let Some(w) = norm {
                        rmsnorm_inplace(head, w, c.rms_eps);
                    }
                    rope(c.rope, head, cos, sin);
                }
            }
        });
    }

    /// `threads`, or 1 if the attention of `t` queries over `n_keys` keys is
    /// too small to split.
    pub(crate) fn attn_threads(&self, t: usize, n_keys: usize, threads: usize) -> usize {
        if t * n_keys * self.cfg.q_dim() < self.par_min_macs {
            1
        } else {
            threads
        }
    }

    /// `out[i] = W · x[i]` for `t` input vectors (`x` is `[t][cols]`, `out`
    /// is `[t][rows]`). In reference numerics the weight rows are dequantised
    /// on the fly; in quantised numerics Q8_0/Q4_0 rows are dotted with the
    /// Q8_0-quantised inputs.
    pub(crate) fn matmul(&self, m: &Mat, x: &[f32], t: usize, out: &mut [f32]) {
        self.matmul_on(m, x, t, out, self.threads);
    }

    /// The threads for a job of `work` multiply-adds in a phase that has
    /// `limit` threads: 1 if there is too little to split.
    pub(crate) fn job_threads(&self, work: usize, limit: usize) -> usize {
        let threads = if work < self.par_min_macs { 1 } else { limit };
        #[cfg(test)]
        MAX_JOB_THREADS.set(MAX_JOB_THREADS.get().max(threads));
        threads
    }

    /// [`Model::matmul`] on up to `limit` threads. The decode path passes
    /// its own count, which may differ from the prefill's.
    pub(crate) fn matmul_on(&self, m: &Mat, x: &[f32], t: usize, out: &mut [f32], limit: usize) {
        debug_assert_eq!(x.len(), t * m.cols);
        debug_assert_eq!(out.len(), t * m.rows);
        let threads = self.job_threads(m.rows * m.cols * t, limit);
        if self.numerics == Numerics::Quant && matches!(m.ty, GgmlType::Q8_0 | GgmlType::Q4_0) {
            match m.packed {
                Some(_) if self.gemm_ok(m, t) => {
                    let mut pan = Panels::default();
                    self.fill_panels(x, t, m.cols, &mut pan, limit);
                    self.gemm_mat(m, &pan, out, limit);
                }
                Some(i) => matmul_packed(&self.packed[i], m, x, t, out, &self.pool, threads),
                None => matmul_q(m, self.mat_bytes(m), x, t, out, &self.pool, threads),
            }
            return;
        }
        let rows = self.rows_of(m);
        if t == 1 {
            self.pool.par_chunks_mut(out, 1, threads, |r0, part| {
                mat_rows(m, rows, r0, x, 1, part)
            });
            return;
        }
        // Compute `[rows][t]` (contiguous per weight row, so threads own
        // disjoint chunks), then transpose into `[t][rows]`.
        let mut tmp = vec![0f32; m.rows * t];
        self.pool.par_chunks_mut(&mut tmp, t, threads, |r0, part| {
            mat_rows(m, rows, r0, x, t, part)
        });
        transpose(&tmp, t, out);
    }
}

// The most threads a job of this thread was given since it was last set.
#[cfg(test)]
thread_local! {
    pub(crate) static MAX_JOB_THREADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `[rows][t]` to `[t][rows]`.
fn transpose(src: &[f32], t: usize, out: &mut [f32]) {
    let rows = src.len() / t;
    for (row, vals) in src.chunks_exact(t).enumerate() {
        for (ti, &val) in vals.iter().enumerate() {
            out[ti * rows + row] = val;
        }
    }
}

/// Products of weight rows `r0 ..` (as many as `part` has `[t]`-chunks) with
/// all `t` input vectors, stored `[row][t]`.
fn mat_rows(m: &Mat, rows: Rows<'_>, r0: usize, x: &[f32], t: usize, part: &mut [f32]) {
    let n = part.len() / t;
    let cols = m.cols;
    let mut scratch = vec![0f32; ROW_BLOCK.min(n) * cols];
    let mut buf = vec![0u8; m.row_bytes];
    let mut r = 0;
    while r < n {
        let nb = ROW_BLOCK.min(n - r);
        for b in 0..nb {
            // The sizes were validated at load time, so this cannot fail.
            dequantize(
                m.ty,
                rows.get(r0 + r + b, m.row_bytes, &mut buf),
                &mut scratch[b * cols..(b + 1) * cols],
            )
            .expect("tensor sizes were validated at load");
        }
        for ti in 0..t {
            let xt = &x[ti * cols..(ti + 1) * cols];
            for b in 0..nb {
                part[(r + b) * t + ti] = dot(&scratch[b * cols..(b + 1) * cols], xt);
            }
        }
        r += nb;
    }
}

/// The shape of one attention call.
pub(crate) struct Attn {
    pub pos0: usize,
    pub n_head: usize,
    pub group: usize,
    pub hd: usize,
    pub q_dim: usize,
    /// Elements from one KV head's rows in the cache to the next head's.
    pub head_stride: usize,
    pub scale: f32,
}

/// Causal attention for the query rows `first ..` (as many as `part` has
/// `[q_dim]`-chunks) over cached keys and values of element type `E`. The
/// arithmetic is f32 and its order does not depend on `E`.
///
/// The simple form of `attend_tiled`, which has to give the same bits; only
/// the tests use it. Its keys and values are `[position][kv_head][head_dim]`,
/// not in the order of the cache.
#[cfg(test)]
pub(crate) fn attend<E: crate::cache::KvElem>(
    g: &Attn,
    kc: &[E],
    vc: &[E],
    q: &[f32],
    first: usize,
    part: &mut [f32],
) {
    let (hd, q_dim, kv_dim) = (g.hd, g.q_dim, g.n_head / g.group * g.hd);
    let mut scores = vec![0f32; g.pos0 + first + part.len() / q_dim];
    for (j, out) in part.chunks_exact_mut(q_dim).enumerate() {
        let ti = first + j;
        let n_keys = g.pos0 + ti + 1;
        for h in 0..g.n_head {
            let kvh = h / g.group;
            let qh = &q[ti * q_dim + h * hd..ti * q_dim + (h + 1) * hd];
            let s = &mut scores[..n_keys];
            for (p, sp) in s.iter_mut().enumerate() {
                let at = p * kv_dim + kvh * hd;
                *sp = E::dot(qh, &kc[at..at + hd]) * g.scale;
            }
            crate::ops::softmax(s);
            let o = &mut out[h * hd..(h + 1) * hd];
            o.fill(0.0);
            for (p, &w) in s.iter().enumerate() {
                let at = p * kv_dim + kvh * hd;
                E::axpy(o, w, &vc[at..at + hd]);
            }
        }
    }
}

/// Every input row quantised to Q8_0: scales `[t][cols / 32]` and quants
/// `[t][cols]`.
fn quantize_inputs(x: &[f32], t: usize, cols: usize) -> (Vec<f32>, Vec<i8>) {
    let nb = cols / QK;
    let mut xd = vec![0f32; t * nb];
    let mut xq = vec![0i8; t * cols];
    for ti in 0..t {
        quantize_row_q8_0(
            &x[ti * cols..(ti + 1) * cols],
            &mut xd[ti * nb..(ti + 1) * nb],
            &mut xq[ti * cols..(ti + 1) * cols],
        );
    }
    (xd, xq)
}

/// [`Model::matmul`] for Q8_0/Q4_0 weights in quantised numerics: each input
/// row is quantised to Q8_0 once, then every weight row is dotted with it
/// block by block (ggml's `vec_dot_q8_0_q8_0` / `vec_dot_q4_0_q8_0`).
pub(crate) fn matmul_q(
    m: &Mat,
    bytes: &[u8],
    x: &[f32],
    t: usize,
    out: &mut [f32],
    pool: &Pool,
    threads: usize,
) {
    let cols = m.cols;
    let nb = cols / QK;
    let (xd, xq) = quantize_inputs(x, t, cols);
    let vec_dot: fn(&[u8], &[f32], &[i8]) -> f32 = match m.ty {
        GgmlType::Q8_0 => vec_dot_q8_0_q8_0,
        GgmlType::Q4_0 => vec_dot_q4_0_q8_0,
        other => unreachable!("matmul_q called for {other}"),
    };
    let rb = m.row_bytes;
    let (xd, xq) = (&xd, &xq);
    // `[row][t]` per weight row, as in `mat_rows`.
    let rows_q = |r0: usize, part: &mut [f32]| {
        for (r, vals) in part.chunks_exact_mut(t).enumerate() {
            let w = &bytes[(r0 + r) * rb..(r0 + r + 1) * rb];
            for (ti, val) in vals.iter_mut().enumerate() {
                *val = vec_dot(
                    w,
                    &xd[ti * nb..(ti + 1) * nb],
                    &xq[ti * cols..(ti + 1) * cols],
                );
            }
        }
    };
    if t == 1 {
        pool.par_chunks_mut(out, 1, threads, rows_q);
        return;
    }
    let mut tmp = vec![0f32; m.rows * t];
    pool.par_chunks_mut(&mut tmp, t, threads, rows_q);
    transpose(&tmp, t, out);
}

/// Activations quantised to Q8_0 for the integer kernels: scales and quants
/// of `t` rows of `cols` values. `d16` holds the scales divided by 16 (exact),
/// which is what the Q4_0 kernel multiplies with.
pub(crate) struct Acts {
    pub d: Vec<f32>,
    pub d16: Vec<f32>,
    pub q: Vec<i8>,
    pub cols: usize,
}

impl Acts {
    pub(crate) fn zeroed(t: usize, cols: usize) -> Acts {
        Acts {
            d: vec![0f32; t * (cols / QK)],
            d16: vec![0f32; t * (cols / QK)],
            q: vec![0i8; t * cols],
            cols,
        }
    }

    pub(crate) fn quantize(x: &[f32], t: usize, cols: usize) -> Acts {
        let mut a = Acts::zeroed(t, cols);
        let nb = cols / QK;
        for ti in 0..t {
            quantize_row_q8_0(
                &x[ti * cols..(ti + 1) * cols],
                &mut a.d[ti * nb..(ti + 1) * nb],
                &mut a.q[ti * cols..(ti + 1) * cols],
            );
        }
        q4x4::scale_act(&a.d, &mut a.d16);
        a
    }

    /// RMSNorm of `x` with weight `w`, quantised block by block as the
    /// values are produced: the same bits as `rmsnorm` followed by
    /// [`Acts::quantize`], without the f32 intermediate vector.
    pub(crate) fn from_rmsnorm(a: &mut Acts, x: &[f32], w: &[f32], eps: f32) {
        let mut ss = 0f64;
        for &v in x {
            ss += f64::from(v) * f64::from(v);
        }
        let mean = (ss / x.len() as f64) as f32;
        let r = 1.0f32 / (mean + eps).sqrt();
        let mut blk = [0f32; QK];
        for (b, (xb, wb)) in x
            .as_chunks::<QK>()
            .0
            .iter()
            .zip(w.as_chunks::<QK>().0)
            .enumerate()
        {
            for ((o, &v), &g) in blk.iter_mut().zip(xb).zip(wb) {
                *o = g * (v * r);
            }
            quantize_row_q8_0(&blk, &mut a.d[b..=b], &mut a.q[b * QK..(b + 1) * QK]);
        }
        q4x4::scale_act(&a.d, &mut a.d16);
    }

    /// Scales (the ones `kind` reads) and quants of row `ti`.
    #[inline]
    pub(crate) fn row(&self, ti: usize, kind: Kind) -> (&[f32], &[i8]) {
        let nb = self.cols / QK;
        let d = match kind {
            Kind::Q8 => &self.d,
            Kind::Q4 => &self.d16,
        };
        (
            &d[ti * nb..(ti + 1) * nb],
            &self.q[ti * self.cols..(ti + 1) * self.cols],
        )
    }
}

/// Four rows of one group dotted with one activation row.
#[inline]
pub(crate) fn dot4(kind: Kind, w: &[u8], s: &[u8], d: &[f32], q: &[i8]) -> [f32; ROWS] {
    match kind {
        Kind::Q8 => q8x4::gemv(w, s, d, q),
        Kind::Q4 => q4x4::gemv(w, s, d, q),
    }
}

/// [`matmul_q`] over a repacked matrix: four weight rows at a time.
pub(crate) fn matmul_packed(
    p: &Packed,
    m: &Mat,
    x: &[f32],
    t: usize,
    out: &mut [f32],
    pool: &Pool,
    threads: usize,
) {
    let acts = Acts::quantize(x, t, m.cols);
    matmul_acts(p, m, &acts, t, out, pool, threads);
}

/// [`matmul_packed`] for activations that are already quantised.
/// Test hook (`--skew-pages`, PLAN.md section 6 W8, the M6 NUMA diagnosis): worker
/// i of a single-token product starts its slice `i * K` pages in and wraps
/// around, so that the workers do not read the same fake NUMA node at the
/// same moment. Every output is computed by the same code, so results do not
/// change. 0 (the default) is the plain order.
static SKEW_PAGES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Set the skew of the single-token products, in 16 KiB pages per worker.
pub fn set_skew_pages(k: usize) {
    SKEW_PAGES.store(k, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn matmul_acts(
    p: &Packed,
    m: &Mat,
    acts: &Acts,
    t: usize,
    out: &mut [f32],
    pool: &Pool,
    threads: usize,
) {
    let rows = m.rows;
    let kind = p.kind();
    let (g0, stride) = (m.group0, m.gstride);
    if t == 1 {
        let (d, q) = acts.row(0, kind);
        let skew = SKEW_PAGES.load(std::sync::atomic::Ordering::Relaxed);
        let per = rows.div_ceil(ROWS).div_ceil(threads.max(1));
        pool.par_chunks_mut(out, ROWS, threads, |first, part| {
            if skew == 0 {
                for (g, vals) in part.chunks_mut(ROWS).enumerate() {
                    let (w, s) = p.group(g0 + (first + g) * stride);
                    vals.copy_from_slice(&dot4(kind, w, s, d, q)[..vals.len()]);
                }
                return;
            }
            let n = part.len().div_ceil(ROWS);
            let worker = first / per.max(1);
            let start = (worker * skew * (16 << 10) / p.group(g0).0.len().max(1)) % n.max(1);
            for k in 0..n {
                let g = (k + start) % n;
                let (w, s) = p.group(g0 + (first + g) * stride);
                let lo = g * ROWS;
                let hi = (lo + ROWS).min(part.len());
                part[lo..hi].copy_from_slice(&dot4(kind, w, s, d, q)[..hi - lo]);
            }
        });
        return;
    }
    // `[group][t][4]`, so that threads own disjoint groups.
    let mut tmp = vec![0f32; rows.div_ceil(ROWS) * t * ROWS];
    pool.par_chunks_mut(&mut tmp, t * ROWS, threads, |first, part| {
        for (g, block) in part.chunks_exact_mut(t * ROWS).enumerate() {
            let (w, s) = p.group(g0 + (first + g) * stride);
            for (ti, vals) in block.as_chunks_mut::<ROWS>().0.iter_mut().enumerate() {
                let (d, q) = acts.row(ti, kind);
                *vals = dot4(kind, w, s, d, q);
            }
        }
    });
    for row in 0..rows {
        let (g, lane) = (row / ROWS, row % ROWS);
        for ti in 0..t {
            out[ti * rows + row] = tmp[(g * t + ti) * ROWS + lane];
        }
    }
}
