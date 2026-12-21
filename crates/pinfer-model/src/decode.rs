//! The decode fast path: one token, quantised numerics, every matrix
//! repacked. It runs the same arithmetic as [`Model::forward`] with `t == 1`,
//! bit for bit, in the five fusions of PLAN.md §3.5 that [`Fusions`] switches
//! on and off, and with the profiler's timers around every op.
//!
//! With all fusions off it is the M5 sequence: RMSNorm, three products that
//! each quantise their input, qk-norm, RoPE, cache write, attention, output
//! product, RMSNorm, gate and up products, a serial `silu(gate) * up`, the
//! down product, and the head into a vocabulary-sized logits vector.

use pinfer_gguf::dequantize;
use pinfer_kernels::q4x4;
use pinfer_kernels::quant::{QK, quantize_row_q8_0};

use crate::cache::{KvCache, KvLayer};
use crate::error::{Error, Result};
use crate::forward::{Acts, Attn, LogitsAt, attend, dot4, matmul_acts};
use crate::generate::push_top;
use crate::ops::{RopeTable, rmsnorm, rmsnorm_inplace, rope, silu};
use crate::packed::ROWS;
use crate::prof::Op;
use crate::weights::{Layer, Mat, Model, Numerics};

/// `q`, `k` and `v` of one token out of one buffer.
fn split_qkv(qkv: &mut [f32], q_dim: usize, kv_dim: usize) -> (&mut [f32], &mut [f32], &mut [f32]) {
    let (q, kv) = qkv.split_at_mut(q_dim);
    let (k, v) = kv.split_at_mut(kv_dim);
    (q, k, v)
}

impl Model {
    /// Whether single-token calls can take this path.
    pub(crate) fn decode_ok(&self) -> bool {
        self.fast && self.fast_enabled && self.numerics == Numerics::Quant
    }

    /// Bytes and operations of one product: the weights streamed, and two
    /// operations per multiply-add.
    fn mat_cost(m: &Mat) -> (u64, u64) {
        ((m.rows * m.row_bytes) as u64, (2 * m.rows * m.cols) as u64)
    }

    /// `out = W · x` for quantised activations `x`.
    fn prod(&self, m: &Mat, x: &Acts, out: &mut [f32]) {
        let threads = if m.rows * m.cols < self.par_min_macs {
            1
        } else {
            self.decode_threads()
        };
        let i = m.packed.expect("the decode path needs repacked weights");
        matmul_acts(&self.packed[i], m, x, 1, out, &self.pool, threads);
    }

    /// A product that is timed as `op` of `layer`.
    fn prod_timed(&self, op: Op, layer: usize, m: &Mat, x: &Acts, out: &mut [f32]) {
        let tk = self.prof.start();
        self.prod(m, x, out);
        let (b, o) = Self::mat_cost(m);
        self.prof.stop(tk, op, layer, b, o);
    }

    /// The general matmul (quantising its own input), timed.
    fn matmul_timed(&self, op: Op, layer: usize, m: &Mat, x: &[f32], out: &mut [f32]) {
        let tk = self.prof.start();
        self.matmul(m, x, 1, out);
        let (b, o) = Self::mat_cost(m);
        self.prof.stop(tk, op, layer, b, o);
    }

    /// One token through the layers and the final norm; returns the
    /// normalised hidden vector (the input of the head). The call has
    /// checked the token and the room in the cache.
    pub(crate) fn decode_hidden(&self, cache: &mut KvCache, token: u32) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let f = self.fusions;
        let pos0 = cache.len();
        let (n_embd, hd, n_ff) = (c.n_embd, c.head_dim, c.n_ff);
        let (q_dim, kv_dim) = (c.q_dim(), c.kv_dim());
        let np = self.layers.len();

        let tk = self.prof.start();
        let mut x = vec![0f32; n_embd];
        {
            let rows = self.rows_of(&self.embd);
            let rb = self.embd.row_bytes;
            let mut buf = vec![0u8; rb];
            dequantize(self.embd.ty, rows.get(token as usize, rb, &mut buf), &mut x)?;
        }
        self.prof
            .stop(tk, Op::Embed, np, self.embd.row_bytes as u64, n_embd as u64);

        let table = RopeTable::new(c.rope_theta, c.n_rot, pos0, 1);
        let (cos, sin) = table.row(0);
        let scale = (hd as f64).powf(-0.5) as f32;
        let group = c.n_head / c.n_kv_head;
        let n_keys = pos0 + 1;

        let mut xn = vec![0f32; n_embd];
        let mut ax = Acts::zeroed(1, n_embd);
        let mut qkv = vec![0f32; q_dim + 2 * kv_dim];
        let mut attn = vec![0f32; q_dim];
        let mut proj = vec![0f32; n_embd];
        let mut gate = vec![0f32; n_ff];
        let mut up = vec![0f32; n_ff];
        let mut hact = Acts::zeroed(1, n_ff);
        let mut kscratch = vec![0f32; hd];
        let norm_bytes = (3 * 4 * n_embd) as u64;
        let norm_ops = (4 * n_embd) as u64;

        for (li, ly) in self.layers.iter().enumerate() {
            // Attention block.
            let tk = self.prof.start();
            if f.norm_quant {
                Acts::from_rmsnorm(&mut ax, &x, &ly.attn_norm, c.rms_eps);
            } else {
                rmsnorm(&mut xn, &x, &ly.attn_norm, c.rms_eps);
            }
            self.prof.stop(tk, Op::AttnNorm, li, norm_bytes, norm_ops);

            if f.qkv && ly.fused_qkv {
                let tk = self.prof.start();
                if !f.norm_quant {
                    ax = Acts::quantize(&xn, 1, n_embd);
                }
                let m = Mat {
                    rows: q_dim + 2 * kv_dim,
                    ..ly.wq
                };
                self.prod(&m, &ax, &mut qkv);
                let (b, o) = Self::mat_cost(&m);
                self.prof.stop(tk, Op::ProjQkv, li, b, o);
            } else {
                let (q, k, v) = split_qkv(&mut qkv, q_dim, kv_dim);
                for (op, m, out) in [
                    (Op::ProjQ, &ly.wq, q),
                    (Op::ProjK, &ly.wk, k),
                    (Op::ProjV, &ly.wv, v),
                ] {
                    if f.norm_quant {
                        self.prod_timed(op, li, m, &ax, out);
                    } else {
                        self.matmul_timed(op, li, m, &xn, out);
                    }
                }
            }

            let tk = self.prof.start();
            let (q, k, v) = split_qkv(&mut qkv, q_dim, kv_dim);
            if let (Some(qn), Some(kn)) = (&ly.q_norm, &ly.k_norm) {
                // Qwen3: RMSNorm over each head's vector, before RoPE.
                for head in q.chunks_exact_mut(hd) {
                    rmsnorm_inplace(head, qn, c.rms_eps);
                }
                for head in k.chunks_exact_mut(hd) {
                    rmsnorm_inplace(head, kn, c.rms_eps);
                }
            }
            for head in q.chunks_exact_mut(hd) {
                rope(c.rope, head, cos, sin);
            }
            if f.rope_kv {
                // Each key head is rotated in a scratch vector and converted
                // straight into the cache, so the f32 key row is not written
                // back and read again.
                for (h, head) in k.chunks_exact(hd).enumerate() {
                    kscratch.copy_from_slice(head);
                    rope(c.rope, &mut kscratch, cos, sin);
                    cache.put_head(li, pos0, h * hd, &kscratch, &v[h * hd..(h + 1) * hd]);
                }
            } else {
                for head in k.chunks_exact_mut(hd) {
                    rope(c.rope, head, cos, sin);
                }
                cache.put(li, pos0, k, v);
            }
            self.prof.stop(
                tk,
                Op::QkRope,
                li,
                (4 * (q_dim + 2 * kv_dim) + 4 * kv_dim) as u64,
                (6 * (q_dim + kv_dim)) as u64,
            );

            let tk = self.prof.start();
            let geom = Attn {
                pos0,
                n_head: c.n_head,
                group,
                hd,
                q_dim,
                kv_dim,
                scale,
                n_keys_max: n_keys,
            };
            let threads = self.attn_threads(1, n_keys, self.decode_threads());
            let q = &qkv[..q_dim];
            match cache.layer(li, n_keys) {
                KvLayer::F32(kc, vc) => {
                    self.pool
                        .par_chunks_mut(&mut attn, q_dim, threads, |first, part| {
                            attend(&geom, kc, vc, q, first, part)
                        })
                }
                KvLayer::F16(kc, vc) => {
                    self.pool
                        .par_chunks_mut(&mut attn, q_dim, threads, |first, part| {
                            attend(&geom, kc, vc, q, first, part)
                        })
                }
            }
            self.prof.stop(
                tk,
                Op::Attn,
                li,
                (2 * 2 * n_keys * kv_dim) as u64,
                (4 * n_keys * q_dim) as u64,
            );

            self.matmul_timed(Op::ProjO, li, &ly.wo, &attn, &mut proj);
            let tk = self.prof.start();
            for (xv, pv) in x.iter_mut().zip(&proj) {
                *xv += *pv;
            }
            self.prof.stop(
                tk,
                Op::ResidualAttn,
                li,
                (3 * 4 * n_embd) as u64,
                n_embd as u64,
            );

            // Feed-forward block (SwiGLU).
            let tk = self.prof.start();
            if f.norm_quant {
                Acts::from_rmsnorm(&mut ax, &x, &ly.ffn_norm, c.rms_eps);
            } else {
                rmsnorm(&mut xn, &x, &ly.ffn_norm, c.rms_eps);
            }
            self.prof.stop(tk, Op::FfnNorm, li, norm_bytes, norm_ops);

            if f.gate_up && ly.fused_gate_up && n_ff.is_multiple_of(QK) {
                let tk = self.prof.start();
                if !f.norm_quant {
                    ax = Acts::quantize(&xn, 1, n_embd);
                }
                self.gate_up_fused(ly, &ax, &mut hact);
                let ((b0, o0), (b1, o1)) = (Self::mat_cost(&ly.w_gate), Self::mat_cost(&ly.w_up));
                self.prof.stop(tk, Op::ProjGateUp, li, b0 + b1, o0 + o1);
                self.prod_timed(Op::ProjDown, li, &ly.w_down, &hact, &mut proj);
            } else {
                for (op, m, out) in [
                    (Op::ProjGate, &ly.w_gate, &mut gate),
                    (Op::ProjUp, &ly.w_up, &mut up),
                ] {
                    if f.norm_quant {
                        self.prod_timed(op, li, m, &ax, out);
                    } else {
                        self.matmul_timed(op, li, m, &xn, out);
                    }
                }
                let tk = self.prof.start();
                for (g, u) in gate.iter_mut().zip(&up) {
                    *g = silu(*g) * *u;
                }
                self.prof
                    .stop(tk, Op::Silu, li, (3 * 4 * n_ff) as u64, (5 * n_ff) as u64);
                self.matmul_timed(Op::ProjDown, li, &ly.w_down, &gate, &mut proj);
            }
            let tk = self.prof.start();
            for (xv, pv) in x.iter_mut().zip(&proj) {
                *xv += *pv;
            }
            self.prof.stop(
                tk,
                Op::ResidualFfn,
                li,
                (3 * 4 * n_embd) as u64,
                n_embd as u64,
            );
        }
        cache.advance(1);

        let tk = self.prof.start();
        rmsnorm(&mut xn, &x, &self.output_norm, c.rms_eps);
        self.prof.stop(tk, Op::FinalNorm, np, norm_bytes, norm_ops);
        Ok(xn)
    }

    /// Gate and up as one product, then `silu(gate) * up`, quantised for the
    /// down product, all on the threads that made the values. A thread's
    /// share is whole units of 32 outputs (eight pairs of row groups), the
    /// width of one quantisation block, so the result does not depend on the
    /// partition.
    fn gate_up_fused(&self, ly: &Layer, ax: &Acts, h: &mut Acts) {
        let (g, u) = (&ly.w_gate, &ly.w_up);
        let p = &self.packed[g.packed.expect("repacked")];
        let kind = p.kind();
        let (d, q) = ax.row(0, kind);
        let threads = if 2 * g.rows * g.cols < self.par_min_macs {
            1
        } else {
            self.decode_threads()
        };
        let per_unit = QK / ROWS;
        self.pool
            .par_zip_chunks_mut(&mut h.q, QK, &mut h.d, 1, threads, |first, qpart, dpart| {
                let mut act = [0f32; QK];
                for (n, (qb, db)) in qpart
                    .as_chunks_mut::<QK>()
                    .0
                    .iter_mut()
                    .zip(dpart)
                    .enumerate()
                {
                    for j in 0..per_unit {
                        let gg = (first + n) * per_unit + j;
                        let (wg, sg) = p.group(g.group0 + gg * g.gstride);
                        let (wu, su) = p.group(u.group0 + gg * u.gstride);
                        let gv = dot4(kind, wg, sg, d, q);
                        let uv = dot4(kind, wu, su, d, q);
                        for i in 0..ROWS {
                            act[j * ROWS + i] = silu(gv[i]) * uv[i];
                        }
                    }
                    quantize_row_q8_0(&act, std::slice::from_mut(db), qb);
                }
            });
        q4x4::scale_act(&h.d, &mut h.d16);
    }

    /// [`Model::forward`] for one token on the decode path.
    pub(crate) fn decode_logits(
        &self,
        cache: &mut KvCache,
        token: u32,
        at: LogitsAt,
    ) -> Result<Vec<f32>> {
        let tk = self.prof.start();
        let xn = self.decode_hidden(cache, token)?;
        if at == LogitsAt::None {
            self.prof.token_done(tk);
            return Ok(Vec::new());
        }
        let head = self.output.as_ref().unwrap_or(&self.embd);
        let t_head = self.prof.start();
        let mut logits = vec![0f32; self.cfg.vocab];
        self.matmul(head, &xn, 1, &mut logits);
        let (b, o) = Self::mat_cost(head);
        self.prof.stop(t_head, Op::Head, self.layers.len(), b, o);
        self.prof.token_done(tk);
        Ok(logits)
    }

    /// Feed `tokens` and return the `k` best next-token candidates as
    /// `(token, logit)`, best first (equal logits keep the lower id first,
    /// NaN is skipped), as [`crate::top_k`] of the last position's logits.
    /// For a single token on the decode path with the `head` fusion on, the
    /// head keeps a running top-k per thread and the logits vector is never
    /// made.
    pub fn forward_topk(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        k: usize,
    ) -> Result<Vec<(u32, f32)>> {
        let streaming = tokens.len() == 1 && self.fusions.head && self.decode_ok();
        if !streaming {
            let logits = self.forward(cache, tokens, LogitsAt::Last, None)?;
            return Ok(crate::generate::top_k(&logits, k));
        }
        let vocab = self.cfg.vocab;
        if tokens[0] as usize >= vocab {
            return Err(Error::TokenOutOfRange {
                token: tokens[0],
                vocab,
            });
        }
        cache.ensure(1)?;
        let tk = self.prof.start();
        let xn = self.decode_hidden(cache, tokens[0])?;
        let t_head = self.prof.start();
        let head = self.output.as_ref().unwrap_or(&self.embd);
        let p = &self.packed[head.packed.expect("repacked")];
        let kind = p.kind();
        let acts = Acts::quantize(&xn, 1, head.cols);
        let (d, q) = acts.row(0, kind);
        let groups = head.rows.div_ceil(ROWS);
        let threads = if head.rows * head.cols < self.par_min_macs {
            1
        } else {
            self.decode_threads()
        };
        let per = groups.div_ceil(threads);
        let mut parts: Vec<Vec<(u32, f32)>> = vec![Vec::new(); threads];
        // One chunk per thread, so that chunk `i` is the share of thread `i`.
        self.pool.par_chunks_mut(&mut parts, 1, threads, |i, part| {
            let top = &mut part[0];
            for g in (i * per)..groups.min((i + 1) * per) {
                let (w, s) = p.group(head.group0 + g * head.gstride);
                for (lane, &v) in dot4(kind, w, s, d, q).iter().enumerate() {
                    let row = g * ROWS + lane;
                    if row < head.rows {
                        push_top(top, k, row as u32, v);
                    }
                }
            }
        });
        // The shares are in ascending token order, so merging them in order
        // gives the same tie-breaking as one scan of the whole vector.
        let mut best = Vec::with_capacity(k + 1);
        for (i, v) in parts.into_iter().flatten() {
            push_top(&mut best, k, i, v);
        }
        let (b, o) = Self::mat_cost(head);
        self.prof.stop(t_head, Op::Head, self.layers.len(), b, o);
        self.prof.token_done(tk);
        Ok(best)
    }
}
