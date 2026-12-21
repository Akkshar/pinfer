//! Prefill products on the GEMM of [`pinfer_kernels::gemm`] (milestone M7).
//!
//! A product of a repacked Q8_0/Q4_0 matrix with `t >= GemmCfg::min_tokens`
//! tokens quantises the tokens once into activation panels and runs the
//! GEMM over a `tm × tn` grid of threads (weight groups × token panels).
//! Every output is bit-identical to the GEMV path it replaces (see the
//! kernel's numerics note), so the log-probabilities do not change.

use std::cell::RefCell;

use pinfer_gguf::GgmlType;
use pinfer_kernels::gemm::{self, Blocking, OutMat, PANEL, Panels, Weights};
use pinfer_kernels::quant::QK;

use pinfer_pool::Pool;

use crate::cache::KvElem;
use crate::forward::Attn;
use crate::ops::softmax;
use crate::packed::{Kind, Packed};
use crate::weights::{Mat, Model, Numerics};

/// How prefill products use the GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmCfg {
    /// Products of at least this many tokens use the GEMM; shorter ones
    /// (and all of them with 0) use the GEMV once per token.
    pub min_tokens: usize,
    /// Micro-tile shape and cache blocking.
    pub blocking: Blocking,
    /// Threads over (weight groups, token panels). `None`: all of them over
    /// the weight groups, which are the large operand.
    pub grid: Option<(usize, usize)>,
}

impl GemmCfg {
    /// The defaults until the M7 tile sweep picks them on the Pi.
    pub const DEFAULT: GemmCfg = GemmCfg {
        min_tokens: 2,
        blocking: Blocking::DEFAULT,
        grid: None,
    };
}

impl Default for GemmCfg {
    fn default() -> Self {
        GemmCfg::DEFAULT
    }
}

thread_local! {
    /// The unpacked Q4_0 weight strips of the calling thread's tiles.
    static SCRATCH: RefCell<Vec<i8>> = const { RefCell::new(Vec::new()) };
}

fn gemm_kind(k: Kind) -> gemm::Kind {
    match k {
        Kind::Q8 => gemm::Kind::Q8,
        Kind::Q4 => gemm::Kind::Q4,
    }
}

impl Model {
    /// Set how prefill products use the GEMM. The results do not depend on
    /// it.
    ///
    /// # Panics
    /// If the blocking has no kernel ([`Blocking::valid`]) or a grid
    /// dimension is zero.
    pub fn set_gemm(&mut self, cfg: GemmCfg) {
        assert!(cfg.blocking.valid(), "unsupported GEMM blocking {cfg:?}");
        assert!(
            cfg.grid.is_none_or(|(tm, tn)| tm > 0 && tn > 0),
            "GEMM grid dimensions must be positive"
        );
        self.gemm = cfg;
    }

    pub fn gemm(&self) -> GemmCfg {
        self.gemm
    }

    /// Whether the product of `m` with `t` tokens takes the GEMM.
    pub(crate) fn gemm_ok(&self, m: &Mat, t: usize) -> bool {
        self.numerics == Numerics::Quant
            && matches!(m.ty, GgmlType::Q8_0 | GgmlType::Q4_0)
            && m.packed.is_some()
            && self.gemm.min_tokens > 0
            && t >= self.gemm.min_tokens
    }

    /// Quantise `x` (`[t][cols]`) into `panels`, a panel per task.
    pub(crate) fn fill_panels(&self, x: &[f32], t: usize, cols: usize, panels: &mut Panels) {
        debug_assert_eq!(x.len(), t * cols);
        // Quantising is ~10 operations per value: worth threads much later
        // than a product.
        let threads = if 8 * t * cols < self.par_min_macs {
            1
        } else {
            self.threads
        };
        fill_panels_on(&self.pool, threads, x, t, cols, panels);
    }

    /// `out = W · x` for the repacked matrix `m` and the panels `x`
    /// (`out`: `[x.tokens()][m.rows]`).
    pub(crate) fn gemm_mat(&self, m: &Mat, x: &Panels, out: &mut [f32]) {
        let p = &self.packed[m.packed.expect("the GEMM needs repacked weights")];
        let threads = if m.rows * m.cols * x.tokens() < self.par_min_macs {
            1
        } else {
            self.threads
        };
        gemm_on(&self.pool, threads, &self.gemm, p, m, x, out);
    }

    /// [`Model::matmul`] with the input already quantised into `panels`
    /// when the GEMM applies (`Some`), else the general product of `x`.
    pub(crate) fn matmul_p(
        &self,
        m: &Mat,
        x: &[f32],
        t: usize,
        out: &mut [f32],
        panels: Option<&Panels>,
    ) {
        match panels {
            Some(p) if self.gemm_ok(m, t) => self.gemm_mat(m, p, out),
            _ => self.matmul(m, x, t, out),
        }
    }

    /// Quantise `x` into `buf` if the GEMM applies to `m` (and to the other
    /// matrices that share the input, which have the same type and shape
    /// class), returning the panels to pass to [`Model::matmul_p`].
    pub(crate) fn panels_for<'b>(
        &self,
        m: &Mat,
        x: &[f32],
        t: usize,
        buf: &'b mut Panels,
    ) -> Option<&'b Panels> {
        if !self.gemm_ok(m, t) {
            return None;
        }
        self.fill_panels(x, t, m.cols, buf);
        Some(buf)
    }
}

/// Quantise `x` (`[t][cols]`) into `panels` on up to `threads` threads of
/// `pool`, a panel per task.
pub(crate) fn fill_panels_on(
    pool: &Pool,
    threads: usize,
    x: &[f32],
    t: usize,
    cols: usize,
    panels: &mut Panels,
) {
    debug_assert_eq!(x.len(), t * cols);
    panels.reset(t, cols);
    let (ql, sl) = (panels.panel_q_len(), panels.panel_s_len());
    let (q, s) = panels.parts_mut();
    pool.par_zip_chunks_mut(q, ql, s, sl, threads, |first, qp, sp| {
        for (k, (qq, ss)) in qp
            .chunks_exact_mut(ql)
            .zip(sp.chunks_exact_mut(sl))
            .enumerate()
        {
            let p = first + k;
            let lo = p * PANEL * cols;
            let hi = ((p + 1) * PANEL * cols).min(x.len());
            gemm::quantize_panel(&x[lo..hi], cols, qq, ss);
        }
    });
}

/// The grid of cells (over weight groups, over token panels) of a product
/// that may use `threads` threads. A grid given by [`GemmCfg::grid`] may
/// have more cells than threads; each thread then takes every
/// `threads`-th cell.
fn gemm_grid(cfg: &GemmCfg, groups: usize, panels: usize, threads: usize) -> (usize, usize) {
    if threads <= 1 {
        return (1, 1);
    }
    if let Some((tm, tn)) = cfg.grid {
        return (tm.min(groups).max(1), tn.min(panels).max(1));
    }
    let tm = threads.min(groups).max(1);
    (tm, (threads / tm).min(panels).max(1))
}

/// `out = W · x` for the matrix `m` held in `p` and the panels `x`
/// (`out`: `[x.tokens()][m.rows]`), on up to `threads` threads of `pool`.
pub(crate) fn gemm_on(
    pool: &Pool,
    threads: usize,
    cfg: &GemmCfg,
    p: &Packed,
    m: &Mat,
    x: &Panels,
    out: &mut [f32],
) {
    let t = x.tokens();
    assert_eq!(out.len(), t * m.rows, "gemm: bad output length");
    assert_eq!(x.blocks() * QK, m.cols, "gemm: panels of another width");
    let (g0, stride) = (m.group0, m.gstride);
    let group = move |i: usize| p.group(g0 + i * stride);
    let w = Weights {
        kind: gemm_kind(p.kind()),
        rows: m.rows,
        blocks: m.cols / QK,
        group: &group,
    };
    let om = OutMat::new(out, t, m.rows, m.rows);
    let (groups, panels) = (w.groups(), x.panels());
    let (tm, tn) = gemm_grid(cfg, groups, panels, threads);
    let blk = cfg.blocking;
    let w = &w;
    let cells = tm * tn;
    let active = cells.min(threads).min(pool.threads()).max(1);
    pool.broadcast(active, |i| {
        for cell in (i..cells).step_by(active) {
            let gr = gemm::split_range(groups, tm, cell / tn);
            let pr = gemm::split_range(panels, tn, cell % tn);
            if gr.0 == gr.1 || pr.0 == pr.1 {
                continue;
            }
            SCRATCH.with(|s| {
                // SAFETY: the grid cells are disjoint (group ranges × panel
                // ranges) and each runs on one thread, so no two threads
                // write the same output, and `out` stays borrowed until
                // `broadcast` returns.
                unsafe { gemm::gemm_part(w, x, om, gr, pr, &blk, &mut s.borrow_mut()) }
            });
        }
    });
}

/// Query rows per attention tile: the keys and values of a KV head are
/// read once per tile, for its `ATTN_ROWS * group` query heads.
pub(crate) const ATTN_ROWS: usize = 16;

thread_local! {
    /// The scores of the calling thread's attention tile.
    static ATTN_SCORES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// The output `[t][q_dim]` of the attention, written by the tiles of all
/// threads at disjoint (row, head) places.
#[derive(Clone, Copy)]
struct AttnOut(*mut f32);

// SAFETY: only used by `attend_tiled`, whose tiles write disjoint places of
// an output that stays mutably borrowed until all of them have finished.
unsafe impl Send for AttnOut {}
// SAFETY: as above.
unsafe impl Sync for AttnOut {}

/// Causal attention of the `t` query rows of a call (`q`: `[t][q_dim]`,
/// `out`: `[t][q_dim]`) over the cached keys and values, in tiles of
/// [`ATTN_ROWS`] query rows by one KV head, on up to `threads` threads.
///
/// For every query row and head the operations are those of
/// [`crate::forward::attend`] in the same order: the same score dots, the
/// same softmax over the same keys, and the value rows added in key order.
/// So the output is bit-identical; only the loops are interchanged, so that
/// each key and value row is read once per tile instead of once per query.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_tiled<E: KvElem>(
    pool: &Pool,
    threads: usize,
    g: &Attn,
    kc: &[E],
    vc: &[E],
    q: &[f32],
    t: usize,
    out: &mut [f32],
) {
    assert!(
        q.len() == t * g.q_dim && out.len() == t * g.q_dim,
        "attend_tiled: bad lengths"
    );
    let n_kv = g.n_head / g.group;
    let items = n_kv * t.div_ceil(ATTN_ROWS);
    let active = threads.min(items).min(pool.threads()).max(1);
    let o = AttnOut(out.as_mut_ptr());
    // Items run row-block-major and are dealt out round-robin, so that every
    // thread gets early (short) and late (long) query rows.
    pool.broadcast(active, |i| {
        ATTN_SCORES.with(|s| {
            let mut s = s.borrow_mut();
            for item in (i..items).step_by(active) {
                let (kvh, rb) = (item % n_kv, item / n_kv);
                let rows = (rb * ATTN_ROWS, ((rb + 1) * ATTN_ROWS).min(t));
                // SAFETY: tile (kvh, rows) writes only rows `rows` of the
                // heads of `kvh`; the items are distinct, and `out` stays
                // borrowed until `broadcast` returns.
                unsafe { attn_tile(g, kc, vc, q, kvh, rows, o, &mut s) };
            }
        });
    });
}

/// One tile of [`attend_tiled`]: query rows `rows.0 .. rows.1`, the query
/// heads of KV head `kvh`.
///
/// # Safety
/// No other thread may access those places of the output meanwhile.
#[allow(clippy::too_many_arguments)]
unsafe fn attn_tile<E: KvElem>(
    g: &Attn,
    kc: &[E],
    vc: &[E],
    q: &[f32],
    kvh: usize,
    rows: (usize, usize),
    out: AttnOut,
    scores: &mut Vec<f32>,
) {
    let (hd, q_dim, kv_dim, group) = (g.hd, g.q_dim, g.kv_dim, g.group);
    let (r0, r1) = rows;
    // Keys of the last row; row `ti` attends to the first `pos0 + ti + 1`.
    let n = g.pos0 + r1;
    scores.clear();
    scores.resize((r1 - r0) * group * n, 0.0);
    let row = |ti: usize, hh: usize| ((ti - r0) * group + hh) * n;
    // The rows that attend to key `p`.
    let first_row = |p: usize| r0.max(p.saturating_sub(g.pos0));
    for p in 0..n {
        let at = p * kv_dim + kvh * hd;
        let k = &kc[at..at + hd];
        for ti in first_row(p)..r1 {
            for hh in 0..group {
                let h = kvh * group + hh;
                let qh = &q[ti * q_dim + h * hd..ti * q_dim + (h + 1) * hd];
                scores[row(ti, hh) + p] = E::dot(qh, k) * g.scale;
            }
        }
    }
    for ti in r0..r1 {
        for hh in 0..group {
            let r = row(ti, hh);
            softmax(&mut scores[r..r + g.pos0 + ti + 1]);
        }
    }
    let head_out = |ti: usize, h: usize| {
        // SAFETY: head `h` of row `ti` is `hd` values inside the output, at a
        // place only this tile writes (caller).
        unsafe { std::slice::from_raw_parts_mut(out.0.add(ti * q_dim + h * hd), hd) }
    };
    for ti in r0..r1 {
        for hh in 0..group {
            head_out(ti, kvh * group + hh).fill(0.0);
        }
    }
    for p in 0..n {
        let at = p * kv_dim + kvh * hd;
        let v = &vc[at..at + hd];
        for ti in first_row(p)..r1 {
            for hh in 0..group {
                E::axpy(head_out(ti, kvh * group + hh), scores[row(ti, hh) + p], v);
            }
        }
    }
}
