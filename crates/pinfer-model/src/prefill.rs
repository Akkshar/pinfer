//! Prefill products on the GEMM of [`pinfer_kernels::gemm`] (milestone M7).
//!
//! A product of a repacked Q8_0/Q4_0 matrix with `t >= GemmCfg::min_tokens`
//! tokens quantises the tokens once into activation panels and runs the
//! GEMM over a `tm × tn` grid of threads (weight groups × token panels).
//! Every output is bit-identical to the GEMV path it replaces (see the
//! kernel's numerics note), so the log-probabilities do not change.

use std::cell::RefCell;

use pinfer_gguf::GgmlType;
use pinfer_kernels::attn;
use pinfer_kernels::gemm::{self, Blocking, OutMat, PANEL, Panels, Weights};
use pinfer_kernels::quant::QK;

use pinfer_pool::Pool;

use crate::cache::KvElem;
use crate::forward::Attn;
use crate::ops::{dot, softmax};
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
    /// The defaults. [`Blocking::DEFAULT`] says which sweeps on the Pi chose the blocking.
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

    /// Quantise `x` (`[t][cols]`) into `panels`, a panel per task,
    /// on up to `limit` threads.
    pub(crate) fn fill_panels(
        &self,
        x: &[f32],
        t: usize,
        cols: usize,
        panels: &mut Panels,
        limit: usize,
    ) {
        debug_assert_eq!(x.len(), t * cols);
        // Quantising is ~10 operations per value: worth threads much later
        // than a product.
        let threads = self.job_threads(8 * t * cols, limit);
        fill_panels_on(&self.pool, threads, x, t, cols, panels);
    }

    /// `out = W · x` for the repacked matrix `m` and the panels `x`
    /// (`out`: `[x.tokens()][m.rows]`), on up to `limit` threads.
    pub(crate) fn gemm_mat(&self, m: &Mat, x: &Panels, out: &mut [f32], limit: usize) {
        let p = &self.packed[m.packed.expect("the GEMM needs repacked weights")];
        let threads = self.job_threads(m.rows * m.cols * x.tokens(), limit);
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
            Some(p) if self.gemm_ok(m, t) => self.gemm_mat(m, p, out, self.threads),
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
        self.fill_panels(x, t, m.cols, buf, self.threads);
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

/// Keys (or values) per block of an attention tile. A block and the packed
/// queries fit in L1 together, and its scores for one query are one cache
/// line.
const ATTN_KEYS: usize = 16;

/// The buffers of an attention tile.
#[derive(Default)]
struct AttnScratch {
    /// `[query][key]`.
    scores: Vec<f32>,
    /// `[query][head_dim]`.
    q: Vec<f32>,
    /// `[query][head_dim]`.
    out: Vec<f32>,
    /// A block of keys or values as f32, `[key][head_dim]`.
    kv: Vec<f32>,
}

thread_local! {
    /// The buffers of the calling thread's attention tile.
    static ATTN_SCRATCH: RefCell<AttnScratch> = RefCell::default();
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

// Threads used by this thread's last `attend_tiled` call.
#[cfg(test)]
thread_local! {
    pub(crate) static LAST_ACTIVE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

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
    assert!(
        (g.pos0 + t) * g.hd <= g.head_stride,
        "attend_tiled: more keys than the cache holds"
    );
    let n_kv = g.n_head / g.group;
    let items = n_kv * t.div_ceil(ATTN_ROWS);
    let active = threads.min(items).min(pool.threads()).max(1);
    #[cfg(test)]
    LAST_ACTIVE.set(active);
    let o = AttnOut(out.as_mut_ptr());
    // Items run row-block-major and are dealt out round-robin, so that every
    // thread gets early (short) and late (long) query rows.
    pool.broadcast(active, |i| {
        ATTN_SCRATCH.with(|s| {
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
/// The tile's queries and outputs are packed: in `q` and `out` the rows are
/// `q_dim` floats apart, often a large power of two, where they would evict
/// each other from L1. Keys and values are widened [`ATTN_KEYS`] at a time
/// and then used by every query of the tile.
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
    s: &mut AttnScratch,
) {
    let (hd, group) = (g.hd, g.group);
    let (r0, r1) = rows;
    // The queries of the tile: head `hh` of row `ti` is number
    // `(ti - r0) * group + hh`, at `place` in the call's `[t][q_dim]`.
    let nq = (r1 - r0) * group;
    let place = |i: usize| (r0 + i / group) * g.q_dim + (kvh * group + i % group) * hd;
    // Query `i` attends to the first `keys(i)` keys, more for later rows.
    let keys = |i: usize| g.pos0 + r0 + i / group + 1;
    // Keys of the last row, and the length of a row of scores.
    let n = g.pos0 + r1;
    let blocks = || (0..n).step_by(ATTN_KEYS).map(|p| (p, n.min(p + ATTN_KEYS)));
    let widen = |buf: &mut [f32], c: &[E], (p0, p1): (usize, usize)| {
        for (p, b) in (p0..p1).zip(buf.chunks_exact_mut(hd)) {
            let at = kvh * g.head_stride + p * hd;
            E::widen(b, &c[at..at + hd]);
        }
    };

    s.q.clear();
    for i in 0..nq {
        s.q.extend_from_slice(&q[place(i)..place(i) + hd]);
    }
    s.out.clear();
    s.out.resize(nq * hd, 0.0);
    s.kv.resize(ATTN_KEYS * hd, 0.0);
    // Every score that is read below is written first.
    s.scores.resize(nq * n, 0.0);

    for (p0, p1) in blocks() {
        widen(&mut s.kv, kc, (p0, p1));
        for i in (0..nq).step_by(4) {
            let m = (nq - i).min(4);
            let qs = &s.q[i * hd..(i + m) * hd];
            // Four queries may span rows; the earlier ones then get a few
            // scores past their last key, which nothing reads.
            for p in p0..p1.min(keys(i + m - 1)) {
                let k = &s.kv[(p - p0) * hd..(p - p0 + 1) * hd];
                if m == 4 {
                    for (j, d) in attn::dot4(qs, k).into_iter().enumerate() {
                        s.scores[(i + j) * n + p] = d * g.scale;
                    }
                } else {
                    for (j, qh) in qs.chunks_exact(hd).enumerate() {
                        s.scores[(i + j) * n + p] = dot(qh, k) * g.scale;
                    }
                }
            }
        }
    }
    for i in 0..nq {
        softmax(&mut s.scores[i * n..i * n + keys(i)]);
    }
    for (p0, p1) in blocks() {
        widen(&mut s.kv, vc, (p0, p1));
        for (i, o) in s.out.chunks_exact_mut(hd).enumerate() {
            let p1 = p1.min(keys(i));
            if p0 >= p1 {
                continue;
            }
            let (w4, w1) = s.scores[i * n + p0..i * n + p1].as_chunks::<4>();
            let (v4, v1) = s.kv[..(p1 - p0) * hd].split_at(4 * w4.len() * hd);
            for (&w, v) in w4.iter().zip(v4.chunks_exact(4 * hd)) {
                attn::axpy4(o, w, v);
            }
            for (&w, v) in w1.iter().zip(v1.chunks_exact(hd)) {
                <f32 as KvElem>::axpy(o, w, v);
            }
        }
    }
    for (i, o) in s.out.chunks_exact(hd).enumerate() {
        // SAFETY: `hd` values inside the output, at a place that only this
        // tile accesses (caller).
        unsafe { std::ptr::copy_nonoverlapping(o.as_ptr(), out.0.add(place(i)), hd) };
    }
}
