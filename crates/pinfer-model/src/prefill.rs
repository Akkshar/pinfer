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

use crate::packed::Kind;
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
        panels.reset(t, cols);
        let (ql, sl) = (panels.panel_q_len(), panels.panel_s_len());
        // Quantising is ~10 operations per value: worth threads much later
        // than a product.
        let threads = if 8 * t * cols < self.par_min_macs {
            1
        } else {
            self.threads
        };
        let (q, s) = panels.parts_mut();
        self.pool
            .par_zip_chunks_mut(q, ql, s, sl, threads, |first, qp, sp| {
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

    /// The grid of cells (over weight groups, over token panels) of a
    /// product that may use `threads` threads. A grid given by
    /// [`GemmCfg::grid`] may have more cells than threads; each thread then
    /// takes every `threads`-th cell.
    fn gemm_grid(&self, groups: usize, panels: usize, threads: usize) -> (usize, usize) {
        if threads <= 1 {
            return (1, 1);
        }
        if let Some((tm, tn)) = self.gemm.grid {
            return (tm.min(groups).max(1), tn.min(panels).max(1));
        }
        let tm = threads.min(groups).max(1);
        (tm, (threads / tm).min(panels).max(1))
    }

    /// `out = W · x` for the repacked matrix `m` and the panels `x`
    /// (`out`: `[x.tokens()][m.rows]`).
    pub(crate) fn gemm_mat(&self, m: &Mat, x: &Panels, out: &mut [f32]) {
        let p = &self.packed[m.packed.expect("the GEMM needs repacked weights")];
        let t = x.tokens();
        assert_eq!(out.len(), t * m.rows, "gemm_mat: bad output length");
        assert_eq!(x.blocks() * QK, m.cols, "gemm_mat: panels of another width");
        let (g0, stride) = (m.group0, m.gstride);
        let group = move |i: usize| p.group(g0 + i * stride);
        let w = Weights {
            kind: gemm_kind(p.kind()),
            rows: m.rows,
            blocks: m.cols / QK,
            group: &group,
        };
        let om = OutMat::new(out, t, m.rows, m.rows);
        let threads = if m.rows * m.cols * t < self.par_min_macs {
            1
        } else {
            self.threads
        };
        let (groups, panels) = (w.groups(), x.panels());
        let (tm, tn) = self.gemm_grid(groups, panels, threads);
        let blk = self.gemm.blocking;
        let w = &w;
        let cells = tm * tn;
        let active = cells.min(threads).min(self.pool.threads()).max(1);
        self.pool.broadcast(active, |i| {
            for cell in (i..cells).step_by(active) {
                let gr = gemm::split_range(groups, tm, cell / tn);
                let pr = gemm::split_range(panels, tn, cell % tn);
                if gr.0 == gr.1 || pr.0 == pr.1 {
                    continue;
                }
                SCRATCH.with(|s| {
                    // SAFETY: the grid cells are disjoint (group ranges ×
                    // panel ranges) and each runs on one thread, so no two
                    // threads write the same output, and `out` stays
                    // borrowed until `broadcast` returns.
                    unsafe { gemm::gemm_part(w, x, om, gr, pr, &blk, &mut s.borrow_mut()) }
                });
            }
        });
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
