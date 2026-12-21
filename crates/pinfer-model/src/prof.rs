//! The `prof` feature: per-op, per-layer timers (the Arm generic counter),
//! with the bytes and operations each op moves, so that every op of the
//! decode pass can be set against the bandwidth and compute ceilings
//! (`harness/analysis/m6_roofline.py`). Without the feature every call
//! compiles to nothing.
//!
//! Timers run on the calling thread around an op, so an op includes the
//! fork/join of the pool and the slowest thread, which is what the pass
//! actually waits for.

#[cfg(feature = "prof")]
use std::sync::atomic::{AtomicU64, Ordering};

/// The timed steps of one decode token, or of one prefill call (M7: the
/// forward pass of several tokens is timed with the same ops, plus
/// [`Op::Panels`]; a "token" of the report is then one call).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Op {
    Embed,
    AttnNorm,
    ProjQ,
    ProjK,
    ProjV,
    ProjQkv,
    QkRope,
    Attn,
    ProjO,
    ResidualAttn,
    FfnNorm,
    ProjGate,
    ProjUp,
    ProjGateUp,
    Silu,
    ProjDown,
    ResidualFfn,
    FinalNorm,
    Head,
    /// Quantising a prefill product's input into the GEMM's token panels.
    Panels,
}

impl Op {
    pub const ALL: [Op; 20] = [
        Op::Embed,
        Op::AttnNorm,
        Op::ProjQ,
        Op::ProjK,
        Op::ProjV,
        Op::ProjQkv,
        Op::QkRope,
        Op::Attn,
        Op::ProjO,
        Op::ResidualAttn,
        Op::FfnNorm,
        Op::ProjGate,
        Op::ProjUp,
        Op::ProjGateUp,
        Op::Silu,
        Op::ProjDown,
        Op::ResidualFfn,
        Op::FinalNorm,
        Op::Head,
        Op::Panels,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Op::Embed => "embed",
            Op::AttnNorm => "attn_norm",
            Op::ProjQ => "proj_q",
            Op::ProjK => "proj_k",
            Op::ProjV => "proj_v",
            Op::ProjQkv => "proj_qkv",
            Op::QkRope => "qk_norm_rope_kv",
            Op::Attn => "attention",
            Op::ProjO => "proj_o",
            Op::ResidualAttn => "residual_attn",
            Op::FfnNorm => "ffn_norm",
            Op::ProjGate => "proj_gate",
            Op::ProjUp => "proj_up",
            Op::ProjGateUp => "proj_gate_up",
            Op::Silu => "silu_mul",
            Op::ProjDown => "proj_down",
            Op::ResidualFfn => "residual_ffn",
            Op::FinalNorm => "final_norm",
            Op::Head => "head",
            Op::Panels => "quantize_panels",
        }
    }
}

const N_OPS: usize = Op::ALL.len();
/// Fields per (op, layer) cell: ticks, calls, bytes, ops.
#[cfg(feature = "prof")]
const FIELDS: usize = 4;

/// A start time; zero-sized without the feature.
#[derive(Clone, Copy)]
pub(crate) struct Tick(#[cfg(feature = "prof")] u64);

pub(crate) struct Prof {
    #[cfg(feature = "prof")]
    cells: Vec<AtomicU64>,
    #[cfg(feature = "prof")]
    n_layers: usize,
    #[cfg(feature = "prof")]
    wall: AtomicU64,
    #[cfg(feature = "prof")]
    tokens: AtomicU64,
}

/// One op's totals over all calls since the last reset.
#[derive(Clone, Debug)]
pub struct OpRow {
    pub name: &'static str,
    /// Ticks per layer (the last entry of ops outside the layers is the only
    /// non-zero one).
    pub layer_ticks: Vec<u64>,
    pub ticks: u64,
    pub calls: u64,
    pub bytes: u64,
    pub ops: u64,
}

/// What the profiler saw: see [`crate::Model::prof_report`].
#[derive(Clone, Debug)]
pub struct ProfReport {
    /// Ticks per second.
    pub hz: u64,
    /// Decode tokens profiled.
    pub tokens: u64,
    /// Ticks from the start to the end of each profiled token, summed.
    pub wall_ticks: u64,
    pub ops: Vec<OpRow>,
}

impl ProfReport {
    /// Share of the token time the ops account for.
    pub fn coverage(&self) -> f64 {
        let sum: u64 = self.ops.iter().map(|o| o.ticks).sum();
        sum as f64 / self.wall_ticks.max(1) as f64
    }
}

impl Prof {
    #[cfg_attr(not(feature = "prof"), allow(unused_variables))]
    pub(crate) fn new(n_layers: usize) -> Prof {
        Prof {
            #[cfg(feature = "prof")]
            cells: (0..N_OPS * (n_layers + 1) * FIELDS)
                .map(|_| AtomicU64::new(0))
                .collect(),
            #[cfg(feature = "prof")]
            n_layers,
            #[cfg(feature = "prof")]
            wall: AtomicU64::new(0),
            #[cfg(feature = "prof")]
            tokens: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub(crate) fn start(&self) -> Tick {
        Tick(
            #[cfg(feature = "prof")]
            pinfer_kernels::counter::ticks(),
        )
    }

    /// Record `op` of `layer` (use `n_layers` for ops outside the layers),
    /// with the bytes it read and the operations it did.
    #[inline(always)]
    #[cfg_attr(not(feature = "prof"), allow(unused_variables))]
    pub(crate) fn stop(&self, t: Tick, op: Op, layer: usize, bytes: u64, ops: u64) {
        #[cfg(feature = "prof")]
        {
            let dt = pinfer_kernels::counter::ticks().wrapping_sub(t.0);
            let at = (op as usize * (self.n_layers + 1) + layer) * FIELDS;
            let c = &self.cells[at..at + FIELDS];
            c[0].fetch_add(dt, Ordering::Relaxed);
            c[1].fetch_add(1, Ordering::Relaxed);
            c[2].fetch_add(bytes, Ordering::Relaxed);
            c[3].fetch_add(ops, Ordering::Relaxed);
        }
    }

    /// Close the timing of one whole token.
    #[inline(always)]
    #[cfg_attr(not(feature = "prof"), allow(unused_variables))]
    pub(crate) fn token_done(&self, t: Tick) {
        #[cfg(feature = "prof")]
        {
            let dt = pinfer_kernels::counter::ticks().wrapping_sub(t.0);
            self.wall.fetch_add(dt, Ordering::Relaxed);
            self.tokens.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn reset(&self) {
        #[cfg(feature = "prof")]
        {
            for c in &self.cells {
                c.store(0, Ordering::Relaxed);
            }
            self.wall.store(0, Ordering::Relaxed);
            self.tokens.store(0, Ordering::Relaxed);
        }
    }

    /// `None` when built without the feature.
    pub(crate) fn report(&self) -> Option<ProfReport> {
        #[cfg(feature = "prof")]
        {
            let l = self.n_layers + 1;
            let get = |op: usize, layer: usize, f: usize| {
                self.cells[(op * l + layer) * FIELDS + f].load(Ordering::Relaxed)
            };
            let ops = Op::ALL
                .iter()
                .map(|&op| {
                    let i = op as usize;
                    let layer_ticks: Vec<u64> = (0..l).map(|y| get(i, y, 0)).collect();
                    OpRow {
                        name: op.name(),
                        ticks: layer_ticks.iter().sum(),
                        layer_ticks,
                        calls: (0..l).map(|y| get(i, y, 1)).sum(),
                        bytes: (0..l).map(|y| get(i, y, 2)).sum(),
                        ops: (0..l).map(|y| get(i, y, 3)).sum(),
                    }
                })
                .collect();
            Some(ProfReport {
                hz: pinfer_kernels::counter::ticks_hz(),
                tokens: self.tokens.load(Ordering::Relaxed),
                wall_ticks: self.wall.load(Ordering::Relaxed),
                ops,
            })
        }
        #[cfg(not(feature = "prof"))]
        None
    }
}

#[allow(dead_code)]
const _: () = assert!(N_OPS == 20);
