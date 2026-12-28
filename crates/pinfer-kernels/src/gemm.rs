//! Prefill matrix-matrix kernels over the repacked four-row weight groups
//! (milestone M7, PLAN.md §3.5 "Prefill GEMM").
//!
//! * **Activation panels.** The tokens of a call are quantised to Q8_0 as in
//!   decode and stored in panels of [`PANEL`] = 4 tokens. For each 32-element
//!   block a panel holds 128 bytes: eight 16-byte vectors, vector `j` holding
//!   elements `4j .. 4j+4` of token 0, then of tokens 1, 2 and 3. Its scales
//!   are 8 floats per block: the four tokens' `d`, then the same divided by 16
//!   (what the Q4_0 arithmetic multiplies with, see [`crate::q4x4`]).
//! * **Weights.** A Q8_0 group of [`crate::q8x4`] is used as it is: its vector
//!   `j` holds elements `4j .. 4j+4` of rows 0..3. A Q4_0 group of
//!   [`crate::q4x4`] is first unpacked by [`unpack_q4`] into the same layout,
//!   holding `16 * w` (the offset fold), once per group and tile.
//! * **Micro-kernel.** One `sdot` by element (`vdotq_laneq_s32`) of weight
//!   vector `j` with lane `c` of panel vector `j` adds four elements of rows
//!   0..3 times token `c`. A tile of `GM` groups × `PN` panels keeps
//!   `GM * PN * 4` integer and as many float accumulators in registers.
//!
//! **Numerics.** Per block the integer sum is exact, and the float update is
//! the one of the GEMV, in the same order and without fused multiply-add:
//! `acc += isum * (dw * dx)` for Q8_0 and `acc += (isum16 * dw) * dx16` for
//! Q4_0. So every output is **bit-identical** to [`crate::q8x4::gemv`] /
//! [`crate::q4x4::gemv`] on the same row and token, and therefore to ggml's
//! scalar block dots (`crate::quant`), whatever the tile shape, blocking or
//! thread count.
//!
//! **Integer to float without a conversion.** The NEON tile starts each
//! integer sum at [`FLOAT_BIAS`] instead of 0. Read as an `f32`, the finished
//! register is then exactly 12582912 + sum, and subtracting 12582912 gives the
//! sum: the same bits as `scvtf`, for one instruction that both vector pipes
//! take. It is exact while |sum| <= 2^22; a block's sum is at most
//! 32 * 128 * 128 = 524288 (for Q4_0 too: its weights are `16 * w`, in
//! -128..=112). An activation of -128 needs a block whose largest value is so
//! small that the inverse of its scale overflows; that scale is stored as 0.

use half::f16;

use crate::quant::{QK, quantize_row_q8_0};

/// Tokens per activation panel.
pub const PANEL: usize = 4;
/// Quant bytes of one block of a panel (and of a Q8_0-layout group).
pub const PANEL_BYTES: usize = PANEL * QK;
/// Scale floats of one block of a panel: `d` of each token, then `d / 16`.
pub const PANEL_SCALES: usize = 2 * PANEL;
/// Rows per weight group.
pub const ROWS: usize = 4;
/// Scale bytes of one block of a weight group (four fp16).
pub const GROUP_SCALE_BYTES: usize = 2 * ROWS;
/// Quant bytes of one block of a stored Q4_0 group.
pub const Q4_GROUP_BYTES: usize = ROWS * QK / 2;

/// 1.5 * 2^23 = 12582912.0 as bits. Adding an integer of up to 22 bits plus
/// sign to it as an `i32` adds the same amount to the value as an `f32`,
/// because one unit in the last place is 1.0 there.
pub const FLOAT_BIAS: i32 = 0x4B40_0000;

/// The stored weight type, which fixes the float arithmetic per block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Q8_0 groups ([`crate::q8x4`]).
    Q8,
    /// Q4_0 groups ([`crate::q4x4`]), unpacked by [`unpack_q4`] first.
    Q4,
}

/// A byte buffer whose start is 16-byte aligned, so that no 16-byte vector
/// load of a block crosses a cache line.
#[derive(Clone, Debug, Default)]
struct Aligned {
    buf: Vec<u128>,
    len: usize,
}

impl Aligned {
    fn resize_zeroed(&mut self, len: usize) {
        self.buf.clear();
        self.buf.resize(len.div_ceil(16), 0);
        self.len = len;
    }

    fn as_slice(&self) -> &[i8] {
        // SAFETY: `buf` holds at least `len` initialised bytes, and i8 has no
        // alignment requirement or invalid bit patterns.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr().cast::<i8>(), self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [i8] {
        // SAFETY: as in `as_slice`, and `self` is borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<i8>(), self.len) }
    }
}

/// The activations of one product, quantised to Q8_0 in panels of four
/// tokens. Tokens past the end of the last panel are zero (scale 0), so they
/// add nothing and their outputs are dropped.
#[derive(Clone, Debug, Default)]
pub struct Panels {
    tokens: usize,
    blocks: usize,
    q: Aligned,
    s: Vec<f32>,
}

impl Panels {
    /// Zeroed panels for `tokens` rows of `cols` values (a multiple of 32).
    pub fn new(tokens: usize, cols: usize) -> Panels {
        let mut p = Panels::default();
        p.reset(tokens, cols);
        p
    }

    /// Reuse the allocation for a new shape; the contents become zero.
    ///
    /// # Panics
    /// If `cols` is not a multiple of 32.
    pub fn reset(&mut self, tokens: usize, cols: usize) {
        assert!(
            cols.is_multiple_of(QK),
            "Panels: cols must be a multiple of 32"
        );
        self.tokens = tokens;
        self.blocks = cols / QK;
        let panels = tokens.div_ceil(PANEL);
        self.q.resize_zeroed(panels * self.blocks * PANEL_BYTES);
        self.s.clear();
        self.s.resize(panels * self.blocks * PANEL_SCALES, 0.0);
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// 32-element blocks per token.
    pub fn blocks(&self) -> usize {
        self.blocks
    }

    pub fn panels(&self) -> usize {
        self.tokens.div_ceil(PANEL)
    }

    /// Quant bytes of one panel.
    pub fn panel_q_len(&self) -> usize {
        self.blocks * PANEL_BYTES
    }

    /// Scale floats of one panel.
    pub fn panel_s_len(&self) -> usize {
        self.blocks * PANEL_SCALES
    }

    /// Quants and scales of panel `p`.
    #[inline]
    pub fn panel(&self, p: usize) -> (&[i8], &[f32]) {
        let (ql, sl) = (self.panel_q_len(), self.panel_s_len());
        (
            &self.q.as_slice()[p * ql..(p + 1) * ql],
            &self.s[p * sl..(p + 1) * sl],
        )
    }

    /// All quants and all scales, mutably, for filling the panels in
    /// parallel (chunks of [`Panels::panel_q_len`] and
    /// [`Panels::panel_s_len`]).
    pub fn parts_mut(&mut self) -> (&mut [i8], &mut [f32]) {
        (self.q.as_mut_slice(), &mut self.s)
    }

    /// Quantise all `tokens` rows of `x` (`[tokens][cols]`) on this thread.
    pub fn quantize(&mut self, x: &[f32]) {
        let cols = self.blocks * QK;
        assert_eq!(x.len(), self.tokens * cols, "Panels::quantize: bad length");
        let (ql, sl) = (self.panel_q_len(), self.panel_s_len());
        let (q, s) = (self.q.as_mut_slice(), &mut self.s);
        for (p, (qp, sp)) in q
            .chunks_exact_mut(ql)
            .zip(s.chunks_exact_mut(sl))
            .enumerate()
        {
            let lo = p * PANEL * cols;
            let hi = ((p + 1) * PANEL * cols).min(x.len());
            quantize_panel(&x[lo..hi], cols, qp, sp);
        }
    }
}

/// Quantise up to four token rows `x` (`[rows][cols]`) into one panel
/// (`q`: `blocks * 128` bytes, `s`: `blocks * 8` floats). Missing rows are
/// written as zeros.
///
/// # Panics
/// If the lengths do not agree.
pub fn quantize_panel(x: &[f32], cols: usize, q: &mut [i8], s: &mut [f32]) {
    let nb = cols / QK;
    let rows = x.len() / cols.max(1);
    assert!(
        cols.is_multiple_of(QK)
            && x.len() == rows * cols
            && rows <= PANEL
            && q.len() == nb * PANEL_BYTES
            && s.len() == nb * PANEL_SCALES,
        "quantize_panel: bad lengths"
    );
    let mut d = [0f32; 1];
    let mut qb = [0i8; QK];
    for c in 0..PANEL {
        for b in 0..nb {
            let sb = &mut s[b * PANEL_SCALES..(b + 1) * PANEL_SCALES];
            let blk = &mut q[b * PANEL_BYTES..(b + 1) * PANEL_BYTES];
            if c < rows {
                quantize_row_q8_0(
                    &x[c * cols + b * QK..c * cols + (b + 1) * QK],
                    &mut d,
                    &mut qb,
                );
                sb[c] = d[0];
                // Exact: a power-of-two scaling of a value that came from fp16.
                sb[PANEL + c] = d[0] * 0.0625;
            } else {
                d[0] = 0.0;
                qb.fill(0);
                sb[c] = 0.0;
                sb[PANEL + c] = 0.0;
            }
            for j in 0..QK / 4 {
                blk[j * 16 + 4 * c..j * 16 + 4 * c + 4].copy_from_slice(&qb[4 * j..4 * j + 4]);
            }
        }
    }
}

/// Unpack a stored Q4_0 group ([`crate::q4x4`], `blocks * 64` bytes) into the
/// Q8_0 group layout (`blocks * 128` bytes) holding `16 * w`: vector `k` of a
/// block becomes vector `k` (low nibbles, elements `4k..`) and vector `4 + k`
/// (high nibbles, elements `16 + 4k..`).
///
/// # Panics
/// If the lengths do not agree.
pub fn unpack_q4(quants: &[u8], out: &mut [i8]) {
    let nb = quants.len() / Q4_GROUP_BYTES;
    assert!(
        quants.len() == nb * Q4_GROUP_BYTES && out.len() == nb * PANEL_BYTES,
        "unpack_q4: bad lengths"
    );
    #[cfg(target_arch = "aarch64")]
    if matches!(crate::active_isa(), crate::Isa::Dotprod) {
        // SAFETY: active_isa() returns Dotprod only on a CPU with NEON, and
        // the lengths were just checked.
        return unsafe { neon::unpack_q4(quants, out) };
    }
    for (src, dst) in quants
        .as_chunks::<Q4_GROUP_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<PANEL_BYTES>().0)
    {
        for (i, &v) in src.iter().enumerate() {
            dst[i] = (v << 4) as i8;
            dst[64 + i] = (v & 0xf0) as i8;
        }
    }
}

/// The accumulators of a tile: `acc[g][p][c][r]` is row `r` of group `g`
/// times token `c` of panel `p`.
pub type Acc<const GM: usize, const PN: usize> = [[[[f32; ROWS]; PANEL]; PN]; GM];

fn check_tile<const GM: usize, const PN: usize>(
    w: &[&[i8]; GM],
    ws: &[&[u8]; GM],
    x: &[&[i8]; PN],
    xs: &[&[f32]; PN],
) -> usize {
    assert!(GM > 0 && PN > 0, "gemm tile: empty shape");
    let nb = w[0].len() / PANEL_BYTES;
    for g in 0..GM {
        assert!(
            w[g].len() == nb * PANEL_BYTES && ws[g].len() == nb * GROUP_SCALE_BYTES,
            "gemm tile: bad weight lengths"
        );
    }
    for p in 0..PN {
        assert!(
            x[p].len() == nb * PANEL_BYTES && xs[p].len() == nb * PANEL_SCALES,
            "gemm tile: bad panel lengths"
        );
    }
    nb
}

/// Accumulate `GM` weight groups (`w`: Q8_0 layout, `16 * w` for Q4_0; `ws`:
/// their fp16 scales) times `PN` panels (`x`, `xs`) over all their blocks
/// into `acc`, block by block. Start from zeros for a whole product, or from
/// the previous values to continue over the next blocks of the same outputs.
///
/// # Panics
/// If the lengths do not agree.
pub fn tile<const GM: usize, const PN: usize>(
    kind: Kind,
    w: [&[i8]; GM],
    ws: [&[u8]; GM],
    x: [&[i8]; PN],
    xs: [&[f32]; PN],
    acc: &mut Acc<GM, PN>,
) {
    let nb = check_tile(&w, &ws, &x, &xs);
    #[cfg(target_arch = "aarch64")]
    if matches!(crate::active_isa(), crate::Isa::Dotprod) {
        // The sums are `acc[g][p][c]`, four floats each, so consecutive tokens
        // are ROWS floats apart and consecutive groups PN * PANEL * ROWS.
        let sums = neon::Sums {
            ptr: acc.as_mut_ptr().cast(),
            group: PN * PANEL * ROWS,
            token: ROWS,
            zero: false,
        };
        // SAFETY: active_isa() returns Dotprod only when the CPU has dotprod,
        // every slice holds `nb` blocks (checked above), and `sums` covers
        // exactly `acc`, which is borrowed mutably here.
        unsafe {
            match kind {
                Kind::Q8 => neon::tile::<GM, PN, false>(nb, &w, &ws, &x, &xs, sums),
                Kind::Q4 => neon::tile::<GM, PN, true>(nb, &w, &ws, &x, &xs, sums),
            }
        }
        return;
    }
    tile_scalar_body(kind, nb, &w, &ws, &x, &xs, acc);
}

/// The scalar reference of [`tile`].
///
/// # Panics
/// If the lengths do not agree.
pub fn tile_scalar<const GM: usize, const PN: usize>(
    kind: Kind,
    w: [&[i8]; GM],
    ws: [&[u8]; GM],
    x: [&[i8]; PN],
    xs: [&[f32]; PN],
    acc: &mut Acc<GM, PN>,
) {
    let nb = check_tile(&w, &ws, &x, &xs);
    tile_scalar_body(kind, nb, &w, &ws, &x, &xs, acc);
}

fn tile_scalar_body<const GM: usize, const PN: usize>(
    kind: Kind,
    nb: usize,
    w: &[&[i8]; GM],
    ws: &[&[u8]; GM],
    x: &[&[i8]; PN],
    xs: &[&[f32]; PN],
    acc: &mut Acc<GM, PN>,
) {
    for b in 0..nb {
        for g in 0..GM {
            let wb = &w[g][b * PANEL_BYTES..(b + 1) * PANEL_BYTES];
            let sb = &ws[g][b * GROUP_SCALE_BYTES..(b + 1) * GROUP_SCALE_BYTES];
            for p in 0..PN {
                let xb = &x[p][b * PANEL_BYTES..(b + 1) * PANEL_BYTES];
                let db = &xs[p][b * PANEL_SCALES..(b + 1) * PANEL_SCALES];
                for c in 0..PANEL {
                    for r in 0..ROWS {
                        let mut isum = 0i32;
                        for j in 0..QK / 4 {
                            for e in 0..4 {
                                isum += i32::from(wb[j * 16 + 4 * r + e])
                                    * i32::from(xb[j * 16 + 4 * c + e]);
                            }
                        }
                        let dw =
                            f16::from_bits(u16::from_le_bytes([sb[2 * r], sb[2 * r + 1]])).to_f32();
                        let o = &mut acc[g][p][c][r];
                        match kind {
                            Kind::Q8 => *o += isum as f32 * (dw * db[c]),
                            Kind::Q4 => *o += (isum as f32 * dw) * db[PANEL + c],
                        }
                    }
                }
            }
        }
    }
}

/// The tile shape and cache blocking of [`gemm_part`]. The results do not
/// depend on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blocking {
    /// Weight groups per micro-tile (1 to 3): `4 * gm` rows.
    pub gm: usize,
    /// Panels per micro-tile (1 or 2): `4 * pn` tokens.
    pub pn: usize,
    /// Tokens per chunk whose panels are reused from L2 across all the
    /// weight groups of a thread (rounded up to a multiple of 4).
    pub nc: usize,
    /// Blocks per K chunk: the length of the weight and panel strips the
    /// micro-tile streams from L1.
    pub kc: usize,
}

impl Blocking {
    /// The tile and blocking M7's window-1 sweep chose on the Pi: one row
    /// group by two panels (4 rows x 8 tokens), the least GEMM time for a
    /// Qwen3-1.7B layer at T = 1 and T = 4 for Q8_0 and Q4_0, and the fastest
    /// pp512 at T = 4 (`data/derived/m7-window1/window1.md`). NC and KC were
    /// 64 until full tiles kept their sums in the output; since then 128 is
    /// faster on every layer shape (`docs/prefill-q4-plan.md`).
    pub const DEFAULT: Blocking = Blocking {
        gm: 1,
        pn: 2,
        nc: 128,
        kc: 128,
    };

    /// Whether the shape is one [`gemm_part`] has a kernel for.
    pub fn valid(&self) -> bool {
        (1..=3).contains(&self.gm) && (1..=2).contains(&self.pn) && self.nc > 0 && self.kc > 0
    }
}

impl Default for Blocking {
    fn default() -> Self {
        Blocking::DEFAULT
    }
}

/// A weight matrix as four-row groups: `group(i)` returns the stored quants
/// and fp16 scales of rows `4i .. 4i + 4`, all `blocks` blocks.
pub struct Weights<'a> {
    pub kind: Kind,
    /// Rows of the matrix (the last group may be partly padding).
    pub rows: usize,
    pub blocks: usize,
    pub group: &'a (dyn Fn(usize) -> (&'a [u8], &'a [u8]) + Sync),
}

impl Weights<'_> {
    pub fn groups(&self) -> usize {
        self.rows.div_ceil(ROWS)
    }

    fn quant_bytes(&self) -> usize {
        match self.kind {
            Kind::Q8 => PANEL_BYTES,
            Kind::Q4 => Q4_GROUP_BYTES,
        }
    }
}

/// The output `[tokens][ld]` of a product (row `r` of the weights for token
/// `t` at `t * ld + r`), shared by the threads that each write a disjoint
/// set of (row group, token) pairs.
#[derive(Clone, Copy, Debug)]
pub struct OutMat {
    ptr: *mut f32,
    tokens: usize,
    ld: usize,
    rows: usize,
}

// SAFETY: an OutMat is only a pointer and a shape; the users of `load` and
// `store` guarantee that no two threads touch the same element (see
// `gemm_part`).
unsafe impl Send for OutMat {}
// SAFETY: as above.
unsafe impl Sync for OutMat {}

impl OutMat {
    /// `out` is `[tokens][ld]`; the product writes columns `0 .. rows`.
    ///
    /// # Panics
    /// If `out` is too short or `rows > ld`.
    pub fn new(out: &mut [f32], tokens: usize, ld: usize, rows: usize) -> OutMat {
        assert!(rows <= ld && out.len() >= tokens * ld, "OutMat: bad shape");
        OutMat {
            ptr: out.as_mut_ptr(),
            tokens,
            ld,
            rows,
        }
    }

    /// Up to four rows from `4g` for token `t`, as far as both exist.
    #[inline]
    fn span(&self, g: usize, t: usize) -> Option<(usize, usize)> {
        let r0 = g * ROWS;
        (t < self.tokens && r0 < self.rows).then(|| (t * self.ld + r0, ROWS.min(self.rows - r0)))
    }
}

/// `tile::<GM, PN>` over groups `g ..` and panels `p ..`, starting from
/// zeros (`first`) or from the values in `out`, and storing back.
///
/// # Safety
/// No other thread may access the outputs of these groups and panels.
#[allow(clippy::too_many_arguments)]
unsafe fn run_tile<const GM: usize, const PN: usize>(
    kind: Kind,
    w: &[&[i8]; 3],
    ws: &[&[u8]; 3],
    x: &Panels,
    kb: (usize, usize),
    g: usize,
    p: usize,
    out: OutMat,
    first: bool,
) {
    let (b0, b1) = kb;
    let wv: [&[i8]; GM] = std::array::from_fn(|i| w[i]);
    let wsv: [&[u8]; GM] = std::array::from_fn(|i| ws[i]);
    let xv: [&[i8]; PN] = std::array::from_fn(|i| {
        let q = x.panel(p + i).0;
        &q[b0 * PANEL_BYTES..b1 * PANEL_BYTES]
    });
    let xsv: [&[f32]; PN] = std::array::from_fn(|i| {
        let s = x.panel(p + i).1;
        &s[b0 * PANEL_SCALES..b1 * PANEL_SCALES]
    });
    // A tile with all its rows and tokens keeps its sums in the output itself.
    // Copying them through `acc` took about a tenth of the product's time.
    #[cfg(target_arch = "aarch64")]
    if (g + GM) * ROWS <= out.rows
        && (p + PN) * PANEL <= out.tokens
        && matches!(crate::active_isa(), crate::Isa::Dotprod)
    {
        let nb = check_tile(&wv, &wsv, &xv, &xsv);
        // SAFETY: the CPU has dotprod (active_isa) and every slice holds `nb`
        // blocks. The sums are rows `4g .. 4(g + GM)` of tokens
        // `4p .. 4(p + PN)`, inside the output (just checked), and only this
        // thread accesses them (caller).
        unsafe {
            let sums = neon::Sums {
                ptr: out.ptr.add(p * PANEL * out.ld + g * ROWS),
                group: ROWS,
                token: out.ld,
                zero: first,
            };
            match kind {
                Kind::Q8 => neon::tile::<GM, PN, false>(nb, &wv, &wsv, &xv, &xsv, sums),
                Kind::Q4 => neon::tile::<GM, PN, true>(nb, &wv, &wsv, &xv, &xsv, sums),
            }
        }
        return;
    }
    let mut acc: Acc<GM, PN> = [[[[0.0; ROWS]; PANEL]; PN]; GM];
    if !first {
        for (gi, ag) in acc.iter_mut().enumerate() {
            for (pi, ap) in ag.iter_mut().enumerate() {
                for (c, a) in ap.iter_mut().enumerate() {
                    if let Some((at, n)) = out.span(g + gi, (p + pi) * PANEL + c) {
                        // SAFETY: `at .. at + n` is inside the output (span),
                        // and only this thread accesses it (caller).
                        let src = unsafe { std::slice::from_raw_parts(out.ptr.add(at), n) };
                        a[..n].copy_from_slice(src);
                    }
                }
            }
        }
    }
    tile::<GM, PN>(kind, wv, wsv, xv, xsv, &mut acc);
    for (gi, ag) in acc.iter().enumerate() {
        for (pi, ap) in ag.iter().enumerate() {
            for (c, a) in ap.iter().enumerate() {
                if let Some((at, n)) = out.span(g + gi, (p + pi) * PANEL + c) {
                    // SAFETY: as above.
                    let dst = unsafe { std::slice::from_raw_parts_mut(out.ptr.add(at), n) };
                    dst.copy_from_slice(&a[..n]);
                }
            }
        }
    }
}

/// The product `out[t][r] = W[r] · x[t]` for the rows of groups
/// `groups.0 .. groups.1` and the tokens of panels `panels.0 .. panels.1`.
///
/// Loop order: chunks of `nc` tokens (their panels stay in L2), chunks of
/// `kc` blocks, then the thread's weight groups `gm` at a time (unpacked
/// once if Q4_0), and for each the chunk's panels `pn` at a time.
///
/// # Safety
/// No other thread may access the outputs of these groups and panels while
/// this runs. Different threads must get disjoint group or panel ranges.
///
/// # Panics
/// If the shapes do not agree or the blocking is not [`Blocking::valid`].
pub unsafe fn gemm_part(
    w: &Weights<'_>,
    x: &Panels,
    out: OutMat,
    groups: (usize, usize),
    panels: (usize, usize),
    blk: &Blocking,
    scratch: &mut Vec<i8>,
) {
    assert!(blk.valid(), "gemm: unsupported blocking {blk:?}");
    assert!(
        w.blocks == x.blocks()
            && out.rows == w.rows
            && out.tokens == x.tokens()
            && groups.1 <= w.groups()
            && panels.1 <= x.panels(),
        "gemm: shapes do not agree"
    );
    let nb = w.blocks;
    let ncp = blk.nc.div_ceil(PANEL).max(1);
    let kc = blk.kc;
    let qb = w.quant_bytes();
    if w.kind == Kind::Q4 {
        scratch.resize(3 * kc.min(nb) * PANEL_BYTES, 0);
    }
    let mut p0 = panels.0;
    while p0 < panels.1 {
        let p1 = (p0 + ncp).min(panels.1);
        let mut b0 = 0;
        while b0 < nb {
            let b1 = (b0 + kc).min(nb);
            let kb = b1 - b0;
            let mut g = groups.0;
            while g < groups.1 {
                let gm = blk.gm.min(groups.1 - g);
                let mut w3: [&[i8]; 3] = [&[]; 3];
                let mut s3: [&[u8]; 3] = [&[]; 3];
                let (mut sc, mut rest) = (&mut [][..], &mut scratch[..]);
                for i in 0..gm {
                    let (q, s) = (w.group)(g + i);
                    debug_assert!(q.len() == nb * qb && s.len() == nb * GROUP_SCALE_BYTES);
                    s3[i] = &s[b0 * GROUP_SCALE_BYTES..b1 * GROUP_SCALE_BYTES];
                    let q = &q[b0 * qb..b1 * qb];
                    match w.kind {
                        Kind::Q8 => {
                            // SAFETY: u8 and i8 have the same layout.
                            w3[i] =
                                unsafe { std::slice::from_raw_parts(q.as_ptr().cast(), q.len()) };
                        }
                        Kind::Q4 => {
                            (sc, rest) = std::mem::take(&mut rest).split_at_mut(kb * PANEL_BYTES);
                            unpack_q4(q, sc);
                            w3[i] = sc;
                        }
                    }
                }
                let mut p = p0;
                while p < p1 {
                    let pn = blk.pn.min(p1 - p);
                    let first = b0 == 0;
                    // SAFETY: the caller owns these outputs.
                    unsafe {
                        match (gm, pn) {
                            (1, 1) => {
                                run_tile::<1, 1>(w.kind, &w3, &s3, x, (b0, b1), g, p, out, first)
                            }
                            (2, 1) => {
                                run_tile::<2, 1>(w.kind, &w3, &s3, x, (b0, b1), g, p, out, first)
                            }
                            (3, 1) => {
                                run_tile::<3, 1>(w.kind, &w3, &s3, x, (b0, b1), g, p, out, first)
                            }
                            (1, 2) => {
                                run_tile::<1, 2>(w.kind, &w3, &s3, x, (b0, b1), g, p, out, first)
                            }
                            (2, 2) => {
                                run_tile::<2, 2>(w.kind, &w3, &s3, x, (b0, b1), g, p, out, first)
                            }
                            (3, 2) => {
                                run_tile::<3, 2>(w.kind, &w3, &s3, x, (b0, b1), g, p, out, first)
                            }
                            _ => unreachable!("blocking was validated"),
                        }
                    }
                    p += pn;
                }
                let _ = sc;
                g += gm;
            }
            b0 = b1;
        }
        p0 = p1;
    }
}

/// The whole product on the calling thread: `out` is `[tokens][rows]`.
///
/// # Panics
/// If the shapes do not agree.
pub fn gemm(w: &Weights<'_>, x: &Panels, out: &mut [f32], blk: &Blocking) {
    assert_eq!(out.len(), x.tokens() * w.rows, "gemm: bad output length");
    let om = OutMat::new(out, x.tokens(), w.rows, w.rows);
    let mut scratch = Vec::new();
    // SAFETY: this call is the only user of `out`.
    unsafe {
        gemm_part(
            w,
            x,
            om,
            (0, w.groups()),
            (0, x.panels()),
            blk,
            &mut scratch,
        )
    };
}

/// The range `[lo, hi)` of part `i` of `n` equal parts of `0 .. len`.
pub fn split_range(len: usize, n: usize, i: usize) -> (usize, usize) {
    let n = n.max(1);
    (len * i / n, len * (i + 1) / n)
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use super::{FLOAT_BIAS, GROUP_SCALE_BYTES, PANEL, PANEL_BYTES, PANEL_SCALES, Q4_GROUP_BYTES};

    /// # Safety
    /// The CPU must support NEON, and the lengths must agree.
    #[target_feature(enable = "neon")]
    pub unsafe fn unpack_q4(quants: &[u8], out: &mut [i8]) {
        let nb = quants.len() / Q4_GROUP_BYTES;
        let hi_mask = vdupq_n_u8(0xf0);
        for b in 0..nb {
            for k in 0..4 {
                // SAFETY: b < nb and k < 4, so the 16-byte load and both
                // 16-byte stores are in bounds of the checked lengths.
                unsafe {
                    let v = vld1q_u8(quants.as_ptr().add(b * Q4_GROUP_BYTES + 16 * k));
                    let o = out.as_mut_ptr().add(b * PANEL_BYTES + 16 * k);
                    vst1q_s8(o, vreinterpretq_s8_u8(vshlq_n_u8::<4>(v)));
                    vst1q_s8(o.add(64), vreinterpretq_s8_u8(vandq_u8(v, hi_mask)));
                }
            }
        }
    }

    /// `sdot` of weight vector `w` with each of the four token lanes of `x`.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    fn dot4(s: &mut [int32x4_t; PANEL], w: int8x16_t, x: int8x16_t) {
        s[0] = vdotq_laneq_s32::<0>(s[0], w, x);
        s[1] = vdotq_laneq_s32::<1>(s[1], w, x);
        s[2] = vdotq_laneq_s32::<2>(s[2], w, x);
        s[3] = vdotq_laneq_s32::<3>(s[3], w, x);
    }

    /// Where a tile's sums live: the four rows of group `g` for token `t` of
    /// the tile start at `ptr + g * group + t * token`.
    #[derive(Clone, Copy)]
    pub struct Sums {
        pub ptr: *mut f32,
        pub group: usize,
        pub token: usize,
        /// Start from zeros instead of the values there.
        pub zero: bool,
    }

    /// # Safety
    /// The CPU must support dotprod and fp16, every slice must hold `nb`
    /// blocks, and `sums` must address `GM * PN * PANEL` groups of four floats
    /// that nothing else accesses.
    #[target_feature(enable = "neon,dotprod,fp16")]
    pub unsafe fn tile<const GM: usize, const PN: usize, const Q4: bool>(
        nb: usize,
        w: &[&[i8]; GM],
        ws: &[&[u8]; GM],
        x: &[&[i8]; PN],
        xs: &[&[f32]; PN],
        sums: Sums,
    ) {
        let wp: [*const i8; GM] = std::array::from_fn(|g| w[g].as_ptr());
        let wsp: [*const u8; GM] = std::array::from_fn(|g| ws[g].as_ptr());
        let xp: [*const i8; PN] = std::array::from_fn(|p| x[p].as_ptr());
        // Q8_0 multiplies with `d`, Q4_0 with `d / 16` (the second half).
        let off = if Q4 { PANEL } else { 0 };
        let xsp: [*const f32; PN] = std::array::from_fn(|p| xs[p].as_ptr().wrapping_add(off));

        let mut f: [[[float32x4_t; PANEL]; PN]; GM] = [[[vdupq_n_f32(0.0); PANEL]; PN]; GM];
        let at = |g: usize, p: usize, c: usize| {
            sums.ptr
                .wrapping_add(g * sums.group + (p * PANEL + c) * sums.token)
        };
        if !sums.zero {
            for (g, fg) in f.iter_mut().enumerate() {
                for (p, fp) in fg.iter_mut().enumerate() {
                    for (c, v) in fp.iter_mut().enumerate() {
                        // SAFETY: four floats of `sums` (caller).
                        *v = unsafe { vld1q_f32(at(g, p, c)) };
                    }
                }
            }
        }
        let bias = vdupq_n_s32(FLOAT_BIAS);
        let biasf = vreinterpretq_f32_s32(bias);
        for b in 0..nb {
            let mut s: [[[int32x4_t; PANEL]; PN]; GM] = [[[bias; PANEL]; PN]; GM];
            for j in 0..8 {
                // SAFETY: b < nb and j < 8, so each 16-byte load lies inside
                // block b of its slice.
                let wv: [int8x16_t; GM] = std::array::from_fn(|g| unsafe {
                    vld1q_s8(wp[g].add(b * PANEL_BYTES + 16 * j))
                });
                // SAFETY: as above.
                let xv: [int8x16_t; PN] = std::array::from_fn(|p| unsafe {
                    vld1q_s8(xp[p].add(b * PANEL_BYTES + 16 * j))
                });
                for g in 0..GM {
                    for p in 0..PN {
                        dot4(&mut s[g][p], wv[g], xv[p]);
                    }
                }
            }
            // SAFETY: block b's 8 scale bytes of each group and 4 scale
            // floats of each panel are in bounds.
            let dw: [float32x4_t; GM] = std::array::from_fn(|g| unsafe {
                vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(
                    wsp[g].add(b * GROUP_SCALE_BYTES),
                )))
            });
            // SAFETY: as above (offset 0 or 4 of the 8 floats of block b).
            let dx: [float32x4_t; PN] =
                std::array::from_fn(|p| unsafe { vld1q_f32(xsp[p].add(b * PANEL_SCALES)) });
            for g in 0..GM {
                for p in 0..PN {
                    let sv = &s[g][p];
                    let fv = &mut f[g][p];
                    // The integer sums as floats, exactly ([`FLOAT_BIAS`]).
                    let i: [float32x4_t; PANEL] =
                        std::array::from_fn(|c| vsubq_f32(vreinterpretq_f32_s32(sv[c]), biasf));
                    // Separate multiplies and an add (no fmla), in the GEMV's order.
                    if Q4 {
                        let t0 = vmulq_f32(i[0], dw[g]);
                        let t1 = vmulq_f32(i[1], dw[g]);
                        let t2 = vmulq_f32(i[2], dw[g]);
                        let t3 = vmulq_f32(i[3], dw[g]);
                        fv[0] = vaddq_f32(fv[0], vmulq_laneq_f32::<0>(t0, dx[p]));
                        fv[1] = vaddq_f32(fv[1], vmulq_laneq_f32::<1>(t1, dx[p]));
                        fv[2] = vaddq_f32(fv[2], vmulq_laneq_f32::<2>(t2, dx[p]));
                        fv[3] = vaddq_f32(fv[3], vmulq_laneq_f32::<3>(t3, dx[p]));
                    } else {
                        let d0 = vmulq_laneq_f32::<0>(dw[g], dx[p]);
                        let d1 = vmulq_laneq_f32::<1>(dw[g], dx[p]);
                        let d2 = vmulq_laneq_f32::<2>(dw[g], dx[p]);
                        let d3 = vmulq_laneq_f32::<3>(dw[g], dx[p]);
                        fv[0] = vaddq_f32(fv[0], vmulq_f32(i[0], d0));
                        fv[1] = vaddq_f32(fv[1], vmulq_f32(i[1], d1));
                        fv[2] = vaddq_f32(fv[2], vmulq_f32(i[2], d2));
                        fv[3] = vaddq_f32(fv[3], vmulq_f32(i[3], d3));
                    }
                }
            }
        }
        for (g, fg) in f.iter().enumerate() {
            for (p, fp) in fg.iter().enumerate() {
                for (c, v) in fp.iter().enumerate() {
                    // SAFETY: four floats of `sums` (caller).
                    unsafe { vst1q_f32(at(g, p, c), *v) };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
