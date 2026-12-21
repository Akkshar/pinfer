//! Q8_0 and Q4_0 matrices repacked into anonymous memory in the four-row
//! layouts of [`pinfer_kernels::q8x4`] and [`pinfer_kernels::q4x4`].

use memmap2::MmapMut;
use pinfer_gguf::GgmlType;
use pinfer_kernels::quant::{Q4_0_BYTES, Q8_0_BYTES};
use pinfer_kernels::{q4x4, q8x4};

/// Rows per group; the same for both layouts.
pub(crate) const ROWS: usize = q8x4::ROWS;
const _: () = assert!(q4x4::ROWS == ROWS);

/// Which stored type a [`Packed`] holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Q8,
    Q4,
}

impl Kind {
    pub(crate) fn of(ty: GgmlType) -> Option<Kind> {
        match ty {
            GgmlType::Q8_0 => Some(Kind::Q8),
            GgmlType::Q4_0 => Some(Kind::Q4),
            _ => None,
        }
    }

    /// Bytes of one stored block.
    pub(crate) fn stored_bytes(self) -> usize {
        match self {
            Kind::Q8 => Q8_0_BYTES,
            Kind::Q4 => Q4_0_BYTES,
        }
    }

    /// Quant bytes of one block of a group of four rows.
    pub(crate) fn quant_bytes(self) -> usize {
        match self {
            Kind::Q8 => q8x4::QUANT_BYTES,
            Kind::Q4 => q4x4::QUANT_BYTES,
        }
    }

    /// Scale bytes of one block of a group of four rows.
    pub(crate) fn scale_bytes(self) -> usize {
        match self {
            Kind::Q8 => q8x4::SCALE_BYTES,
            Kind::Q4 => q4x4::SCALE_BYTES,
        }
    }
}

pub(crate) struct Packed {
    kind: Kind,
    /// Page-aligned, so also aligned for vector loads.
    quants: MmapMut,
    scales: Vec<u8>,
    /// 32-element blocks per row.
    blocks: usize,
}

/// One source matrix of a packed array: its stored rows.
pub(crate) struct Part<'a> {
    pub stored: &'a [u8],
    pub rows: usize,
}

impl Packed {
    /// Repack `stored`, `rows` rows of type `ty` of `row_bytes` bytes each.
    pub(crate) fn new(
        ty: GgmlType,
        stored: &[u8],
        rows: usize,
        row_bytes: usize,
    ) -> std::io::Result<Packed> {
        Packed::build(ty, row_bytes, &[Part { stored, rows }], 1)
    }

    /// Several matrices in one array. With `ways == 1` their groups follow
    /// one another (matrix 0, then matrix 1, ...); with `ways == parts.len()`
    /// they alternate group by group (group 0 of each, then group 1 of
    /// each, ...), which needs the same number of rows in every part. Every
    /// part's row count must be a multiple of four, so that no group mixes
    /// two matrices.
    pub(crate) fn build(
        ty: GgmlType,
        row_bytes: usize,
        parts: &[Part<'_>],
        ways: usize,
    ) -> std::io::Result<Packed> {
        let kind = Kind::of(ty).expect("only Q8_0 and Q4_0 can be repacked");
        let blocks = row_bytes / kind.stored_bytes();
        for p in parts {
            debug_assert_eq!(p.stored.len(), p.rows * row_bytes);
            debug_assert!(parts.len() == 1 || p.rows.is_multiple_of(ROWS));
        }
        debug_assert!(ways == 1 || ways == parts.len());
        debug_assert!(ways == 1 || parts.iter().all(|p| p.rows == parts[0].rows));
        let group_count: usize = parts.iter().map(|p| p.rows.div_ceil(ROWS)).sum();
        let (qg, sg) = (blocks * kind.quant_bytes(), blocks * kind.scale_bytes());
        let mut quants = MmapMut::map_anon(group_count * qg)?;
        let mut scales = vec![0u8; group_count * sg];
        // The source of destination group `d`: (part, group in the part).
        let source = |d: usize| -> (usize, usize) {
            if ways == 1 {
                let mut g = d;
                for (i, p) in parts.iter().enumerate() {
                    let n = p.rows.div_ceil(ROWS);
                    if g < n {
                        return (i, g);
                    }
                    g -= n;
                }
                unreachable!("group {d} is beyond the parts")
            } else {
                (d % ways, d / ways)
            }
        };
        for (d, (q, s)) in quants
            .chunks_exact_mut(qg)
            .zip(scales.chunks_exact_mut(sg))
            .enumerate()
        {
            let (pi, g) = source(d);
            let part = &parts[pi];
            let group: [Option<&[u8]>; ROWS] = std::array::from_fn(|i| {
                let r = g * ROWS + i;
                (r < part.rows).then(|| &part.stored[r * row_bytes..(r + 1) * row_bytes])
            });
            match kind {
                Kind::Q8 => q8x4::pack(group, q, s),
                Kind::Q4 => q4x4::pack(group, q, s),
            }
        }
        Ok(Packed {
            kind,
            quants,
            scales,
            blocks,
        })
    }

    pub(crate) fn kind(&self) -> Kind {
        self.kind
    }

    /// Blocks per row.
    pub(crate) fn blocks(&self) -> usize {
        self.blocks
    }

    /// Quants and scales of group `g` (rows `4g .. 4g + 4`).
    #[inline]
    pub(crate) fn group(&self, g: usize) -> (&[u8], &[u8]) {
        let (q, s) = (
            self.blocks * self.kind.quant_bytes(),
            self.blocks * self.kind.scale_bytes(),
        );
        (
            &self.quants[g * q..(g + 1) * q],
            &self.scales[g * s..(g + 1) * s],
        )
    }

    /// Row `r` of the matrix whose groups are `g0, g0 + stride, ...`, as its
    /// stored blocks.
    pub(crate) fn row_in(&self, r: usize, g0: usize, stride: usize, out: &mut [u8]) {
        let (q, s) = self.group(g0 + r / ROWS * stride);
        match self.kind {
            Kind::Q8 => q8x4::unpack(q, s, r % ROWS, out),
            Kind::Q4 => q4x4::unpack(q, s, r % ROWS, out),
        }
    }
}
