//! Q8_0 and Q4_0 matrices repacked into anonymous memory in the four-row
//! layouts of [`pinfer_kernels::q8x4`] and [`pinfer_kernels::q4x4`].

use memmap2::{Mmap, MmapMut};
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

/// Where the repacked quants live (the `--repack-backing` hook, M7).
pub(crate) enum Backing {
    /// Anonymous memory (the default since M5).
    Anon(MmapMut),
    /// A read-only mapping of a file holding the same bytes, whose name is
    /// removed once mapped: page-cache pages instead of anonymous ones.
    File(Mmap),
}

impl Backing {
    /// A copy of `bytes` in anonymous memory.
    pub(crate) fn anon_copy(bytes: &[u8]) -> std::io::Result<Backing> {
        let mut m = MmapMut::map_anon(bytes.len().max(1))?;
        m[..bytes.len()].copy_from_slice(bytes);
        Ok(Backing::Anon(m))
    }

    /// A copy of `bytes` in a new file in `dir`, mapped read-only; the
    /// file's name is removed once mapped. `bytes` must not be empty.
    pub(crate) fn file_copy(
        bytes: &[u8],
        dir: &std::path::Path,
        tag: &str,
    ) -> std::io::Result<Backing> {
        use std::io::Write;
        let path = dir.join(format!("pinfer-{tag}-{}.bin", std::process::id()));
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        let mapped = (|| {
            f.write_all(bytes)?;
            f.flush()?;
            // SAFETY: the file was created here (create_new) and its name is
            // removed below, so nothing else can change it while mapped.
            unsafe { Mmap::map(&f) }
        })();
        std::fs::remove_file(&path)?;
        Ok(Backing::File(mapped?))
    }
}

impl std::ops::Deref for Backing {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Backing::Anon(m) => m,
            Backing::File(m) => m,
        }
    }
}

pub(crate) struct Packed {
    kind: Kind,
    /// Page-aligned, so also aligned for vector loads.
    quants: Backing,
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
            quants: Backing::Anon(quants),
            scales,
            blocks,
        })
    }

    pub(crate) fn kind(&self) -> Kind {
        self.kind
    }

    /// Move the quants into a file in `dir` and map that instead (the bytes
    /// do not change). The file is removed again once mapped.
    pub(crate) fn move_to_file(
        &mut self,
        dir: &std::path::Path,
        tag: usize,
    ) -> std::io::Result<()> {
        if !self.quants.is_empty() {
            self.quants = Backing::file_copy(&self.quants, dir, &format!("packed-{tag}"))?;
        }
        Ok(())
    }

    /// Whether the quants are file-backed.
    pub(crate) fn file_backed(&self) -> bool {
        matches!(self.quants, Backing::File(_))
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
