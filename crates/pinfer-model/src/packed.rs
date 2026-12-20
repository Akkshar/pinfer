//! A Q8_0 matrix repacked into anonymous memory in the four-row layout of
//! [`pinfer_kernels::q8x4`].

use memmap2::MmapMut;
use pinfer_kernels::q8x4::{self, QUANT_BYTES, ROWS, SCALE_BYTES};
use pinfer_kernels::quant::Q8_0_BYTES;

pub(crate) struct Packed {
    /// Page-aligned, so also aligned for vector loads.
    quants: MmapMut,
    scales: Vec<u8>,
    /// 32-element blocks per row.
    blocks: usize,
}

impl Packed {
    /// Repack `stored`, `rows` Q8_0 rows of `row_bytes` bytes each.
    pub(crate) fn new(stored: &[u8], rows: usize, row_bytes: usize) -> std::io::Result<Packed> {
        debug_assert_eq!(stored.len(), rows * row_bytes);
        let blocks = row_bytes / Q8_0_BYTES;
        let groups = rows.div_ceil(ROWS);
        let mut quants = MmapMut::map_anon(groups * blocks * QUANT_BYTES)?;
        let mut scales = vec![0u8; groups * blocks * SCALE_BYTES];
        for (g, (q, s)) in quants
            .chunks_exact_mut(blocks * QUANT_BYTES)
            .zip(scales.chunks_exact_mut(blocks * SCALE_BYTES))
            .enumerate()
        {
            let group: [Option<&[u8]>; ROWS] = std::array::from_fn(|i| {
                let r = g * ROWS + i;
                (r < rows).then(|| &stored[r * row_bytes..(r + 1) * row_bytes])
            });
            q8x4::pack(group, q, s);
        }
        Ok(Packed {
            quants,
            scales,
            blocks,
        })
    }

    /// Quants and scales of group `g` (rows `4g .. 4g + 4`).
    #[inline]
    pub(crate) fn group(&self, g: usize) -> (&[u8], &[u8]) {
        let (q, s) = (self.blocks * QUANT_BYTES, self.blocks * SCALE_BYTES);
        (
            &self.quants[g * q..(g + 1) * q],
            &self.scales[g * s..(g + 1) * s],
        )
    }

    /// Row `r` as its stored Q8_0 blocks.
    pub(crate) fn row(&self, r: usize, out: &mut [u8]) {
        let (q, s) = self.group(r / ROWS);
        q8x4::unpack(q, s, r % ROWS, out);
    }
}
