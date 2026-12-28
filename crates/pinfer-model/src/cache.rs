//! The KV cache: f32 for the reference pass, f16 for the quantised path
//! (llama.cpp's default `-ctk f16 -ctv f16`, PLAN.md §3.5).

use half::f16;
use pinfer_pool::Pool;

use crate::config::ModelConfig;
use crate::error::{Error, Result};

/// Storage type of the cached keys and values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvType {
    F32,
    /// IEEE half precision, rounded to nearest even on store; attention
    /// widens it back to f32.
    F16,
}

#[derive(Clone)]
enum Store {
    F32 { k: Vec<Vec<f32>>, v: Vec<Vec<f32>> },
    F16 { k: Vec<Vec<u16>>, v: Vec<Vec<u16>> },
}

/// One layer's cached keys and values, `[kv_head][position][head_dim]` with room
/// for `capacity` positions per head.
pub(crate) enum KvLayer<'a> {
    F32(&'a [f32], &'a [f32]),
    F16(&'a [u16], &'a [u16]),
}

/// An element type the attention loop can read, one f32 row at a time.
pub(crate) trait KvElem: Copy + Sync {
    /// `a · b`: `ops::dot` of `a` with `b` as f32.
    #[cfg(test)]
    fn dot(a: &[f32], b: &[Self]) -> f32;

    /// `out[i] += w * v[i]`.
    fn axpy(out: &mut [f32], w: f32, v: &[Self]);

    /// `out[i] = v[i]` as f32.
    fn widen(out: &mut [f32], v: &[Self]);
}

impl KvElem for f32 {
    #[inline]
    #[cfg(test)]
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        crate::ops::dot(a, b)
    }

    #[inline]
    fn axpy(out: &mut [f32], w: f32, v: &[f32]) {
        for (o, &x) in out.iter_mut().zip(v) {
            *o = w.mul_add(x, *o);
        }
    }

    #[inline]
    fn widen(out: &mut [f32], v: &[f32]) {
        out.copy_from_slice(v);
    }
}

impl KvElem for u16 {
    #[inline]
    #[cfg(test)]
    fn dot(a: &[f32], b: &[u16]) -> f32 {
        pinfer_kernels::attn::dot_f16(a, b)
    }

    #[inline]
    fn axpy(out: &mut [f32], w: f32, v: &[u16]) {
        pinfer_kernels::attn::axpy_f16(out, w, v)
    }

    #[inline]
    fn widen(out: &mut [f32], v: &[u16]) {
        pinfer_kernels::attn::widen_f16(out, v)
    }
}

/// Keys and values of every layer, laid out `[layer][kv_head][position][head_dim]`.
///
/// Attention reads one head over all positions, so a head's rows are
/// consecutive: with the heads of a position side by side, it would read 256
/// bytes and skip 2 KB, over and over (Qwen3-1.7B, f16).
#[derive(Clone)]
pub struct KvCache {
    kv_dim: usize,
    head_dim: usize,
    capacity: usize,
    len: usize,
    store: Store,
}

impl KvCache {
    /// An f32 cache for `capacity` positions. Memory is reserved lazily by
    /// the OS, so a large capacity costs nothing until it is used.
    pub fn new(cfg: &ModelConfig, capacity: usize) -> KvCache {
        KvCache::with_type(cfg, capacity, KvType::F32)
    }

    /// A cache of the given storage type.
    pub fn with_type(cfg: &ModelConfig, capacity: usize, ty: KvType) -> KvCache {
        let kv_dim = cfg.kv_dim();
        let n = capacity * kv_dim;
        let store = match ty {
            KvType::F32 => Store::F32 {
                k: (0..cfg.n_layers).map(|_| vec![0.0; n]).collect(),
                v: (0..cfg.n_layers).map(|_| vec![0.0; n]).collect(),
            },
            KvType::F16 => Store::F16 {
                k: (0..cfg.n_layers).map(|_| vec![0; n]).collect(),
                v: (0..cfg.n_layers).map(|_| vec![0; n]).collect(),
            },
        };
        KvCache {
            kv_dim,
            head_dim: cfg.head_dim,
            capacity,
            len: 0,
            store,
        }
    }

    pub fn kv_type(&self) -> KvType {
        match self.store {
            Store::F32 { .. } => KvType::F32,
            Store::F16 { .. } => KvType::F16,
        }
    }

    /// Positions currently stored.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Positions the cache can hold.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Forget everything (the memory stays allocated).
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Keep only the first `len` positions.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    pub(crate) fn ensure(&self, extra: usize) -> Result<()> {
        let needed = self.len + extra;
        if needed > self.capacity {
            return Err(Error::ContextFull {
                needed,
                capacity: self.capacity,
            });
        }
        Ok(())
    }

    /// Elements from one KV head's rows to the next head's.
    pub(crate) fn head_stride(&self) -> usize {
        self.capacity * self.head_dim
    }

    pub(crate) fn advance(&mut self, n: usize) {
        self.len += n;
    }

    /// Store the key and value rows (`kv_dim` floats each) of `layer` at `pos`.
    pub(crate) fn put(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        debug_assert_eq!(k.len(), self.kv_dim);
        self.put_heads(layer, pos, 0, k, v);
    }

    /// Store consecutive key and value rows (`kv_dim` floats each) of `layer`
    /// from position `pos` on, on up to `threads` threads of `pool`, which
    /// take whole heads.
    pub(crate) fn put_rows(
        &mut self,
        pool: &Pool,
        threads: usize,
        layer: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) {
        assert_eq!(k.len(), v.len(), "put_rows: length mismatch");
        let (n, hd, hs) = (self.kv_dim, self.head_dim, self.head_stride());
        assert!(
            pos + k.len() / n <= self.capacity,
            "put_rows: past the capacity"
        );
        // The rows of head `h` of `src`, to `dst`, the storage of that head.
        fn head<E>(dst: &mut [E], src: &[f32], n: usize, at: usize, hd: usize, f: fn(f32) -> E) {
            for (d, s) in dst.chunks_exact_mut(hd).zip(src.chunks_exact(n)) {
                for (d, &s) in d.iter_mut().zip(&s[at..at + hd]) {
                    *d = f(s);
                }
            }
        }
        match &mut self.store {
            Store::F32 { k: kc, v: vc } => {
                let (kc, vc) = (&mut kc[layer][..], &mut vc[layer][..]);
                pool.par_zip_chunks_mut(kc, hs, vc, hs, threads, |first, kp, vp| {
                    let heads = kp.chunks_exact_mut(hs).zip(vp.chunks_exact_mut(hs));
                    for (h, (kh, vh)) in (first..).zip(heads) {
                        head(&mut kh[pos * hd..], k, n, h * hd, hd, |x| x);
                        head(&mut vh[pos * hd..], v, n, h * hd, hd, |x| x);
                    }
                });
            }
            Store::F16 { k: kc, v: vc } => {
                let (kc, vc) = (&mut kc[layer][..], &mut vc[layer][..]);
                pool.par_zip_chunks_mut(kc, hs, vc, hs, threads, |first, kp, vp| {
                    let bits = |x| f16::from_f32(x).to_bits();
                    let heads = kp.chunks_exact_mut(hs).zip(vp.chunks_exact_mut(hs));
                    for (h, (kh, vh)) in (first..).zip(heads) {
                        head(&mut kh[pos * hd..], k, n, h * hd, hd, bits);
                        head(&mut vh[pos * hd..], v, n, h * hd, hd, bits);
                    }
                });
            }
        }
    }

    /// Store the key and value vectors of the KV heads `h0 ..` of `layer` at
    /// `pos` (as many heads as `k` and `v` hold).
    pub(crate) fn put_heads(&mut self, layer: usize, pos: usize, h0: usize, k: &[f32], v: &[f32]) {
        let (hd, hs) = (self.head_dim, self.head_stride());
        assert!(pos < self.capacity, "put_heads: past the capacity");
        for (h, (k, v)) in (h0..).zip(k.chunks_exact(hd).zip(v.chunks_exact(hd))) {
            let at = h * hs + pos * hd;
            let r = at..at + hd;
            match &mut self.store {
                Store::F32 { k: kc, v: vc } => {
                    kc[layer][r.clone()].copy_from_slice(k);
                    vc[layer][r].copy_from_slice(v);
                }
                Store::F16 { k: kc, v: vc } => {
                    for (d, &s) in kc[layer][r.clone()].iter_mut().zip(k) {
                        *d = f16::from_f32(s).to_bits();
                    }
                    for (d, &s) in vc[layer][r].iter_mut().zip(v) {
                        *d = f16::from_f32(s).to_bits();
                    }
                }
            }
        }
    }

    /// Keys and values of `layer`; positions past [`KvCache::len`] hold
    /// zeros or old values.
    pub(crate) fn layer(&self, layer: usize) -> KvLayer<'_> {
        match &self.store {
            Store::F32 { k, v } => KvLayer::F32(&k[layer], &v[layer]),
            Store::F16 { k, v } => KvLayer::F16(&k[layer], &v[layer]),
        }
    }
}
