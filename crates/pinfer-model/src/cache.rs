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

/// One layer's cached keys and values for positions `0..n`.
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
            *o += w * x;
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

/// Keys and values of every layer, laid out `[layer][position][kv_head][head_dim]`.
#[derive(Clone)]
pub struct KvCache {
    kv_dim: usize,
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

    pub(crate) fn advance(&mut self, n: usize) {
        self.len += n;
    }

    /// Store the key and value rows (`kv_dim` floats each) of `layer` at `pos`.
    pub(crate) fn put(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        debug_assert_eq!(k.len(), self.kv_dim);
        self.put_head(layer, pos, 0, k, v);
    }

    /// Store consecutive key and value rows (`kv_dim` floats each) of `layer`
    /// from position `pos` on, on up to `threads` threads of `pool`.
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
        let n = self.kv_dim;
        let r = pos * n..pos * n + k.len();
        match &mut self.store {
            Store::F32 { k: kc, v: vc } => {
                let (kc, vc) = (&mut kc[layer][r.clone()], &mut vc[layer][r]);
                pool.par_zip_chunks_mut(kc, n, vc, n, threads, |first, kp, vp| {
                    let r = first * n..first * n + kp.len();
                    kp.copy_from_slice(&k[r.clone()]);
                    vp.copy_from_slice(&v[r]);
                });
            }
            Store::F16 { k: kc, v: vc } => {
                let (kc, vc) = (&mut kc[layer][r.clone()], &mut vc[layer][r]);
                pool.par_zip_chunks_mut(kc, n, vc, n, threads, |first, kp, vp| {
                    for (d, &s) in kp.iter_mut().zip(&k[first * n..]) {
                        *d = f16::from_f32(s).to_bits();
                    }
                    for (d, &s) in vp.iter_mut().zip(&v[first * n..]) {
                        *d = f16::from_f32(s).to_bits();
                    }
                });
            }
        }
    }

    /// Store `k.len()` key and value values of `layer` at `pos`, starting
    /// `off` values into the row (one head, or the whole row).
    pub(crate) fn put_head(&mut self, layer: usize, pos: usize, off: usize, k: &[f32], v: &[f32]) {
        let at = pos * self.kv_dim + off;
        let r = at..at + k.len();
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

    /// Keys and values of `layer` for positions `0..n`.
    pub(crate) fn layer(&self, layer: usize, n: usize) -> KvLayer<'_> {
        let r = ..n * self.kv_dim;
        match &self.store {
            Store::F32 { k, v } => KvLayer::F32(&k[layer][r], &v[layer][r]),
            Store::F16 { k, v } => KvLayer::F16(&k[layer][r], &v[layer][r]),
        }
    }
}
