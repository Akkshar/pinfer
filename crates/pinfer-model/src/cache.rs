//! The f32 KV cache of the reference forward pass.

use crate::config::ModelConfig;
use crate::error::{Error, Result};

/// Keys and values of every layer, laid out `[layer][position][kv_head][head_dim]`.
///
/// The reference pass keeps f32; the production path uses f16 (PLAN.md §3.5).
pub struct KvCache {
    kv_dim: usize,
    capacity: usize,
    len: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl KvCache {
    /// A cache for `capacity` positions. Memory is reserved lazily by the OS,
    /// so a large capacity costs nothing until it is used.
    pub fn new(cfg: &ModelConfig, capacity: usize) -> KvCache {
        let kv_dim = cfg.kv_dim();
        KvCache {
            kv_dim,
            capacity,
            len: 0,
            k: (0..cfg.n_layers)
                .map(|_| vec![0.0; capacity * kv_dim])
                .collect(),
            v: (0..cfg.n_layers)
                .map(|_| vec![0.0; capacity * kv_dim])
                .collect(),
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
        let r = pos * self.kv_dim..(pos + 1) * self.kv_dim;
        self.k[layer][r.clone()].copy_from_slice(k);
        self.v[layer][r].copy_from_slice(v);
    }

    /// Keys and values of `layer` for positions `0..n`.
    pub(crate) fn layer(&self, layer: usize, n: usize) -> (&[f32], &[f32]) {
        let r = ..n * self.kv_dim;
        (&self.k[layer][r], &self.v[layer][r])
    }
}
