//! Greedy decoding on top of [`Model::forward`], and the logits helpers the
//! golden harness records (arg-max and the top-k with their logits).

use crate::cache::KvCache;
use crate::error::{Error, Result};
use crate::forward::LogitsAt;
use crate::weights::Model;

/// Index of the largest logit (the first one on ties). Fails on NaN or
/// infinity anywhere in `logits`, which would make the answer meaningless.
pub fn argmax(logits: &[f32]) -> Result<usize> {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(Error::NonFinite { position: i });
        }
        if v > logits[best] {
            best = i;
        }
    }
    Ok(best)
}

/// Offer logit `v` of token `i` to `top`, the best `k` so far, best first.
/// Offered in ascending token order, equal logits keep the lower token id
/// first; NaN is never kept.
pub(crate) fn push_top(top: &mut Vec<(u32, f32)>, k: usize, i: u32, v: f32) {
    if k == 0 || v.is_nan() || (top.len() == k && v <= top[k - 1].1) {
        return;
    }
    let mut at = top.len();
    while at > 0 && v > top[at - 1].1 {
        at -= 1;
    }
    top.insert(at, (i, v));
    top.truncate(k);
}

/// The `k` largest logits as `(token, logit)`, best first; equal logits keep
/// the lower token id first.
pub fn top_k(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (i, &v) in logits.iter().enumerate() {
        push_top(&mut top, k, i as u32, v);
    }
    top
}

/// One greedy step: the token chosen and the best `k` candidates it was
/// chosen from (the first of which is the token).
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub token: u32,
    pub top: Vec<(u32, f32)>,
}

/// Continue greedily for `n` tokens, starting from the logits `last_logits`
/// of the last prompt position (which must already be in `cache`).
pub fn greedy_continue(
    model: &Model,
    cache: &mut KvCache,
    last_logits: &[f32],
    n: usize,
    k: usize,
) -> Result<Vec<Step>> {
    let mut steps = Vec::with_capacity(n);
    let mut logits = last_logits.to_vec();
    for i in 0..n {
        let token = argmax(&logits)? as u32;
        steps.push(Step {
            token,
            top: top_k(&logits, k),
        });
        if i + 1 < n {
            logits = model.forward(cache, &[token], LogitsAt::Last, None)?;
        }
    }
    Ok(steps)
}
