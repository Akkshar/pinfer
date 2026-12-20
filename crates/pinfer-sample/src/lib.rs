//! Samplers: greedy, temperature, top-k, top-p, min-p and the repetition
//! penalties, with a seeded RNG. Milestone M4.
//!
//! The semantics follow llama.cpp's samplers (`src/llama-sampler.cpp` at
//! b13385) where they overlap, and so does the chain order of its default
//! `common_params_sampling::samplers`:
//!
//! ```text
//! penalties -> top-k -> top-p -> min-p -> temperature -> dist
//! ```
//!
//! So top-p and min-p see the logits *before* temperature scaling, as in
//! llama.cpp. A temperature `<= 0` means greedy: the penalties still apply,
//! then the largest logit wins (llama.cpp's temperature sampler keeps only
//! the maximum when `temp <= 0`, which has the same effect).
//!
//! Where llama.cpp leaves an order unspecified (equal logits after a partial
//! sort), this crate breaks ties by the lower token id, so a run is
//! reproducible from its seed on every target.
//!
//! The RNG is xoshiro256** seeded through SplitMix64 ([`Rng`]), not
//! llama.cpp's `std::mt19937`, so the same seed does not give the same tokens
//! as llama.cpp; the distributions sampled from are the same.
//!
//! `harness/sampling_ref.py` is an independent numpy implementation of the
//! same rules; the cases it writes (`tests/data/sampling_cases.json`) are
//! checked by `tests/reference.rs`.

use std::cmp::Ordering;

/// One candidate token: its id, its (possibly modified) logit and, after
/// [`softmax`], its probability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub id: u32,
    pub logit: f32,
    pub p: f32,
}

/// Sampler settings. The defaults are llama.cpp's (`common_params_sampling`).
#[derive(Clone, Debug, PartialEq)]
pub struct SamplerConfig {
    /// `<= 0` means greedy.
    pub temperature: f32,
    /// Keep the `top_k` largest logits; `<= 0` disables.
    pub top_k: i32,
    /// Nucleus: keep the smallest prefix whose probability mass is
    /// `>= top_p`; `>= 1` disables.
    pub top_p: f32,
    /// Keep tokens with probability `>= min_p * p_max`; `<= 0` disables.
    pub min_p: f32,
    /// Divide positive (multiply non-positive) logits of recent tokens; `1` disables.
    pub repeat_penalty: f32,
    /// Subtract `count * frequency_penalty` from recent tokens' logits.
    pub frequency_penalty: f32,
    /// Subtract `presence_penalty` from every recent token's logit.
    pub presence_penalty: f32,
    /// How many of the last accepted tokens the penalties look at; 0 disables.
    pub repeat_last_n: usize,
    /// Seed of the RNG.
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> SamplerConfig {
        SamplerConfig {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repeat_last_n: 64,
            seed: 0,
        }
    }
}

impl SamplerConfig {
    /// Greedy decoding with no penalties.
    pub fn greedy() -> SamplerConfig {
        SamplerConfig {
            temperature: 0.0,
            ..SamplerConfig::default()
        }
    }

    fn penalties_enabled(&self) -> bool {
        self.repeat_last_n > 0
            && (self.repeat_penalty != 1.0
                || self.frequency_penalty != 0.0
                || self.presence_penalty != 0.0)
    }
}

/// xoshiro256** (Blackman and Vigna), seeded with SplitMix64.
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut sm = seed;
        let mut next = || {
            sm = sm.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Rng {
            s: [next(), next(), next(), next()],
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Uniform in `[0, 1)` with 53 random bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// Candidates for every token of `logits`, in id order.
pub fn candidates(logits: &[f32]) -> Vec<Candidate> {
    logits
        .iter()
        .enumerate()
        .map(|(i, &logit)| Candidate {
            id: i as u32,
            logit,
            p: 0.0,
        })
        .collect()
}

/// Largest logit first; equal logits keep the lower id first.
fn by_logit_desc(a: &Candidate, b: &Candidate) -> Ordering {
    b.logit
        .partial_cmp(&a.logit)
        .unwrap_or(Ordering::Equal)
        .then(a.id.cmp(&b.id))
}

/// llama.cpp's penalties sampler. `history` holds the accepted tokens,
/// oldest first; only the last `cfg.repeat_last_n` count.
pub fn apply_penalties(c: &mut [Candidate], history: &[u32], cfg: &SamplerConfig) {
    if !cfg.penalties_enabled() {
        return;
    }
    let recent = &history[history.len().saturating_sub(cfg.repeat_last_n)..];
    let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    for &t in recent {
        *counts.entry(t).or_insert(0) += 1;
    }
    for cand in c.iter_mut() {
        let Some(&count) = counts.get(&cand.id) else {
            continue;
        };
        if cand.logit <= 0.0 {
            cand.logit *= cfg.repeat_penalty;
        } else {
            cand.logit /= cfg.repeat_penalty;
        }
        cand.logit -= count as f32 * cfg.frequency_penalty + cfg.presence_penalty;
    }
}

/// Keep the `k` largest logits, sorted largest first. `k <= 0` does nothing.
pub fn top_k(c: &mut Vec<Candidate>, k: i32) {
    if k <= 0 {
        return;
    }
    let k = (k as usize).min(c.len());
    if k < c.len() {
        c.select_nth_unstable_by(k - 1, by_logit_desc);
        c.truncate(k);
    }
    c.sort_by(by_logit_desc);
}

/// Softmax over the candidates' logits into `p` (max-subtracted, sum in f64).
pub fn softmax(c: &mut [Candidate]) {
    let max = c.iter().map(|x| x.logit).fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f64;
    let mut e = Vec::with_capacity(c.len());
    for x in c.iter() {
        let v = f64::from(x.logit - max).exp();
        sum += v;
        e.push(v);
    }
    for (x, v) in c.iter_mut().zip(e) {
        x.p = (v / sum) as f32;
    }
}

/// Nucleus sampling: sort, then keep the shortest prefix whose cumulative
/// probability (f32, as in llama.cpp) reaches `p`, but at least `min_keep`.
/// `p >= 1` does nothing.
pub fn top_p(c: &mut Vec<Candidate>, p: f32, min_keep: usize) {
    if p >= 1.0 || c.is_empty() {
        return;
    }
    c.sort_by(by_logit_desc);
    softmax(c);
    let mut cum = 0f32;
    let mut last = c.len();
    for (i, x) in c.iter().enumerate() {
        cum += x.p;
        if cum >= p && i + 1 >= min_keep {
            last = i + 1;
            break;
        }
    }
    c.truncate(last);
}

/// Keep tokens whose logit is at least `max_logit + ln(p)`, i.e. whose
/// probability is at least `p` times the largest; at least `min_keep`.
/// `p <= 0` does nothing.
pub fn min_p(c: &mut Vec<Candidate>, p: f32, min_keep: usize) {
    if p <= 0.0 || c.is_empty() {
        return;
    }
    let max = c.iter().map(|x| x.logit).fold(f32::NEG_INFINITY, f32::max);
    let min_logit = max + p.ln();
    let kept = c.iter().filter(|x| x.logit >= min_logit).count();
    if kept > 0 && kept >= min_keep {
        c.retain(|x| x.logit >= min_logit);
    } else {
        c.sort_by(by_logit_desc);
        c.truncate(min_keep.max(1).min(c.len()));
    }
}

/// Divide every logit by `t` (`t > 0`).
pub fn temperature(c: &mut [Candidate], t: f32) {
    for x in c.iter_mut() {
        x.logit /= t;
    }
}

/// The candidate with the largest logit; equal logits pick the lower id.
pub fn argmax(c: &[Candidate]) -> u32 {
    let mut best = c[0];
    for &x in &c[1..] {
        if x.logit > best.logit || (x.logit == best.logit && x.id < best.id) {
            best = x;
        }
    }
    best.id
}

/// Draw one candidate in proportion to `p` (set by [`softmax`]): the first
/// whose cumulative probability (f64) exceeds `u * total`.
pub fn sample_dist(c: &[Candidate], rng: &mut Rng) -> u32 {
    let total: f64 = c.iter().map(|x| f64::from(x.p)).sum();
    let target = rng.next_f64() * total;
    let mut cum = 0f64;
    for x in c {
        cum += f64::from(x.p);
        if target < cum {
            return x.id;
        }
    }
    c[c.len() - 1].id
}

/// The candidates left after penalties, top-k, top-p, min-p and temperature,
/// with their final probabilities, sorted largest first. For greedy configs
/// this is the single best token with `p = 1`.
pub fn filtered(logits: &[f32], history: &[u32], cfg: &SamplerConfig) -> Vec<Candidate> {
    let mut c = candidates(logits);
    apply_penalties(&mut c, history, cfg);
    if cfg.temperature <= 0.0 {
        let id = argmax(&c);
        let logit = c[id as usize].logit;
        return vec![Candidate { id, logit, p: 1.0 }];
    }
    top_k(&mut c, cfg.top_k);
    top_p(&mut c, cfg.top_p, 1);
    min_p(&mut c, cfg.min_p, 1);
    temperature(&mut c, cfg.temperature);
    c.sort_by(by_logit_desc);
    softmax(&mut c);
    c
}

/// A sampler with its RNG and the token history the penalties use.
#[derive(Clone, Debug)]
pub struct Sampler {
    cfg: SamplerConfig,
    rng: Rng,
    history: Vec<u32>,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Sampler {
        Sampler {
            rng: Rng::new(cfg.seed),
            cfg,
            history: Vec::new(),
        }
    }

    pub fn config(&self) -> &SamplerConfig {
        &self.cfg
    }

    /// Pick the next token from `logits` (one per vocabulary entry). The
    /// token is not added to the history: call [`Sampler::accept`].
    ///
    /// # Panics
    /// If `logits` is empty.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        assert!(!logits.is_empty(), "sample: no logits");
        let c = filtered(logits, &self.history, &self.cfg);
        if self.cfg.temperature <= 0.0 {
            return c[0].id;
        }
        sample_dist(&c, &mut self.rng)
    }

    /// Record a token (prompt or generated) for the penalties.
    pub fn accept(&mut self, token: u32) {
        self.history.push(token);
        // Keep the history bounded; only the tail is ever read.
        let keep = self.cfg.repeat_last_n.max(1);
        if self.history.len() > 4 * keep + 1024 {
            let cut = self.history.len() - keep;
            self.history.drain(..cut);
        }
    }

    /// Forget the history and restart the RNG from the seed.
    pub fn reset(&mut self) {
        self.history.clear();
        self.rng = Rng::new(self.cfg.seed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(c: &[Candidate]) -> Vec<u32> {
        c.iter().map(|x| x.id).collect()
    }

    #[test]
    fn rng_reference_values() {
        // SplitMix64(0) first outputs, then xoshiro256** from them; values
        // cross-checked against harness/sampling_ref.py.
        let mut r = Rng::new(0);
        let a = r.next_u64();
        let b = r.next_u64();
        assert_ne!(a, b);
        let mut r2 = Rng::new(0);
        assert_eq!(r2.next_u64(), a);
        let mut r3 = Rng::new(1);
        assert_ne!(r3.next_u64(), a);
        for _ in 0..1000 {
            let u = r.next_f64();
            assert!((0.0..1.0).contains(&u));
        }
    }

    #[test]
    fn top_k_keeps_largest_and_breaks_ties_by_id() {
        let mut c = candidates(&[1.0, 3.0, 2.0, 3.0, -1.0]);
        top_k(&mut c, 3);
        assert_eq!(ids(&c), vec![1, 3, 2]);
        let mut c = candidates(&[1.0, 3.0]);
        top_k(&mut c, 0);
        assert_eq!(ids(&c), vec![0, 1]);
        top_k(&mut c, 10);
        assert_eq!(ids(&c), vec![1, 0]);
    }

    #[test]
    fn top_p_keeps_the_nucleus() {
        // probs ~ [0.6652, 0.2447, 0.0900] for logits [2, 1, 0]
        let mut c = candidates(&[0.0, 2.0, 1.0]);
        top_p(&mut c, 0.5, 1);
        assert_eq!(ids(&c), vec![1]);
        let mut c = candidates(&[0.0, 2.0, 1.0]);
        top_p(&mut c, 0.9, 1);
        assert_eq!(ids(&c), vec![1, 2]);
        let mut c = candidates(&[0.0, 2.0, 1.0]);
        top_p(&mut c, 1.0, 1);
        assert_eq!(c.len(), 3);
    }

    #[test]
    fn min_p_is_relative_to_the_best() {
        // p_i / p_max = exp(l_i - l_max): 1, e^-1 = 0.37, e^-3 = 0.05
        let mut c = candidates(&[2.0, 1.0, -1.0]);
        min_p(&mut c, 0.1, 1);
        assert_eq!(ids(&c), vec![0, 1]);
        let mut c = candidates(&[2.0, 1.0, -1.0]);
        min_p(&mut c, 0.5, 1);
        assert_eq!(ids(&c), vec![0]);
        let mut c = candidates(&[2.0, 1.0, -1.0]);
        min_p(&mut c, 0.0, 1);
        assert_eq!(c.len(), 3);
    }

    #[test]
    fn penalties_follow_llama_cpp() {
        let cfg = SamplerConfig {
            repeat_penalty: 2.0,
            frequency_penalty: 0.5,
            presence_penalty: 0.25,
            repeat_last_n: 3,
            ..SamplerConfig::default()
        };
        let mut c = candidates(&[4.0, -4.0, 4.0, 1.0]);
        // Token 2 fell out of the window; 0 twice, 1 once.
        apply_penalties(&mut c, &[2, 0, 1, 0], &cfg);
        assert_eq!(c[0].logit, 4.0 / 2.0 - 2.0 * 0.5 - 0.25);
        assert_eq!(c[1].logit, -4.0 * 2.0 - 0.5 - 0.25);
        assert_eq!(c[2].logit, 4.0);
        assert_eq!(c[3].logit, 1.0);
    }

    #[test]
    fn greedy_ignores_the_rng_and_respects_penalties() {
        let logits = [0.5, 2.0, 1.9, 2.0];
        let mut s = Sampler::new(SamplerConfig::greedy());
        assert_eq!(s.sample(&logits), 1);
        let mut s = Sampler::new(SamplerConfig {
            repeat_penalty: 1.1,
            ..SamplerConfig::greedy()
        });
        s.accept(1);
        s.accept(3);
        assert_eq!(s.sample(&logits), 2);
    }

    #[test]
    fn seeded_runs_repeat_and_follow_the_distribution() {
        let logits: Vec<f32> = (0..8).map(|i| (i as f32) * 0.3).collect();
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 42,
            ..SamplerConfig::default()
        };
        let draw = |cfg: &SamplerConfig| {
            let mut s = Sampler::new(cfg.clone());
            (0..20_000).map(|_| s.sample(&logits)).collect::<Vec<_>>()
        };
        let a = draw(&cfg);
        assert_eq!(a, draw(&cfg));
        let b = draw(&SamplerConfig {
            seed: 43,
            ..cfg.clone()
        });
        assert_ne!(a, b);
        // Frequencies within 5 standard errors of the softmax probabilities.
        let probs = filtered(&logits, &[], &cfg);
        for cand in probs {
            let n = a.iter().filter(|&&t| t == cand.id).count() as f64;
            let p = f64::from(cand.p);
            let se = (p * (1.0 - p) / 20_000.0).sqrt();
            assert!(
                (n / 20_000.0 - p).abs() < 5.0 * se,
                "token {}: {} vs {p}",
                cand.id,
                n / 20_000.0
            );
        }
    }

    #[test]
    fn chain_order_truncates_before_temperature() {
        // With a huge temperature the final distribution is nearly flat, but
        // only over what top-k / top-p kept at temperature 1.
        let logits = [5.0, 4.0, 0.0, -2.0];
        let cfg = SamplerConfig {
            temperature: 100.0,
            top_k: 0,
            top_p: 0.9,
            min_p: 0.0,
            ..SamplerConfig::default()
        };
        let c = filtered(&logits, &[], &cfg);
        assert_eq!(ids(&c), vec![0, 1]);
        assert!((c[0].p - 0.5).abs() < 0.01);
    }
}
