//! Run order (PLAN.md §4.4 rule 4): engines interleaved in randomised blocks.
//!
//! A combo is (engine, model, threads). Round r holds every combo exactly
//! once, in an order shuffled from (order_seed, r), so drift during a
//! campaign hits every engine and model equally. Run ids are deterministic,
//! which lets a later session resume where the last one stopped.

use crate::spec::Spec;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Combo {
    pub engine: usize,
    pub model: usize,
    pub threads: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    /// 1-based round.
    pub round: u32,
    /// Position within the round, 0-based.
    pub index: usize,
    pub combo: Combo,
    pub run_id: String,
}

/// SplitMix64: small, well-mixed, fully deterministic.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in 0..n (n > 0), by rejection.
    fn below(&mut self, n: u64) -> u64 {
        let zone = u64::MAX - u64::MAX % n;
        loop {
            let x = self.next();
            if x < zone {
                return x % n;
            }
        }
    }
}

/// Every combo, engine-major.
pub fn combos(spec: &Spec) -> Vec<Combo> {
    let mut v = Vec::new();
    for engine in 0..spec.engines.len() {
        for model in 0..spec.models.len() {
            for &threads in &spec.matrix.threads {
                v.push(Combo {
                    engine,
                    model,
                    threads,
                });
            }
        }
    }
    v
}

/// The run id of a combo in a round: `r03-llama-pthread-qwen3-1.7b-q4_0-t2`.
pub fn run_id(spec: &Spec, c: Combo, round: u32) -> String {
    format!(
        "r{round:02}-{}-{}-t{}",
        spec.engines[c.engine].name, spec.models[c.model].name, c.threads
    )
}

/// The whole campaign in order: N rounds, each a seeded shuffle of all combos.
pub fn schedule(spec: &Spec) -> Vec<Slot> {
    let base = combos(spec);
    let mut out = Vec::with_capacity(base.len() * spec.campaign.n as usize);
    for round in 1..=spec.campaign.n {
        let mut rng = SplitMix64(
            spec.campaign.order_seed ^ u64::from(round).wrapping_mul(0xa076_1d64_78bd_642f),
        );
        let mut order = base.clone();
        for i in (1..order.len()).rev() {
            let j = rng.below(i as u64 + 1) as usize;
            order.swap(i, j);
        }
        for (index, combo) in order.into_iter().enumerate() {
            out.push(Slot {
                round,
                index,
                combo,
                run_id: run_id(spec, combo, round),
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{EXAMPLE, Spec};
    use std::collections::HashSet;

    #[test]
    fn every_round_has_every_combo_once() {
        let s = Spec::parse(EXAMPLE).unwrap();
        let all = combos(&s);
        assert_eq!(all.len(), 2 * 3);
        let sched = schedule(&s);
        assert_eq!(sched.len(), all.len() * 2);
        for r in 1..=2 {
            let got: HashSet<Combo> = sched
                .iter()
                .filter(|x| x.round == r)
                .map(|x| x.combo)
                .collect();
            assert_eq!(got.len(), all.len());
        }
        let ids: HashSet<&str> = sched.iter().map(|x| x.run_id.as_str()).collect();
        assert_eq!(ids.len(), sched.len(), "run ids unique");
    }

    #[test]
    fn deterministic_and_seed_dependent() {
        let s = Spec::parse(EXAMPLE).unwrap();
        assert_eq!(schedule(&s), schedule(&s));
        let mut s2 = s.clone();
        s2.campaign.order_seed = 8;
        let a: Vec<_> = schedule(&s).into_iter().map(|x| x.run_id).collect();
        let b: Vec<_> = schedule(&s2).into_iter().map(|x| x.run_id).collect();
        assert_ne!(a, b);
        assert!(a[0].starts_with("r01-"));
    }

    #[test]
    fn rounds_differ() {
        // With 32 combos (the baseline's size) two rounds share an order with
        // probability 1/32!, so this checks the per-round seeding.
        let mut s = Spec::parse(EXAMPLE).unwrap();
        s.matrix.threads = vec![1, 2, 3, 4];
        let m = s.models[0].clone();
        for q in ["a", "b", "c"] {
            let mut m2 = m.clone();
            m2.name = format!("{}-{q}", m.name);
            s.models.push(m2);
        }
        let sched = schedule(&s);
        let r1: Vec<Combo> = sched
            .iter()
            .filter(|x| x.round == 1)
            .map(|x| x.combo)
            .collect();
        let r2: Vec<Combo> = sched
            .iter()
            .filter(|x| x.round == 2)
            .map(|x| x.combo)
            .collect();
        assert_eq!(r1.len(), 32);
        assert_ne!(r1, r2);
    }
}
