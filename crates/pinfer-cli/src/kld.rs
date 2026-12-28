//! llama-perplexity's KL-divergence file format and statistics, ported from
//! llama.cpp b13385 (`tools/perplexity/perplexity.cpp`) with the same
//! floating-point steps, so pinfer and llama.cpp are scored on the same
//! tokens by the same arithmetic. llama.cpp is MIT-licensed, Copyright (c)
//! 2023-2026 The ggml authors; its licence is in `THIRD-PARTY-NOTICES.md`.
//!
//! File: `"_logits_"`, `u32 n_ctx`, `i32 n_vocab`, `i32 n_chunk`, the
//! evaluation tokens `i32[n_chunk * n_ctx]`, then for every chunk one record
//! per scored position (`n_ctx - 1 - n_ctx/2` of them, the positions from
//! `n_ctx/2` on). A record is `2 * ((n_vocab + 1) / 2) + 4` u16: an f32
//! scale, an f32 minimum log-probability, then the log-probabilities
//! quantised to u16. All little-endian.

use std::io::{self, Read, Write};

pub const MAGIC: &[u8; 8] = b"_logits_";

/// The file header and the evaluation tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub n_ctx: u32,
    pub n_vocab: i32,
    pub n_chunk: i32,
    /// `n_chunk * n_ctx` tokens, chunk after chunk (BOS not substituted).
    pub tokens: Vec<i32>,
}

impl Header {
    pub fn read(r: &mut impl Read) -> io::Result<Header> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(bad("not a llama-perplexity log-probability file"));
        }
        let n_ctx = u32::from_le_bytes(read4(r)?);
        let n_vocab = i32::from_le_bytes(read4(r)?);
        let n_chunk = i32::from_le_bytes(read4(r)?);
        if n_ctx < 4 || n_vocab < 1 || n_chunk < 1 {
            return Err(bad(&format!(
                "bad header: n_ctx {n_ctx}, n_vocab {n_vocab}, n_chunk {n_chunk}"
            )));
        }
        let n = n_ctx as usize * n_chunk as usize;
        let mut raw = vec![0u8; n * 4];
        r.read_exact(&mut raw)?;
        let tokens = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        Ok(Header {
            n_ctx,
            n_vocab,
            n_chunk,
            tokens,
        })
    }

    pub fn write(&self, w: &mut impl Write) -> io::Result<()> {
        w.write_all(MAGIC)?;
        w.write_all(&self.n_ctx.to_le_bytes())?;
        w.write_all(&self.n_vocab.to_le_bytes())?;
        w.write_all(&self.n_chunk.to_le_bytes())?;
        for t in &self.tokens {
            w.write_all(&t.to_le_bytes())?;
        }
        Ok(())
    }

    /// The first scored position of a chunk.
    pub fn first(&self) -> usize {
        self.n_ctx as usize / 2
    }

    /// Scored positions (records) per chunk.
    pub fn records_per_chunk(&self) -> usize {
        self.n_ctx as usize - 1 - self.first()
    }

    /// The tokens of chunk `c`.
    pub fn chunk(&self, c: usize) -> &[i32] {
        let n = self.n_ctx as usize;
        &self.tokens[c * n..(c + 1) * n]
    }
}

/// u16 per record.
pub fn record_len(n_vocab: usize) -> usize {
    2 * n_vocab.div_ceil(2) + 4
}

fn read4(r: &mut impl Read) -> io::Result<[u8; 4]> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(b)
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_owned())
}

/// Read `n` records into `out` (resized to `n * record_len`).
pub fn read_records(
    r: &mut impl Read,
    n_vocab: usize,
    n: usize,
    out: &mut Vec<u16>,
) -> io::Result<()> {
    let len = n * record_len(n_vocab);
    let mut raw = vec![0u8; len * 2];
    r.read_exact(&mut raw)?;
    out.clear();
    out.extend(
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b)),
    );
    Ok(())
}

pub fn write_records(w: &mut impl Write, recs: &[u16]) -> io::Result<()> {
    let mut raw = Vec::with_capacity(recs.len() * 2);
    for v in recs {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&raw)
}

fn rec_floats(rec: &[u16]) -> (f32, f32) {
    let f = |i: usize| f32::from_bits(u32::from(rec[i]) | (u32::from(rec[i + 1]) << 16));
    (f(0), f(2))
}

/// `max(logits)` and `log(sum(exp(logits - max)))` as llama-perplexity
/// computes them (f32 `expf`, f64 sum, f64 `log` rounded to f32).
fn max_lse(logits: &[f32]) -> (f32, usize, f32) {
    let mut max = logits[0];
    let mut imax = 0;
    for (i, &l) in logits.iter().enumerate().skip(1) {
        if l > max {
            max = l;
            imax = i;
        }
    }
    let mut sum_exp = 0f64;
    for &l in logits {
        sum_exp += f64::from((l - max).exp());
    }
    (max, imax, sum_exp.ln() as f32)
}

/// Encode one position's logits into a record (`record_len(n_vocab)` u16)
/// as llama-perplexity's `--kl-divergence-base` does. Returns the negative
/// log-likelihood of `tok`.
pub fn encode_record(logits: &[f32], tok: usize, rec: &mut [u16]) -> f64 {
    let n_vocab = logits.len();
    debug_assert_eq!(rec.len(), record_len(n_vocab));
    let mut max = logits[0];
    let mut min = logits[0];
    for &l in &logits[1..] {
        max = max.max(l);
        min = min.min(l);
    }
    min = min.max(max - 16.0);
    let mut sum_exp = 0f64;
    for &l in logits {
        sum_exp += f64::from((l - max).exp());
    }
    let lse = sum_exp.ln() as f32;
    let min_log_prob = min - max - lse;
    let scale = (max - min) / 65535.0;
    let (s, m) = (scale.to_bits(), min_log_prob.to_bits());
    rec[0] = s as u16;
    rec[1] = (s >> 16) as u16;
    rec[2] = m as u16;
    rec[3] = (m >> 16) as u16;
    let out = &mut rec[4..4 + n_vocab];
    if scale != 0.0 {
        let inv = 1.0 / scale;
        for (o, &l) in out.iter_mut().zip(logits) {
            // nearest_int(): round half to even; the int → u16 store wraps.
            *o = if l > min {
                (inv * (l - min)).round_ties_even() as i32 as u16
            } else {
                0
            };
        }
    } else {
        out.fill(0);
    }
    rec[4 + n_vocab..].fill(0);
    f64::from(max + lse - logits[tok])
}

/// The running sums of llama-perplexity's `kl_divergence_result` plus the
/// per-token values for the percentiles.
#[derive(Clone, Debug, Default)]
pub struct KldAcc {
    sum_nll: f64,
    sum_nll2: f64,
    sum_nll_base: f64,
    sum_nll_base2: f64,
    sum_nll_nll_base: f64,
    sum_kld: f64,
    sum_kld2: f64,
    sum_p_diff: f64,
    sum_p_diff2: f64,
    sum_p_diff4: f64,
    max_p_diff: f32,
    n_same_top: usize,
    count: usize,
    kld_values: Vec<f32>,
    p_diff_values: Vec<f32>,
}

impl KldAcc {
    /// Score one position: `logits` of the model under test, `rec` the base
    /// record, `tok` the token that follows.
    pub fn add(&mut self, logits: &[f32], rec: &[u16], tok: usize) {
        let n_vocab = logits.len();
        let (mut max, imax, lse) = max_lse(logits);
        let (scale, min_log_prob) = rec_floats(rec);
        let base = &rec[4..4 + n_vocab];

        let nll = max + lse - logits[tok];
        self.sum_nll += f64::from(nll);
        self.sum_nll2 += f64::from(nll * nll);
        let nll_base = -(scale * f32::from(base[tok]) + min_log_prob);
        self.sum_nll_base += f64::from(nll_base);
        self.sum_nll_base2 += f64::from(nll_base * nll_base);
        self.sum_nll_nll_base += f64::from(nll * nll_base);

        max += lse;
        let mut sum = 0f64;
        let mut imax_base = 0;
        let mut p_log_base_max = 0f32;
        for (i, (&b, &l)) in base.iter().zip(logits).enumerate() {
            let p_log_base = scale * f32::from(b) + min_log_prob;
            if i == 0 || p_log_base > p_log_base_max {
                p_log_base_max = p_log_base;
                imax_base = i;
            }
            if p_log_base > -16.0 {
                let p_base = p_log_base.exp();
                sum += f64::from(p_base * (p_log_base - l + max));
            }
        }
        self.sum_kld += sum;
        self.sum_kld2 += sum * sum;
        self.count += 1;
        if imax == imax_base {
            self.n_same_top += 1;
        }
        let p_diff = (-nll).exp() - (-nll_base).exp();
        self.sum_p_diff += f64::from(p_diff);
        let p_diff2 = f64::from(p_diff * p_diff);
        self.sum_p_diff2 += p_diff2;
        self.sum_p_diff4 += p_diff2 * p_diff2;
        self.max_p_diff = self.max_p_diff.max(p_diff.abs());
        self.kld_values.push(sum as f32);
        self.p_diff_values.push(p_diff);
    }

    /// Mean negative log-likelihood of the model under test so far.
    pub fn mean_nll(&self) -> f64 {
        self.sum_nll / self.count.max(1) as f64
    }

    pub fn same_top(&self) -> f64 {
        self.n_same_top as f64 / self.count.max(1) as f64
    }

    pub fn mean_kld(&self) -> f64 {
        self.sum_kld / self.count.max(1) as f64
    }

    /// llama-perplexity's summary (it prints it only from 100 tokens on).
    pub fn summary(&self) -> Option<Summary> {
        if self.count < 100 {
            return None;
        }
        let n = self.count;
        let mut kv = self.kld_values.clone();
        kv.sort_by(f32::total_cmp);
        let mut pv = self.p_diff_values.clone();
        pv.sort_by(f32::total_cmp);

        let log_ppl = mean_unc(self.sum_nll, self.sum_nll2, n);
        let log_ppl_base = mean_unc(self.sum_nll_base, self.sum_nll_base2, n);
        let cov = covariance(self.sum_nll, self.sum_nll_base, self.sum_nll_nll_base, n);
        let ppl = log_ppl.0.exp();
        let ppl_base = log_ppl_base.0.exp();
        let ratio = log_ppl.0 - log_ppl_base.0;
        let ratio_unc =
            (log_ppl.1 * log_ppl.1 + log_ppl_base.1 * log_ppl_base.1 - 2.0 * cov).sqrt();
        let kld = mean_unc(self.sum_kld, self.sum_kld2, n);
        let pd = mean_unc(self.sum_p_diff, self.sum_p_diff2, n);
        let mse = mean_unc(self.sum_p_diff2, self.sum_p_diff4, n);
        let rms = mse.0.sqrt();
        let same = self.n_same_top as f64 / n as f64;
        let kq = |f: f32| f64::from(percentile(&kv, f));
        let pq = |f: f32| f64::from(percentile(&pv, f));
        Some(Summary {
            count: n,
            ppl,
            ppl_unc: ppl * log_ppl.1,
            ppl_base,
            ppl_base_unc: ppl_base * log_ppl_base.1,
            cor_ln_ppl: cov / (log_ppl.1 * log_ppl_base.1),
            ln_ppl_ratio: ratio,
            ln_ppl_ratio_unc: ratio_unc,
            kld_mean: kld.0,
            kld_unc: kld.1,
            kld_max: f64::from(*kv.last().unwrap_or(&0.0)),
            kld_p999: kq(0.999),
            kld_p99: kq(0.990),
            kld_p95: kq(0.950),
            kld_p90: kq(0.900),
            kld_median: f64::from(median(&kv)),
            kld_p10: kq(0.100),
            kld_p5: kq(0.050),
            kld_p1: kq(0.010),
            kld_p01: kq(0.001),
            kld_min: f64::from(*kv.first().unwrap_or(&0.0)),
            p_diff_mean: pd.0,
            p_diff_unc: pd.1,
            p_diff_max: f64::from(*pv.last().unwrap_or(&0.0)),
            p_diff_p99: pq(0.990),
            p_diff_median: f64::from(median(&pv)),
            p_diff_p1: pq(0.010),
            p_diff_min: f64::from(*pv.first().unwrap_or(&0.0)),
            rms_p_diff: rms,
            rms_p_diff_unc: 0.5 / rms * mse.1,
            same_top: same,
            same_top_unc: (same * (1.0 - same) / (n - 1) as f64).sqrt(),
        })
    }
}

fn mean_unc(sum: f64, sum2: f64, n: usize) -> (f64, f64) {
    if n < 1 {
        return (0.0, 0.0);
    }
    let f = sum / n as f64;
    let df = sum2 / n as f64 - f * f;
    let df = if df > 0.0 && n > 10 {
        (df / (n - 1) as f64).sqrt()
    } else {
        0.0
    };
    (f, df)
}

fn covariance(a: f64, b: f64, ab: f64, n: usize) -> f64 {
    if n < 10 {
        return 0.0;
    }
    let n = n as f64;
    (ab / n - (a / n) * (b / n)) / (n - 1.0)
}

/// llama-perplexity's percentile: linear interpolation in f32 on sorted values.
fn percentile(v: &[f32], fraction: f32) -> f32 {
    if fraction <= 0.0 {
        return v[0];
    }
    if fraction >= 1.0 {
        return v[v.len() - 1];
    }
    let mut p = fraction * (v.len() - 1) as f32;
    let ip = p as usize;
    p -= ip as f32;
    (1.0 - p) * v[ip] + p * v[(ip + 1).min(v.len() - 1)]
}

fn median(v: &[f32]) -> f32 {
    let n = v.len();
    if n.is_multiple_of(2) {
        0.5 * (v[n / 2] + v[n / 2 - 1])
    } else {
        v[n / 2]
    }
}

/// The statistics llama-perplexity prints after a KL-divergence run.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Summary {
    pub count: usize,
    pub ppl: f64,
    pub ppl_unc: f64,
    pub ppl_base: f64,
    pub ppl_base_unc: f64,
    pub cor_ln_ppl: f64,
    pub ln_ppl_ratio: f64,
    pub ln_ppl_ratio_unc: f64,
    pub kld_mean: f64,
    pub kld_unc: f64,
    pub kld_max: f64,
    pub kld_p999: f64,
    pub kld_p99: f64,
    pub kld_p95: f64,
    pub kld_p90: f64,
    pub kld_median: f64,
    pub kld_p10: f64,
    pub kld_p5: f64,
    pub kld_p1: f64,
    pub kld_p01: f64,
    pub kld_min: f64,
    pub p_diff_mean: f64,
    pub p_diff_unc: f64,
    pub p_diff_max: f64,
    pub p_diff_p99: f64,
    pub p_diff_median: f64,
    pub p_diff_p1: f64,
    pub p_diff_min: f64,
    pub rms_p_diff: f64,
    pub rms_p_diff_unc: f64,
    pub same_top: f64,
    pub same_top_unc: f64,
}

impl Summary {
    /// The report in llama-perplexity's layout (the lines it prints).
    pub fn text(&self) -> String {
        let s = self;
        let mut o = String::new();
        o += "====== Perplexity statistics ======\n";
        o += &format!(
            "Mean PPL(Q)                   : {:10.6} ± {:10.6}\n",
            s.ppl, s.ppl_unc
        );
        o += &format!(
            "Mean PPL(base)                : {:10.6} ± {:10.6}\n",
            s.ppl_base, s.ppl_base_unc
        );
        o += &format!(
            "Cor(ln(PPL(Q)), ln(PPL(base))): {:6.2}%\n",
            100.0 * s.cor_ln_ppl
        );
        o += &format!(
            "Mean ln(PPL(Q)/PPL(base))     : {:10.6} ± {:10.6}\n\n",
            s.ln_ppl_ratio, s.ln_ppl_ratio_unc
        );
        o += "====== KL divergence statistics ======\n";
        o += &format!("Mean    KLD: {:10.6} ± {:10.6}\n", s.kld_mean, s.kld_unc);
        for (name, v) in [
            ("Maximum", s.kld_max),
            ("99.9%  ", s.kld_p999),
            ("99.0%  ", s.kld_p99),
            ("95.0%  ", s.kld_p95),
            ("90.0%  ", s.kld_p90),
            ("Median ", s.kld_median),
            ("10.0%  ", s.kld_p10),
            (" 5.0%  ", s.kld_p5),
            (" 1.0%  ", s.kld_p1),
            (" 0.1%  ", s.kld_p01),
            ("Minimum", s.kld_min),
        ] {
            o += &format!("{name} KLD: {v:10.6}\n");
        }
        o += "\n====== Token probability statistics ======\n";
        o += &format!(
            "Mean    Δp: {:6.3} ± {:5.3} %\n",
            100.0 * s.p_diff_mean,
            100.0 * s.p_diff_unc
        );
        for (name, v) in [
            ("Maximum", s.p_diff_max),
            ("99.0%  ", s.p_diff_p99),
            ("Median ", s.p_diff_median),
            (" 1.0%  ", s.p_diff_p1),
            ("Minimum", s.p_diff_min),
        ] {
            o += &format!("{name} Δp: {:6.3}%\n", 100.0 * v);
        }
        o += &format!(
            "RMS Δp    : {:6.3} ± {:5.3} %\n",
            100.0 * s.rms_p_diff,
            100.0 * s.rms_p_diff_unc
        );
        o += &format!(
            "Same top p: {:6.3} ± {:5.3} %\n",
            100.0 * s.same_top,
            100.0 * s.same_top_unc
        );
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 20.0 - 10.0
            })
            .collect()
    }

    #[test]
    fn header_round_trips() {
        let h = Header {
            n_ctx: 8,
            n_vocab: 5,
            n_chunk: 2,
            tokens: (0..16).collect(),
        };
        let mut buf = Vec::new();
        h.write(&mut buf).unwrap();
        assert_eq!(&buf[..8], MAGIC);
        assert_eq!(buf.len(), 8 + 12 + 64);
        let back = Header::read(&mut buf.as_slice()).unwrap();
        assert_eq!(back, h);
        assert_eq!((back.first(), back.records_per_chunk()), (4, 3));
        assert_eq!(back.chunk(1), &(8..16).collect::<Vec<_>>()[..]);
        assert!(Header::read(&mut &b"_logitz_xxxxxxxxxxxx"[..]).is_err());
    }

    #[test]
    fn record_decodes_to_the_log_probabilities() {
        let n = 1001; // odd: one u16 of padding
        assert_eq!(record_len(n), 1006);
        let l = logits(3, n);
        let mut rec = vec![7u16; record_len(n)];
        let nll = encode_record(&l, 17, &mut rec);
        assert_eq!(*rec.last().unwrap(), 0);
        let (scale, min_lp) = rec_floats(&rec);
        let max = l.iter().copied().fold(f32::MIN, f32::max);
        let lse = l
            .iter()
            .map(|&x| f64::from(x - max).exp())
            .sum::<f64>()
            .ln();
        for (i, &x) in l.iter().enumerate() {
            let want = f64::from(x - max) - lse;
            let got = f64::from(scale * f32::from(rec[4 + i]) + min_lp);
            // Logits more than 16 below the maximum all get the floor.
            if x - max > -16.0 {
                assert!(
                    (got - want).abs() <= f64::from(scale),
                    "{i}: {got} vs {want}"
                );
            } else {
                assert_eq!(rec[4 + i], 0);
            }
        }
        assert!((nll - (lse - f64::from(l[17] - max))).abs() < 1e-5);
    }

    #[test]
    fn identical_logits_give_near_zero_kld_and_full_agreement() {
        let n = 512;
        let mut acc = KldAcc::default();
        let mut rec = vec![0u16; record_len(n)];
        for k in 0..150 {
            // A range under 16, so no target logit is clamped to the floor.
            let l: Vec<f32> = logits(k, n).iter().map(|x| 0.5 * x).collect();
            encode_record(&l, k as usize % n, &mut rec);
            acc.add(&l, &rec, k as usize % n);
        }
        let s = acc.summary().unwrap();
        assert_eq!(s.count, 150);
        assert_eq!(s.same_top, 1.0);
        // Only the u16 quantisation of the base separates them.
        assert!(s.kld_mean.abs() < 1e-6, "{}", s.kld_mean);
        assert!((s.ppl / s.ppl_base - 1.0).abs() < 1e-4);
        assert!(s.text().contains("Same top p: 100.000"));
    }

    #[test]
    fn kld_matches_a_direct_f64_computation() {
        let n = 300;
        let mut acc = KldAcc::default();
        let mut rec = vec![0u16; record_len(n)];
        let mut want = 0f64;
        let mut same = 0;
        let lsm = |l: &[f32]| {
            let max = l.iter().copied().fold(f32::MIN, f32::max);
            let lse = l
                .iter()
                .map(|&x| f64::from(x - max).exp())
                .sum::<f64>()
                .ln();
            l.iter()
                .map(|&x| f64::from(x - max) - lse)
                .collect::<Vec<_>>()
        };
        let am = |l: &[f32]| (0..l.len()).fold(0, |b, i| if l[i] > l[b] { i } else { b });
        for k in 0..120 {
            let base = logits(1000 + k, n);
            let q: Vec<f32> = base
                .iter()
                .zip(logits(k, n))
                .map(|(&b, e)| b + 0.05 * e)
                .collect();
            encode_record(&base, 0, &mut rec);
            acc.add(&q, &rec, 0);
            let (pb, pq) = (lsm(&base), lsm(&q));
            want += pb
                .iter()
                .zip(&pq)
                .filter(|(b, _)| **b > -16.0)
                .map(|(b, q)| b.exp() * (b - q))
                .sum::<f64>();
            same += usize::from(am(&base) == am(&q));
        }
        let s = acc.summary().unwrap();
        let want = want / 120.0;
        assert!(
            (s.kld_mean - want).abs() < 2e-4 * want.max(1e-3),
            "{} vs {want}",
            s.kld_mean
        );
        assert!((s.same_top - same as f64 / 120.0).abs() < 1e-12);
    }
}
