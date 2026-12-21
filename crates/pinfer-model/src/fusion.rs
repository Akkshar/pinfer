//! The decode fusions of PLAN.md §3.5, each switchable on its own so that
//! every one can be measured against the unfused sequence. Fused and
//! unfused paths compute the same values bit for bit.

use std::fmt;

/// Which fusions the decode path (one token, quantised numerics, all
/// weights repacked) applies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fusions {
    /// RMSNorm writes the Q8_0 activations once, and every product that
    /// reads the normalised vector shares them (instead of each product
    /// quantising its own copy).
    pub norm_quant: bool,
    /// Q, K and V as one matrix of `q_dim + 2 * kv_dim` rows. Decided when
    /// the weights are repacked.
    pub qkv: bool,
    /// Gate and up as one product whose epilogue computes `silu(gate) * up`
    /// and quantises it for the down projection, on the threads that made
    /// it. The weight groups are interleaved when the weights are repacked.
    pub gate_up: bool,
    /// RoPE writes the key straight into the f16 cache (and the value is
    /// converted straight from the product's output).
    pub rope_kv: bool,
    /// The output head keeps a running arg-max / top-k per thread instead
    /// of a vocabulary-sized logits vector. Used by the greedy entry
    /// points only.
    pub head: bool,
}

const NAMES: [&str; 5] = ["norm_quant", "qkv", "gate_up", "rope_kv", "head"];

impl Fusions {
    pub const NONE: Fusions = Fusions {
        norm_quant: false,
        qkv: false,
        gate_up: false,
        rope_kv: false,
        head: false,
    };
    pub const ALL: Fusions = Fusions {
        norm_quant: true,
        qkv: true,
        gate_up: true,
        rope_kv: true,
        head: true,
    };

    /// `none`, `all`, or a comma-separated list of fusion names.
    pub fn parse(s: &str) -> Result<Fusions, String> {
        let s = s.trim();
        match s {
            "none" | "" => return Ok(Fusions::NONE),
            "all" => return Ok(Fusions::ALL),
            _ => {}
        }
        let mut f = Fusions::NONE;
        for name in s.split(',') {
            match name.trim() {
                "norm_quant" => f.norm_quant = true,
                "qkv" => f.qkv = true,
                "gate_up" => f.gate_up = true,
                "rope_kv" => f.rope_kv = true,
                "head" => f.head = true,
                other => {
                    return Err(format!(
                        "unknown fusion {other:?}; expected none, all or a list of {}",
                        NAMES.join(", ")
                    ));
                }
            }
        }
        Ok(f)
    }

    fn flags(self) -> [bool; 5] {
        [
            self.norm_quant,
            self.qkv,
            self.gate_up,
            self.rope_kv,
            self.head,
        ]
    }
}

impl fmt::Display for Fusions {
    /// The form [`Fusions::parse`] reads back.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Fusions::NONE {
            return f.write_str("none");
        }
        if *self == Fusions::ALL {
            return f.write_str("all");
        }
        let on: Vec<&str> = NAMES
            .iter()
            .zip(self.flags())
            .filter_map(|(n, on)| on.then_some(*n))
            .collect();
        f.write_str(&on.join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_display_round_trip() {
        for s in [
            "none",
            "all",
            "qkv",
            "norm_quant,head",
            "qkv,gate_up,rope_kv",
        ] {
            assert_eq!(Fusions::parse(s).unwrap().to_string(), s);
        }
        assert!(Fusions::parse("qkv,bogus").is_err());
    }
}
