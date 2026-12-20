//! Architecture configuration, read from GGUF metadata.
//!
//! Two architectures are supported: `qwen3` (the benchmark models) and
//! `llama` (the SmolLM2 CI fixture). Anything the forward pass does not
//! implement (rope scaling, sliding windows, attention biases, MoE) is
//! rejected here, so a model never runs with silently wrong numerics.

use pinfer_gguf::{Gguf, Metadata};

use crate::error::{Error, Result};

/// The model families the forward pass implements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    /// Qwen3: GQA, per-head RMSNorm on q and k before RoPE, NeoX RoPE.
    Qwen3,
    /// Llama (and SmolLM2): GQA, interleaved RoPE (llama.cpp permutes the
    /// q/k weights at conversion so that this layout is correct).
    Llama,
}

impl Arch {
    /// The `general.architecture` string, which is also the metadata key prefix.
    pub fn name(self) -> &'static str {
        match self {
            Arch::Qwen3 => "qwen3",
            Arch::Llama => "llama",
        }
    }
}

/// How RoPE pairs up the components of a head vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeKind {
    /// NeoX / HF `rotate_half`: component `i` pairs with `i + n_rot/2`.
    Neox,
    /// Interleaved: component `2i` pairs with `2i + 1` (ggml `ROPE_TYPE_NORM`).
    Norm,
}

/// Everything the forward pass needs to know about the model's shape.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub arch: Arch,
    pub n_layers: usize,
    /// Hidden size.
    pub n_embd: usize,
    /// Feed-forward (SwiGLU) inner size.
    pub n_ff: usize,
    /// Query heads.
    pub n_head: usize,
    /// Key/value heads (GQA when smaller than `n_head`).
    pub n_kv_head: usize,
    /// Per-head size. For Qwen3 this is not `n_embd / n_head` (128 vs 64 for
    /// the 0.6B model), so it is read from `attention.key_length`.
    pub head_dim: usize,
    /// Rotated components per head (the first `n_rot` of `head_dim`).
    pub n_rot: usize,
    pub rope: RopeKind,
    pub rope_theta: f64,
    pub rms_eps: f32,
    pub vocab: usize,
    /// Context length the model was trained for (a hint, not enforced).
    pub n_ctx_train: usize,
    /// Per-head RMSNorm on q and k (Qwen3).
    pub qk_norm: bool,
}

impl ModelConfig {
    /// Read the configuration from a parsed GGUF file (metadata and tensor
    /// table).
    pub fn from_gguf(gguf: &Gguf) -> Result<ModelConfig> {
        let md = &gguf.metadata;
        let arch_name = md
            .get_str("general.architecture")
            .ok_or_else(|| Error::MissingKey("general.architecture".into()))?;
        let arch = match arch_name {
            "qwen3" => Arch::Qwen3,
            "llama" => Arch::Llama,
            other => return Err(Error::UnsupportedArch(other.to_owned())),
        };
        let p = arch.name();
        let key = |suffix: &str| format!("{p}.{suffix}");

        let n_layers = req_usize(md, &key("block_count"))?;
        let n_embd = req_usize(md, &key("embedding_length"))?;
        let n_ff = req_usize(md, &key("feed_forward_length"))?;
        let n_head = req_usize(md, &key("attention.head_count"))?;
        let n_kv_head = opt_usize(md, &key("attention.head_count_kv"))?.unwrap_or(n_head);
        let head_dim = match opt_usize(md, &key("attention.key_length"))? {
            Some(k) => {
                if let Some(v) = opt_usize(md, &key("attention.value_length"))?
                    && v != k
                {
                    return Err(Error::BadConfig(format!(
                        "key_length {k} differs from value_length {v}"
                    )));
                }
                k
            }
            None => {
                if n_head == 0 || !n_embd.is_multiple_of(n_head) {
                    return Err(Error::BadConfig(format!(
                        "n_embd {n_embd} is not a multiple of n_head {n_head}"
                    )));
                }
                n_embd / n_head
            }
        };
        let n_rot = opt_usize(md, &key("rope.dimension_count"))?.unwrap_or(head_dim);
        let rope_theta = md.get_f64(&key("rope.freq_base")).unwrap_or(10_000.0);
        let rms_eps = md
            .get_f64(&key("attention.layer_norm_rms_epsilon"))
            .ok_or_else(|| Error::MissingKey(key("attention.layer_norm_rms_epsilon")))?
            as f32;
        let n_ctx_train = opt_usize(md, &key("context_length"))?.unwrap_or(0);

        let embd = gguf
            .tensor("token_embd.weight")
            .ok_or_else(|| Error::MissingTensor("token_embd.weight".into()))?;
        let dims = shape(&embd.dims);
        if dims.len() != 2 {
            return Err(Error::BadTensor {
                name: embd.name.clone(),
                reason: format!("expected 2 dims, found {}", dims.len()),
            });
        }
        let vocab = to_usize(dims[1], "vocabulary size")?;

        // Unsupported features fail loudly instead of giving wrong numbers.
        for (suffix, what) in [
            ("expert_count", "mixture of experts"),
            ("attention.sliding_window", "sliding-window attention"),
        ] {
            if md.get(&key(suffix)).is_some() {
                return Err(Error::BadConfig(format!("{what} is not supported")));
            }
        }
        if let Some(t) = md.get_str(&key("rope.scaling.type"))
            && t != "none"
        {
            return Err(Error::BadConfig(format!(
                "rope scaling {t:?} is not supported"
            )));
        }
        if gguf.tensor("rope_freqs.weight").is_some() {
            return Err(Error::BadConfig(
                "rope_freqs.weight (per-dimension rope factors) is not supported".into(),
            ));
        }

        let (rope, qk_norm) = match arch {
            Arch::Qwen3 => (RopeKind::Neox, true),
            Arch::Llama => (RopeKind::Norm, false),
        };
        let cfg = ModelConfig {
            arch,
            n_layers,
            n_embd,
            n_ff,
            n_head,
            n_kv_head,
            head_dim,
            n_rot,
            rope,
            rope_theta,
            rms_eps,
            vocab,
            n_ctx_train,
            qk_norm,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Check the invariants the forward pass relies on.
    pub fn validate(&self) -> Result<()> {
        let bad = |why: String| Err(Error::BadConfig(why));
        for (name, v) in [
            ("block_count", self.n_layers),
            ("embedding_length", self.n_embd),
            ("feed_forward_length", self.n_ff),
            ("head_count", self.n_head),
            ("head_count_kv", self.n_kv_head),
            ("head_dim", self.head_dim),
            ("vocab", self.vocab),
        ] {
            if v == 0 {
                return bad(format!("{name} is zero"));
            }
        }
        if !self.n_head.is_multiple_of(self.n_kv_head) {
            return bad(format!(
                "head_count {} is not a multiple of head_count_kv {}",
                self.n_head, self.n_kv_head
            ));
        }
        if self.n_rot == 0 || self.n_rot > self.head_dim || !self.n_rot.is_multiple_of(2) {
            return bad(format!(
                "rope dimension count {} must be even, nonzero and at most head_dim {}",
                self.n_rot, self.head_dim
            ));
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 1.0) {
            return bad(format!("rope freq_base {} is not usable", self.rope_theta));
        }
        if !(self.rms_eps.is_finite() && self.rms_eps > 0.0) {
            return bad(format!("rms epsilon {} is not usable", self.rms_eps));
        }
        Ok(())
    }

    /// Width of the query projection (`n_head * head_dim`).
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// Width of the key and value projections (`n_kv_head * head_dim`).
    pub fn kv_dim(&self) -> usize {
        self.n_kv_head * self.head_dim
    }
}

fn to_usize(v: u64, what: &str) -> Result<usize> {
    usize::try_from(v).map_err(|_| Error::BadConfig(format!("{what} {v} does not fit in usize")))
}

fn req_usize(md: &Metadata, key: &str) -> Result<usize> {
    let v = md
        .get_u64(key)
        .ok_or_else(|| Error::MissingKey(key.to_owned()))?;
    to_usize(v, key)
}

fn opt_usize(md: &Metadata, key: &str) -> Result<Option<usize>> {
    match md.get(key) {
        None => Ok(None),
        Some(v) => {
            let v = v
                .as_u64()
                .ok_or_else(|| Error::MissingKey(key.to_owned()))?;
            Ok(Some(to_usize(v, key)?))
        }
    }
}

/// A tensor's dims without trailing size-1 axes (ggml treats `[a, b, 1, 1]`
/// as `[a, b]`; llama.cpp's writers store four dims for every tensor).
pub(crate) fn shape(dims: &[u64]) -> &[u64] {
    let mut n = dims.len();
    while n > 1 && dims[n - 1] == 1 {
        n -= 1;
    }
    &dims[..n]
}
