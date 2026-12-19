//! The tokenizer: vocabulary, merges, special tokens and the encode/decode paths.

use pinfer_gguf::{Array, Gguf};

use crate::bpe::{FastMap, MergeTable, Scratch};
use crate::bytes::{BYTE_TO_CHAR, spelled_bytes};
use crate::error::{Error, Result};
use crate::pretok::PreTokenizer;
use crate::special::SpecialTrie;

/// llama.cpp / gguf `TokenType` values that matter here.
const TYPE_CONTROL: i32 = 3;
const TYPE_USER_DEFINED: i32 = 4;

/// Which pre-tokeniser to use (`tokenizer.ggml.pre`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreKind {
    /// Qwen2 / Qwen3: [`crate::QWEN2_PATTERN`].
    Qwen2,
}

impl PreKind {
    /// Parse the GGUF `tokenizer.ggml.pre` string.
    pub fn from_name(name: &str) -> Result<PreKind> {
        match name {
            "qwen2" => Ok(PreKind::Qwen2),
            other => Err(Error::UnsupportedPre(other.to_string())),
        }
    }
}

/// Ids of the tokens a model treats specially, and whether to add BOS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecialIds {
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub pad: Option<u32>,
    /// `tokenizer.ggml.add_bos_token` (false for Qwen).
    pub add_bos: bool,
}

/// A byte-level BPE tokenizer.
pub struct Tokenizer {
    pre: PreTokenizer,
    merges: MergeTable,
    /// Token id of each single byte.
    byte_ids: [u32; 256],
    /// The bytes each token stands for, concatenated; `starts[id]..starts[id+1]`.
    bytes: Vec<u8>,
    starts: Vec<usize>,
    is_special: Vec<bool>,
    specials: SpecialTrie,
    ids: SpecialIds,
}

impl Tokenizer {
    /// Build from vocabulary strings in the GPT-2 byte-to-unicode spelling.
    ///
    /// * `tokens[id]` is the spelling of token `id`;
    /// * `merges` are `"left right"` rules, best (lowest rank) first;
    /// * `token_types[id]` follows gguf (`3` control, `4` user-defined, ...):
    ///   control and user-defined tokens are the *special tokens* that
    ///   [`Tokenizer::encode`] recognises in raw text. `None` means all normal;
    /// * if a string appears twice in `tokens`, merges refer to its first id.
    pub fn new(
        tokens: &[String],
        merges: &[String],
        token_types: Option<&[i32]>,
        pre: PreKind,
        ids: SpecialIds,
    ) -> Result<Tokenizer> {
        if u32::try_from(tokens.len()).is_err() {
            return Err(Error::VocabTooLarge(tokens.len()));
        }
        if let Some(t) = token_types
            && t.len() != tokens.len()
        {
            return Err(Error::BadMetadata {
                key: "tokenizer.ggml.token_type",
                reason: "length differs from tokenizer.ggml.tokens",
            });
        }

        let mut by_text: FastMap<&str, u32> = FastMap::default();
        by_text.reserve(tokens.len());
        for (id, t) in tokens.iter().enumerate() {
            by_text.entry(t.as_str()).or_insert(id as u32);
        }

        // One token per byte value is the floor for byte-level BPE.
        let mut byte_ids = [0u32; 256];
        for (b, slot) in byte_ids.iter_mut().enumerate() {
            let mut buf = [0u8; 4];
            let spelling: &str = BYTE_TO_CHAR[b].encode_utf8(&mut buf);
            *slot = *by_text
                .get(spelling)
                .ok_or(Error::MissingByteToken(b as u8))?;
        }

        let mut table = MergeTable::with_capacity(merges.len());
        for (index, m) in merges.iter().enumerate() {
            let bad = |reason| Error::BadMerge { index, reason };
            let (l, r) = m
                .split_once(' ')
                .ok_or_else(|| bad("no space between the two tokens"))?;
            if l.is_empty() || r.is_empty() || r.contains(' ') {
                return Err(bad("expected exactly two non-empty tokens"));
            }
            let left = *by_text
                .get(l)
                .ok_or_else(|| bad("left token is not in the vocabulary"))?;
            let right = *by_text
                .get(r)
                .ok_or_else(|| bad("right token is not in the vocabulary"))?;
            let joined = format!("{l}{r}");
            let merged = *by_text
                .get(joined.as_str())
                .ok_or_else(|| bad("merged token is not in the vocabulary"))?;
            let rank = u32::try_from(index).map_err(|_| bad("too many merges"))?;
            table.insert(left, right, rank, merged);
        }

        let mut bytes = Vec::new();
        let mut starts = Vec::with_capacity(tokens.len() + 1);
        let mut is_special = vec![false; tokens.len()];
        let mut specials = SpecialTrie::new();
        for (id, t) in tokens.iter().enumerate() {
            starts.push(bytes.len());
            let ty = token_types.map_or(1, |v| v[id]);
            let special = ty == TYPE_CONTROL || ty == TYPE_USER_DEFINED;
            if special {
                // Special tokens are spelled literally, not in the byte alphabet.
                bytes.extend_from_slice(t.as_bytes());
                specials.insert(t.as_bytes(), id as u32);
                is_special[id] = true;
            } else if let Some(b) = spelled_bytes(t) {
                bytes.extend_from_slice(&b);
            } else {
                bytes.extend_from_slice(t.as_bytes());
            }
        }
        starts.push(bytes.len());

        Ok(Tokenizer {
            pre: match pre {
                PreKind::Qwen2 => PreTokenizer::qwen2()?,
            },
            merges: table,
            byte_ids,
            bytes,
            starts,
            is_special,
            specials,
            ids,
        })
    }

    /// Build from the `tokenizer.ggml.*` keys of a parsed GGUF.
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer> {
        let md = &g.metadata;
        let model = md
            .get_str("tokenizer.ggml.model")
            .ok_or(Error::MissingKey("tokenizer.ggml.model"))?;
        if model != "gpt2" {
            return Err(Error::UnsupportedModel(model.to_string()));
        }
        let pre = PreKind::from_name(
            md.get_str("tokenizer.ggml.pre")
                .ok_or(Error::MissingKey("tokenizer.ggml.pre"))?,
        )?;
        let tokens = md
            .get_array("tokenizer.ggml.tokens")
            .and_then(Array::as_strs)
            .ok_or(Error::MissingKey("tokenizer.ggml.tokens"))?;
        let merges = md
            .get_array("tokenizer.ggml.merges")
            .and_then(Array::as_strs)
            .ok_or(Error::MissingKey("tokenizer.ggml.merges"))?;
        let types: Option<Vec<i32>> = match md.get_array("tokenizer.ggml.token_type") {
            None => None,
            Some(a) => Some(match (a.as_i32s(), a.as_u32s()) {
                (Some(v), _) => v.to_vec(),
                (_, Some(v)) => v.iter().map(|&x| i32::try_from(x).unwrap_or(-1)).collect(),
                _ => {
                    return Err(Error::BadMetadata {
                        key: "tokenizer.ggml.token_type",
                        reason: "not an array of 32-bit integers",
                    });
                }
            }),
        };
        let id = |key: &'static str| -> Result<Option<u32>> {
            match md.get_u64(key) {
                None => Ok(None),
                Some(v) => u32::try_from(v)
                    .ok()
                    .filter(|&v| (v as usize) < tokens.len())
                    .map(Some)
                    .ok_or(Error::BadMetadata {
                        key,
                        reason: "token id is outside the vocabulary",
                    }),
            }
        };
        let ids = SpecialIds {
            bos: id("tokenizer.ggml.bos_token_id")?,
            eos: id("tokenizer.ggml.eos_token_id")?,
            pad: id("tokenizer.ggml.padding_token_id")?,
            add_bos: md.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
        };
        Tokenizer::new(tokens, merges, types.as_deref(), pre, ids)
    }

    /// Number of tokens in the vocabulary (including unused padding entries).
    pub fn vocab_size(&self) -> usize {
        self.is_special.len()
    }

    /// Number of distinct merge rules.
    pub fn n_merges(&self) -> usize {
        self.merges.len()
    }

    pub fn bos_id(&self) -> Option<u32> {
        self.ids.bos
    }

    pub fn eos_id(&self) -> Option<u32> {
        self.ids.eos
    }

    pub fn pad_id(&self) -> Option<u32> {
        self.ids.pad
    }

    /// Whether the model asks for a BOS token in front of every prompt.
    pub fn add_bos(&self) -> bool {
        self.ids.add_bos
    }

    /// Is `id` a control or user-defined token (one that text can name directly)?
    pub fn is_special(&self, id: u32) -> bool {
        self.is_special.get(id as usize).copied().unwrap_or(false)
    }

    /// The special tokens, in id order: `(id, text)`.
    pub fn special_tokens(&self) -> Vec<(u32, String)> {
        (0..self.vocab_size() as u32)
            .filter(|&id| self.is_special(id))
            .filter_map(|id| {
                let b = self.token_bytes(id)?;
                Some((id, String::from_utf8_lossy(b).into_owned()))
            })
            .collect()
    }

    /// The bytes token `id` stands for.
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        let i = id as usize;
        let (a, b) = (*self.starts.get(i)?, *self.starts.get(i + 1)?);
        self.bytes.get(a..b)
    }

    /// Encode `text`, recognising special tokens written out in it
    /// (`<|im_start|>` becomes one id). Does not add BOS.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_with(text, true)
    }

    /// Encode `text`. With `parse_special == false` special-token spellings are
    /// ordinary text.
    pub fn encode_with(&self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        let mut scratch = Scratch::default();
        let mut ids = Vec::new();
        if !parse_special || self.specials.is_empty() {
            self.encode_plain(text, &mut out, &mut ids, &mut scratch)?;
            return Ok(out);
        }
        let bytes = text.as_bytes();
        let mut start = 0;
        let mut i = 0;
        while i < bytes.len() {
            if text.is_char_boundary(i)
                && let Some((len, id)) = self.specials.longest_prefix(&bytes[i..])
            {
                if start < i {
                    self.encode_plain(&text[start..i], &mut out, &mut ids, &mut scratch)?;
                }
                out.push(id);
                i += len;
                start = i;
            } else {
                i += 1;
            }
        }
        if start < bytes.len() {
            self.encode_plain(&text[start..], &mut out, &mut ids, &mut scratch)?;
        }
        Ok(out)
    }

    /// Encode bytes that may not be UTF-8: invalid sequences become U+FFFD,
    /// the same replacement Python's `errors="replace"` makes.
    pub fn encode_lossy(&self, bytes: &[u8]) -> Result<Vec<u32>> {
        self.encode(&String::from_utf8_lossy(bytes))
    }

    fn encode_plain(
        &self,
        text: &str,
        out: &mut Vec<u32>,
        ids: &mut Vec<u32>,
        scratch: &mut Scratch,
    ) -> Result<()> {
        self.pre.split(text, |word| {
            ids.clear();
            ids.extend(word.bytes().map(|b| self.byte_ids[usize::from(b)]));
            self.merges.merge_into(ids, out, scratch);
        })
    }

    /// The bytes of `ids` joined together. With `skip_special`, control and
    /// user-defined tokens are dropped.
    pub fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for &id in ids {
            let b = self.token_bytes(id).ok_or(Error::UnknownId(id))?;
            if skip_special && self.is_special(id) {
                continue;
            }
            out.extend_from_slice(b);
        }
        Ok(out)
    }

    /// Like [`Tokenizer::decode_bytes`], with invalid UTF-8 replaced by U+FFFD.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(ids, skip_special)?).into_owned())
    }

    /// The lowest id of a token that stands for exactly `token` (a linear
    /// scan: for tests and tools, not the hot path).
    pub fn find_token(&self, token: &[u8]) -> Option<u32> {
        (0..self.vocab_size() as u32).find(|&id| self.token_bytes(id) == Some(token))
    }
}
