//! The Qwen2 pre-tokeniser: split text into "words" before BPE.

use fancy_regex::{Regex, RegexBuilder};

use crate::error::{Error, Result};

/// The pattern in Qwen3's `tokenizer.json` (`pre_tokenizer.pretokenizers[0].pattern.Regex`)
/// and llama.cpp's `LLAMA_VOCAB_PRE_TYPE_QWEN2`: contractions, a word with one
/// optional leading non-letter, single digits, punctuation runs, and whitespace
/// (a run followed by a non-space leaves its last character for the next word).
pub const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The look-ahead needs fancy-regex's backtracking engine. This caps its work
/// per match so a hostile input returns an error instead of running for ever.
/// It is far above what any real text needs (a 1 MB whitespace run is well
/// inside it).
const BACKTRACK_LIMIT: usize = 50_000_000;

/// Splits text into pre-tokens.
pub struct PreTokenizer {
    re: Regex,
}

impl PreTokenizer {
    /// The Qwen2 / Qwen3 splitter (`tokenizer.ggml.pre == "qwen2"`).
    pub fn qwen2() -> Result<PreTokenizer> {
        let re = RegexBuilder::new(QWEN2_PATTERN)
            .backtrack_limit(BACKTRACK_LIMIT)
            .build()
            .map_err(|e| Error::Regex(e.to_string()))?;
        Ok(PreTokenizer { re })
    }

    /// Call `f` with each pre-token of `text`, in order. The pieces cover the
    /// whole text: anything the pattern does not match is passed on as its
    /// own piece, as the HF "Isolated" split does.
    pub fn split<'t>(&self, text: &'t str, mut f: impl FnMut(&'t str)) -> Result<()> {
        let mut pos = 0;
        while pos < text.len() {
            let found = self
                .re
                .find_from_pos(text, pos)
                .map_err(|e| Error::Regex(e.to_string()))?;
            let Some(m) = found else {
                f(&text[pos..]);
                return Ok(());
            };
            if m.start() > pos {
                f(&text[pos..m.start()]);
            }
            if m.end() > m.start() {
                f(&text[m.start()..m.end()]);
                pos = m.end();
            } else {
                // An empty match cannot happen with this pattern; step over one
                // character so a future pattern cannot loop.
                let step = text[m.end()..].chars().next().map_or(1, char::len_utf8);
                f(&text[m.end()..m.end() + step]);
                pos = m.end() + step;
            }
        }
        Ok(())
    }

    /// The pre-tokens as a vector (for tests and the harness).
    pub fn pieces<'t>(&self, text: &'t str) -> Result<Vec<&'t str>> {
        let mut v = Vec::new();
        self.split(text, |p| v.push(p))?;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(s: &str) -> Vec<&str> {
        PreTokenizer::qwen2().unwrap().pieces(s).unwrap()
    }

    #[test]
    fn words_and_punctuation() {
        assert_eq!(split("Hello, world!"), ["Hello", ",", " world", "!"]);
        assert_eq!(split("don't"), ["don", "'t"]);
        assert_eq!(split("I'LL go"), ["I", "'LL", " go"]);
        assert_eq!(split("x=1+2"), ["x", "=", "1", "+", "2"]);
    }

    #[test]
    fn digits_are_single() {
        assert_eq!(split("12345"), ["1", "2", "3", "4", "5"]);
        assert_eq!(split("a1"), ["a", "1"]);
        assert_eq!(split("٣٤"), ["٣", "٤"]); // Arabic-Indic digits are \p{N}
    }

    #[test]
    fn leading_non_letter_joins_a_word() {
        assert_eq!(split("(foo)"), ["(foo", ")"]);
        assert_eq!(split("$x"), ["$x"]);
        assert_eq!(split("\nfoo"), ["\n", "foo"]); // \r \n never prefix a word
    }

    #[test]
    fn whitespace_runs() {
        // A run followed by a word keeps its last space for the word.
        assert_eq!(split("a   b"), ["a", "  ", " b"]);
        assert_eq!(split("a   "), ["a", "   "]); // at the end the whole run goes
        assert_eq!(split("a \n b"), ["a", " \n", " b"]);
        assert_eq!(split("a\n\n\nb"), ["a", "\n\n\n", "b"]);
        assert_eq!(split("  "), ["  "]);
        assert_eq!(split("\t\tx"), ["\t", "\tx"]);
    }

    #[test]
    fn punctuation_takes_trailing_newlines() {
        assert_eq!(split("a.\n\nb"), ["a", ".\n\n", "b"]);
        assert_eq!(split("a !!\n"), ["a", " !!\n"]);
    }

    #[test]
    fn pieces_cover_the_text() {
        for s in [
            "",
            "   ",
            "日本語のテキスト 123",
            "🙂🙂 x\u{a0}y",
            "a\u{301}b",
            "\r\n\r\n",
        ] {
            assert_eq!(split(s).concat(), s);
        }
    }

    #[test]
    fn long_whitespace_run_is_fine() {
        let s = " ".repeat(200_000) + "x";
        let p = split(&s);
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].len(), 199_999);
        assert_eq!(p[1], " x");
    }
}
