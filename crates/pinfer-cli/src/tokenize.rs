//! `pinfer tokenize`: encode text with the tokenizer stored in a GGUF.
//!
//! Three input modes:
//!
//! * `pinfer tokenize MODEL "some text"` prints the ids on one line;
//! * `--hex-lines FILE` (`-` is stdin) reads one hex-encoded byte string per
//!   line and prints the ids of each on a line of its own. Hex keeps every
//!   byte intact, including invalid UTF-8, newlines and empty strings, and is
//!   what `harness/tokcheck.py` uses;
//! * `--decode` turns that around: each input line holds space-separated ids
//!   and each output line is the hex of the bytes they decode to.

use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use pinfer_gguf::GgufFile;
use pinfer_tok::Tokenizer;

pub struct Options {
    pub text: Option<String>,
    pub hex_lines: Option<PathBuf>,
    pub no_special: bool,
    pub decode: bool,
}

type BoxError = Box<dyn std::error::Error>;

pub fn run(model: &Path, opts: &Options) -> Result<(), BoxError> {
    let file = GgufFile::open(model)?;
    let tok = Tokenizer::from_gguf(&file)?;
    let mut out = BufWriter::new(io::stdout().lock());
    match (&opts.text, &opts.hex_lines) {
        (Some(text), None) => {
            let ids = tok.encode_with(text, !opts.no_special)?;
            write_ids(&mut out, &ids)?;
        }
        (None, Some(path)) => {
            let input: Box<dyn BufRead> = if path.as_os_str() == "-" {
                Box::new(BufReader::new(io::stdin().lock()))
            } else {
                Box::new(BufReader::new(File::open(path)?))
            };
            for (n, line) in input.lines().enumerate() {
                let line = line?;
                let line = line.trim();
                if opts.decode {
                    let ids = parse_ids(line).map_err(|e| format!("line {}: {e}", n + 1))?;
                    let bytes = tok.decode_bytes(&ids, false)?;
                    writeln!(out, "{}", to_hex(&bytes))?;
                } else {
                    let bytes = from_hex(line).map_err(|e| format!("line {}: {e}", n + 1))?;
                    let text = String::from_utf8_lossy(&bytes);
                    let ids = tok.encode_with(&text, !opts.no_special)?;
                    write_ids(&mut out, &ids)?;
                }
            }
        }
        _ => return Err("give either TEXT or --hex-lines FILE".into()),
    }
    out.flush()?;
    Ok(())
}

fn write_ids(out: &mut impl Write, ids: &[u32]) -> io::Result<()> {
    let mut first = true;
    for id in ids {
        if !first {
            out.write_all(b" ")?;
        }
        first = false;
        write!(out, "{id}")?;
    }
    out.write_all(b"\n")
}

fn parse_ids(line: &str) -> Result<Vec<u32>, String> {
    line.split_ascii_whitespace()
        .map(|t| t.parse::<u32>().map_err(|_| format!("bad token id {t:?}")))
        .collect()
}

fn to_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(char::from(DIGITS[usize::from(b >> 4)]));
        s.push(char::from(DIGITS[usize::from(b & 15)]));
    }
    s
}

fn from_hex(s: &str) -> Result<Vec<u8>, String> {
    let (pairs, rest) = s.as_bytes().as_chunks::<2>();
    if !rest.is_empty() {
        return Err("odd number of hex digits".into());
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        _ => Err(format!("bad hex digit {:?}", char::from(c))),
    };
    pairs
        .iter()
        .map(|&[a, b]| Ok(nibble(a)? << 4 | nibble(b)?))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trip() {
        assert_eq!(from_hex("").unwrap(), b"");
        assert_eq!(from_hex("00ff7A").unwrap(), [0, 255, 0x7a]);
        assert_eq!(to_hex(&[0, 255, 0x7a]), "00ff7a");
        assert!(from_hex("abc").is_err());
        assert!(from_hex("zz").is_err());
    }

    #[test]
    fn id_lines() {
        assert_eq!(parse_ids("").unwrap(), Vec::<u32>::new());
        assert_eq!(parse_ids(" 1  22 3 ").unwrap(), [1, 22, 3]);
        assert!(parse_ids("1 x").is_err());
        assert!(parse_ids("-1").is_err());
    }
}
