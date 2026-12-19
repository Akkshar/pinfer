//! Minimal NumPy `.npy` (format 1.0) reader and writer for the golden files:
//! little-endian f32, i32 and i64, C order. This is not a general reader; it
//! rejects anything else with a clear error.

use std::fs;
use std::path::Path;

use crate::error::{Error, Result};

const MAGIC: &[u8; 6] = b"\x93NUMPY";

/// The element type and data of an array.
#[derive(Clone, Debug, PartialEq)]
pub enum NpyData {
    F32(Vec<f32>),
    I32(Vec<i32>),
    I64(Vec<i64>),
}

/// A C-ordered array read from or written to a `.npy` file.
#[derive(Clone, Debug, PartialEq)]
pub struct Npy {
    pub shape: Vec<usize>,
    pub data: NpyData,
}

impl Npy {
    /// The data as f32 (error if the array holds another type).
    pub fn into_f32(self) -> Result<Vec<f32>> {
        match self.data {
            NpyData::F32(v) => Ok(v),
            _ => Err(Error::Npy("expected a float32 array".into())),
        }
    }

    /// Integer data widened to i64 (error for floats).
    pub fn into_i64(self) -> Result<Vec<i64>> {
        match self.data {
            NpyData::I32(v) => Ok(v.into_iter().map(i64::from).collect()),
            NpyData::I64(v) => Ok(v),
            NpyData::F32(_) => Err(Error::Npy("expected an integer array".into())),
        }
    }
}

fn header(descr: &str, shape: &[usize]) -> Vec<u8> {
    let dims = match shape {
        [] => "()".to_owned(),
        [n] => format!("({n},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {dims}, }}");
    // Magic (6) + version (2) + length (2) + dict + '\n' is a multiple of 64.
    let total = 10 + dict.len() + 1;
    dict.push_str(&" ".repeat(total.next_multiple_of(64) - total));
    dict.push('\n');
    let mut out = Vec::with_capacity(10 + dict.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[1, 0]);
    out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out
}

fn check_len(shape: &[usize], n: usize) -> Result<()> {
    let expect = shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| Error::Npy("shape overflows".into()))?;
    if expect != n {
        return Err(Error::Npy(format!(
            "shape {shape:?} holds {expect} elements but {n} were given"
        )));
    }
    Ok(())
}

/// Serialise an f32 array.
pub fn encode_f32(shape: &[usize], data: &[f32]) -> Result<Vec<u8>> {
    check_len(shape, data.len())?;
    let mut out = header("<f4", shape);
    out.reserve(data.len() * 4);
    for v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// Serialise an i32 array.
pub fn encode_i32(shape: &[usize], data: &[i32]) -> Result<Vec<u8>> {
    check_len(shape, data.len())?;
    let mut out = header("<i4", shape);
    out.reserve(data.len() * 4);
    for v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// Write an f32 array to `path`.
pub fn write_f32(path: &Path, shape: &[usize], data: &[f32]) -> Result<()> {
    Ok(fs::write(path, encode_f32(shape, data)?)?)
}

/// Write an i32 array to `path`.
pub fn write_i32(path: &Path, shape: &[usize], data: &[i32]) -> Result<()> {
    Ok(fs::write(path, encode_i32(shape, data)?)?)
}

/// Parse the bytes of a `.npy` file.
pub fn decode(bytes: &[u8]) -> Result<Npy> {
    let bad = |why: &str| Error::Npy(why.to_owned());
    if bytes.len() < 10 || &bytes[..6] != MAGIC {
        return Err(bad("not an npy file"));
    }
    let (hlen, hstart): (usize, usize) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(bad("truncated header"));
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12,
            )
        }
        _ => return Err(bad("unsupported npy version")),
    };
    let hend = hstart
        .checked_add(hlen)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| bad("truncated header"))?;
    let head = std::str::from_utf8(&bytes[hstart..hend]).map_err(|_| bad("header is not UTF-8"))?;
    let descr = field(head, "descr")?;
    let descr = descr.trim_matches(|c| c == '\'' || c == '"');
    if field(head, "fortran_order")? != "False" {
        return Err(bad("Fortran-ordered arrays are not supported"));
    }
    let shape = parse_shape(&field(head, "shape")?)?;
    let n = shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| bad("shape overflows"))?;
    let body = &bytes[hend..];
    let (size, make): (usize, fn(&[u8]) -> NpyData) = match descr {
        "<f4" => (4, |b| {
            NpyData::F32(
                b.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
            )
        }),
        "<i4" => (4, |b| {
            NpyData::I32(
                b.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i32::from_le_bytes(*c))
                    .collect(),
            )
        }),
        "<i8" => (8, |b| {
            NpyData::I64(
                b.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| i64::from_le_bytes(*c))
                    .collect(),
            )
        }),
        other => return Err(Error::Npy(format!("unsupported dtype {other:?}"))),
    };
    let want = n.checked_mul(size).ok_or_else(|| bad("shape overflows"))?;
    if body.len() != want {
        return Err(Error::Npy(format!(
            "data is {} bytes, the header promises {want}",
            body.len()
        )));
    }
    Ok(Npy {
        shape,
        data: make(body),
    })
}

/// Read a `.npy` file.
pub fn read(path: &Path) -> Result<Npy> {
    decode(&fs::read(path)?)
}

/// The text after `'key':` up to the next top-level comma.
fn field(head: &str, key: &str) -> Result<String> {
    let pat = format!("'{key}':");
    let at = head
        .find(&pat)
        .ok_or_else(|| Error::Npy(format!("header has no {key:?}")))?;
    let rest = head[at + pat.len()..].trim_start();
    let mut depth = 0i32;
    let mut end = rest.len();
    for (i, c) in rest.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' | '}' if depth == 0 => {
                end = i;
                break;
            }
            _ => {}
        }
    }
    Ok(rest[..end].trim().to_owned())
}

fn parse_shape(s: &str) -> Result<Vec<usize>> {
    let inner = s
        .trim()
        .strip_prefix('(')
        .and_then(|t| t.strip_suffix(')'))
        .ok_or_else(|| Error::Npy(format!("bad shape {s:?}")))?;
    inner
        .split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| {
            t.parse::<usize>()
                .map_err(|_| Error::Npy(format!("bad shape {s:?}")))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_round_trip_and_alignment() {
        let data: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 1.0).collect();
        let bytes = encode_f32(&[3, 4], &data).unwrap();
        assert_eq!((bytes.len() - data.len() * 4) % 64, 0);
        let a = decode(&bytes).unwrap();
        assert_eq!(a.shape, vec![3, 4]);
        assert_eq!(a.data, NpyData::F32(data));
    }

    #[test]
    fn i32_and_one_dim_and_scalar_shapes() {
        let bytes = encode_i32(&[3], &[1, -2, 3]).unwrap();
        assert!(
            std::str::from_utf8(&bytes[10..64])
                .unwrap()
                .contains("(3,)")
        );
        let a = decode(&bytes).unwrap();
        assert_eq!(a.shape, vec![3]);
        assert_eq!(a.into_i64().unwrap(), vec![1, -2, 3]);
        let s = decode(&encode_f32(&[], &[2.5]).unwrap()).unwrap();
        assert_eq!(s.shape, Vec::<usize>::new());
        assert_eq!(s.into_f32().unwrap(), vec![2.5]);
    }

    /// A header exactly as NumPy writes it.
    #[test]
    fn reads_a_numpy_written_header() {
        let mut dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2), }".to_owned();
        let total = 10 + dict.len() + 1;
        dict.push_str(&" ".repeat(total.next_multiple_of(64) - total));
        dict.push('\n');
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        b.extend_from_slice(dict.as_bytes());
        for v in [1f32, 2.0, 3.0, 4.0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(
            decode(&b).unwrap().into_f32().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn rejects_bad_files() {
        assert!(decode(b"nope").is_err());
        let good = encode_f32(&[2], &[1.0, 2.0]).unwrap();
        assert!(decode(&good[..good.len() - 1]).is_err());
        assert!(encode_f32(&[3], &[1.0]).is_err());
        let mut f64_hdr = good.clone();
        let at = f64_hdr.windows(3).position(|w| w == b"<f4").unwrap();
        f64_hdr[at + 2] = b'8';
        assert!(matches!(decode(&f64_hdr), Err(Error::Npy(m)) if m.contains("dtype")));
    }
}
