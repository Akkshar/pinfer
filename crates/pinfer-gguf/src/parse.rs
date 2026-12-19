//! The GGUF v3 parser. It works on a byte slice and never panics: every read
//! is bounds-checked and every size is checked arithmetic.

use std::collections::HashMap;

use crate::error::{Error, Result};
use crate::types::{GgmlType, ValueType};
use crate::value::{Array, MetaEntry, Metadata, Value};

/// `GGUF` read as a little-endian `u32`.
pub const MAGIC: [u8; 4] = *b"GGUF";
/// The only supported container version.
pub const VERSION: u32 = 3;
/// Default tensor data alignment (`general.alignment` overrides it).
pub const DEFAULT_ALIGNMENT: u64 = 32;
/// Deepest array-of-arrays nesting accepted.
pub const MAX_ARRAY_DEPTH: usize = 4;
/// ggml's `GGML_MAX_DIMS`.
pub const MAX_DIMS: usize = 4;

/// Smallest possible metadata entry: key length (8) + type (4) + one byte.
const MIN_KV_BYTES: u64 = 13;
/// Smallest possible tensor record: name length (8) + n_dims (4) + one dim
/// (8) + type (4) + offset (8).
const MIN_TENSOR_BYTES: u64 = 32;
/// Smallest nested array: element type (4) + length (8).
const MIN_ARRAY_BYTES: u64 = 12;
/// Smallest string: its length (8).
const MIN_STRING_BYTES: u64 = 8;

/// A tensor table entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions in ggml order: `dims[0]` is the contiguous (row) axis.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Offset of the data from the start of the tensor data section.
    pub offset: u64,
    /// Number of elements (product of `dims`).
    pub n_elements: u64,
    /// Size of the data in bytes.
    pub n_bytes: u64,
    /// File offset of this table entry (the start of its name), as `gguf-py`
    /// reports it in `tensor.field.offset`.
    pub info_offset: u64,
}

/// A parsed GGUF file: header, metadata and the tensor table. It holds no
/// tensor data; slice that from the file bytes with [`Gguf::tensor_data`].
#[derive(Clone, Debug)]
pub struct Gguf {
    pub version: u32,
    pub metadata: Metadata,
    pub tensors: Vec<TensorInfo>,
    /// Alignment of the data section and of every tensor offset.
    pub alignment: u64,
    /// Absolute file offset of the tensor data section.
    pub data_offset: u64,
    /// Length of the file that was parsed.
    pub file_len: u64,
    by_name: HashMap<String, usize>,
}

impl Gguf {
    /// Parse the header, metadata and tensor table of `bytes`, and check that
    /// every tensor lies inside the file.
    pub fn parse(bytes: &[u8]) -> Result<Gguf> {
        let mut r = Reader::new(bytes);

        let magic = r.take_array::<4>()?;
        if magic != MAGIC {
            return Err(Error::BadMagic(magic));
        }
        let version = r.u32()?;
        if version != VERSION {
            return Err(Error::UnsupportedVersion(version));
        }
        let tensor_count = r.u64()?;
        let kv_count = r.u64()?;
        r.check_count("tensor", tensor_count, MIN_TENSOR_BYTES)?;
        r.check_count("metadata", kv_count, MIN_KV_BYTES)?;

        let mut metadata = Metadata::new();
        for _ in 0..kv_count {
            let offset = r.pos_u64();
            let key = r.string()?;
            let ty = r.value_type()?;
            let value = read_value(&mut r, ty, 0)?;
            if !metadata.insert(MetaEntry {
                key: key.clone(),
                value,
                offset,
            }) {
                return Err(Error::DuplicateKey(key));
            }
        }

        let alignment = match metadata.get("general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some(v) => {
                let a = v
                    .as_u64()
                    .ok_or_else(|| Error::BadAlignment("not an unsigned integer".into()))?;
                if a == 0 || !a.is_power_of_two() {
                    return Err(Error::BadAlignment(format!("{a} is not a power of two")));
                }
                a
            }
        };

        let mut tensors = Vec::new();
        let mut by_name = HashMap::new();
        for _ in 0..tensor_count {
            let t = read_tensor_info(&mut r)?;
            if by_name.insert(t.name.clone(), tensors.len()).is_some() {
                return Err(Error::DuplicateTensor(t.name));
            }
            tensors.push(t);
        }

        let file_len = bytes.len() as u64;
        let data_offset = align_up(r.pos_u64(), alignment)
            .filter(|&d| d <= file_len)
            .ok_or(Error::DataOutOfBounds {
                data_offset: r.pos_u64(),
                file_len,
            })?;
        let data_len = file_len - data_offset;
        for t in &tensors {
            if !t.offset.is_multiple_of(alignment) {
                return Err(bad(t, "offset is not a multiple of the alignment"));
            }
            match t.offset.checked_add(t.n_bytes) {
                Some(end) if end <= data_len => {}
                _ => return Err(bad(t, "data extends past the end of the file")),
            }
        }

        Ok(Gguf {
            version,
            metadata,
            tensors,
            alignment,
            data_offset,
            file_len,
            by_name,
        })
    }

    /// Look a tensor up by name.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }

    /// The bytes of tensor `t` within `bytes`, which must be the buffer this
    /// index was parsed from.
    pub fn tensor_data<'a>(&self, bytes: &'a [u8], t: &TensorInfo) -> Result<&'a [u8]> {
        if bytes.len() as u64 != self.file_len {
            return Err(Error::WrongBuffer {
                expected: self.file_len,
                got: bytes.len() as u64,
            });
        }
        let out_of_bounds = || bad(t, "data extends past the end of the file");
        let start = self
            .data_offset
            .checked_add(t.offset)
            .ok_or_else(out_of_bounds)?;
        let end = start.checked_add(t.n_bytes).ok_or_else(out_of_bounds)?;
        let (start, end) = (usize::try_from(start), usize::try_from(end));
        match (start, end) {
            (Ok(s), Ok(e)) => bytes.get(s..e).ok_or_else(out_of_bounds),
            _ => Err(out_of_bounds()),
        }
    }
}

fn bad(t: &TensorInfo, reason: &'static str) -> Error {
    Error::BadTensor {
        tensor: t.name.clone(),
        reason,
    }
}

/// `x` rounded up to a multiple of `a` (a power of two); `None` on overflow.
pub(crate) fn align_up(x: u64, a: u64) -> Option<u64> {
    debug_assert!(a.is_power_of_two());
    x.checked_add(a - 1).map(|v| v & !(a - 1))
}

fn read_tensor_info(r: &mut Reader<'_>) -> Result<TensorInfo> {
    let info_offset = r.pos_u64();
    let name = r.string()?;
    let n_dims = r.u32()?;
    let tensor_err = |reason| Error::BadTensor {
        tensor: name.clone(),
        reason,
    };
    if n_dims == 0 || n_dims as usize > MAX_DIMS {
        return Err(tensor_err("number of dimensions is not in 1..=4"));
    }
    let mut dims = Vec::with_capacity(n_dims as usize);
    for _ in 0..n_dims {
        dims.push(r.u64()?);
    }
    let type_id = r.u32()?;
    let offset = r.u64()?;
    let ty = GgmlType::from_u32(type_id).ok_or_else(|| Error::UnknownTensorType {
        tensor: name.clone(),
        id: type_id,
    })?;

    let mut n_elements: u64 = 1;
    for &d in &dims {
        if d == 0 {
            return Err(tensor_err("a dimension is zero"));
        }
        n_elements = n_elements
            .checked_mul(d)
            .ok_or_else(|| tensor_err("element count overflows"))?;
    }
    if !dims[0].is_multiple_of(ty.block_size()) {
        return Err(tensor_err(
            "first dimension is not a multiple of the block size",
        ));
    }
    let n_bytes = ty
        .row_bytes(n_elements)
        .ok_or_else(|| tensor_err("byte size overflows"))?;
    Ok(TensorInfo {
        name,
        dims,
        ty,
        offset,
        n_elements,
        n_bytes,
        info_offset,
    })
}

fn read_value(r: &mut Reader<'_>, ty: ValueType, depth: usize) -> Result<Value> {
    Ok(match ty {
        ValueType::U8 => Value::U8(r.u8()?),
        ValueType::I8 => Value::I8(r.u8()? as i8),
        ValueType::U16 => Value::U16(r.u16()?),
        ValueType::I16 => Value::I16(r.u16()? as i16),
        ValueType::U32 => Value::U32(r.u32()?),
        ValueType::I32 => Value::I32(r.u32()? as i32),
        ValueType::F32 => Value::F32(f32::from_bits(r.u32()?)),
        ValueType::Bool => Value::Bool(r.bool()?),
        ValueType::Str => Value::Str(r.string()?),
        ValueType::U64 => Value::U64(r.u64()?),
        ValueType::I64 => Value::I64(r.u64()? as i64),
        ValueType::F64 => Value::F64(f64::from_bits(r.u64()?)),
        ValueType::Array => Value::Array(read_array(r, depth)?),
    })
}

fn read_array(r: &mut Reader<'_>, depth: usize) -> Result<Array> {
    if depth >= MAX_ARRAY_DEPTH {
        return Err(Error::ArrayTooDeep);
    }
    let elem = r.value_type()?;
    let len = r.u64()?;

    // Fixed-size elements: take the whole run in one bounds-checked read.
    macro_rules! scalars {
        ($variant:ident, $ty:ty) => {{
            const N: usize = std::mem::size_of::<$ty>();
            let raw = r.take_run("array", len, N as u64)?;
            Array::$variant(
                raw.chunks_exact(N)
                    .map(|c| <$ty>::from_le_bytes(c.try_into().unwrap_or([0; N])))
                    .collect(),
            )
        }};
    }
    Ok(match elem {
        ValueType::U8 => Array::U8(r.take_run("array", len, 1)?.to_vec()),
        ValueType::I8 => Array::I8(
            r.take_run("array", len, 1)?
                .iter()
                .map(|&b| b as i8)
                .collect(),
        ),
        ValueType::U16 => scalars!(U16, u16),
        ValueType::I16 => scalars!(I16, i16),
        ValueType::U32 => scalars!(U32, u32),
        ValueType::I32 => scalars!(I32, i32),
        ValueType::F32 => scalars!(F32, f32),
        ValueType::U64 => scalars!(U64, u64),
        ValueType::I64 => scalars!(I64, i64),
        ValueType::F64 => scalars!(F64, f64),
        ValueType::Bool => {
            let raw = r.take_run("array", len, 1)?;
            let mut out = Vec::with_capacity(raw.len());
            for &b in raw {
                out.push(match b {
                    0 => false,
                    1 => true,
                    other => return Err(Error::BadBool(other)),
                });
            }
            Array::Bool(out)
        }
        ValueType::Str => {
            r.check_count("array", len, MIN_STRING_BYTES)?;
            let mut out = Vec::new();
            for _ in 0..len {
                out.push(r.string()?);
            }
            Array::Str(out)
        }
        ValueType::Array => {
            r.check_count("array", len, MIN_ARRAY_BYTES)?;
            let mut out = Vec::new();
            for _ in 0..len {
                out.push(read_array(r, depth + 1)?);
            }
            Array::Array(out)
        }
    })
}

/// A cursor over the file bytes. All reads are bounds-checked.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Reader<'a> {
        Reader { buf, pos: 0 }
    }

    fn pos_u64(&self) -> u64 {
        self.pos as u64
    }

    fn remaining(&self) -> u64 {
        (self.buf.len() - self.pos) as u64
    }

    fn truncated(&self, needed: u64) -> Error {
        Error::Truncated {
            offset: self.pos_u64(),
            needed,
        }
    }

    /// Take `n` bytes.
    fn take(&mut self, n: u64) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(self.truncated(n));
        }
        // n <= remaining <= buf.len(), so it fits usize and the range is valid.
        let n = n as usize;
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn take_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let s = self.take(N as u64)?;
        let mut out = [0u8; N];
        out.copy_from_slice(s);
        Ok(out)
    }

    /// Take `count` elements of `elem_size` bytes, rejecting counts the file
    /// cannot hold before any allocation happens.
    fn take_run(&mut self, what: &'static str, count: u64, elem_size: u64) -> Result<&'a [u8]> {
        self.check_count(what, count, elem_size)?;
        self.take(count * elem_size)
    }

    /// Fail if `count` items of at least `min_each` bytes cannot fit in what
    /// remains of the file.
    fn check_count(&self, what: &'static str, count: u64, min_each: u64) -> Result<()> {
        if count > self.remaining() / min_each {
            return Err(Error::CountTooLarge { what, count });
        }
        Ok(())
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take_array::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take_array()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take_array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take_array()?))
    }

    fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(Error::BadBool(other)),
        }
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        let at = self.pos_u64();
        let raw = self.take(len)?;
        match std::str::from_utf8(raw) {
            Ok(s) => Ok(s.to_owned()),
            Err(_) => Err(Error::InvalidUtf8 { offset: at }),
        }
    }

    fn value_type(&mut self) -> Result<ValueType> {
        let t = self.u32()?;
        ValueType::from_u32(t).ok_or(Error::BadValueType(t))
    }
}
