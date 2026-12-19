//! A small GGUF v3 writer: builds fixtures for tests, fuzz seeds and the CLI
//! tests. The parser never depends on it.

use crate::parse::{DEFAULT_ALIGNMENT, MAGIC, VERSION, align_up};
use crate::types::GgmlType;
use crate::value::{Array, Value};

struct PendingTensor {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
    data: Vec<u8>,
}

/// Builds the bytes of a GGUF file.
pub struct GgufBuilder {
    alignment: u64,
    write_alignment_key: bool,
    kvs: Vec<(String, Value)>,
    tensors: Vec<PendingTensor>,
}

impl Default for GgufBuilder {
    fn default() -> Self {
        GgufBuilder::new()
    }
}

impl GgufBuilder {
    pub fn new() -> GgufBuilder {
        GgufBuilder {
            alignment: DEFAULT_ALIGNMENT,
            write_alignment_key: false,
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    /// Use a non-default alignment (also written as `general.alignment`).
    pub fn alignment(mut self, a: u64) -> Self {
        self.alignment = a;
        self.write_alignment_key = true;
        self
    }

    /// Add a metadata entry.
    pub fn kv(mut self, key: &str, value: Value) -> Self {
        self.kvs.push((key.to_owned(), value));
        self
    }

    /// Add a tensor; `data` is its raw bytes (its length is not checked, so
    /// tests can build inconsistent files on purpose).
    pub fn tensor(mut self, name: &str, dims: &[u64], ty: GgmlType, data: Vec<u8>) -> Self {
        self.tensors.push(PendingTensor {
            name: name.to_owned(),
            dims: dims.to_vec(),
            ty,
            data,
        });
        self
    }

    /// Serialise.
    pub fn build(&self) -> Vec<u8> {
        let mut kvs = self.kvs.clone();
        if self.write_alignment_key {
            kvs.push((
                "general.alignment".into(),
                Value::U32(self.alignment as u32),
            ));
        }
        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in &kvs {
            put_str(&mut out, k);
            out.extend_from_slice(&(v.value_type() as u32).to_le_bytes());
            put_value(&mut out, v);
        }
        let mut offset = 0u64;
        let mut offsets = Vec::new();
        for t in &self.tensors {
            put_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(t.ty as u32).to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offsets.push(offset);
            offset = align_up(offset + t.data.len() as u64, self.alignment).unwrap_or(offset);
        }
        pad_to(&mut out, self.alignment);
        let base = out.len();
        for (t, off) in self.tensors.iter().zip(offsets) {
            out.resize(base + off as usize, 0);
            out.extend_from_slice(&t.data);
        }
        // Pad the last tensor like the C writer does.
        pad_to(&mut out, self.alignment);
        out
    }
}

fn pad_to(out: &mut Vec<u8>, alignment: u64) {
    let target = align_up(out.len() as u64, alignment).unwrap_or(out.len() as u64);
    out.resize(target as usize, 0);
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn put_value(out: &mut Vec<u8>, v: &Value) {
    match v {
        Value::U8(x) => out.push(*x),
        Value::I8(x) => out.push(*x as u8),
        Value::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::Bool(x) => out.push(*x as u8),
        Value::Str(s) => put_str(out, s),
        Value::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::Array(a) => put_array(out, a),
    }
}

fn put_array(out: &mut Vec<u8>, a: &Array) {
    out.extend_from_slice(&(a.elem_type() as u32).to_le_bytes());
    out.extend_from_slice(&(a.len() as u64).to_le_bytes());
    macro_rules! scalars {
        ($v:expr) => {
            for x in $v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        };
    }
    match a {
        Array::U8(v) => out.extend_from_slice(v),
        Array::I8(v) => out.extend(v.iter().map(|x| *x as u8)),
        Array::U16(v) => scalars!(v),
        Array::I16(v) => scalars!(v),
        Array::U32(v) => scalars!(v),
        Array::I32(v) => scalars!(v),
        Array::F32(v) => scalars!(v),
        Array::U64(v) => scalars!(v),
        Array::I64(v) => scalars!(v),
        Array::F64(v) => scalars!(v),
        Array::Bool(v) => out.extend(v.iter().map(|x| *x as u8)),
        Array::Str(v) => {
            for s in v {
                put_str(out, s);
            }
        }
        Array::Array(v) => {
            for inner in v {
                put_array(out, inner);
            }
        }
    }
}
