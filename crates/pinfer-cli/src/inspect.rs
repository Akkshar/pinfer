//! `pinfer inspect`: dump a GGUF file's header, metadata and tensor table.
//!
//! `--json` writes the same document as `gguf-dump --json` from the `gguf`
//! Python package (`--json-array` is `--arrays` here), so the two can be
//! diffed with `harness/inspect_diff.py`. Non-finite floats are written as
//! `null` (Python writes `NaN`/`Infinity`).

use std::io::{self, Write};
use std::path::Path;

use pinfer_gguf::{Array, GgufFile, Value};
use serde_json::{Map, Number, Value as Json, json};

/// How much to print.
pub struct Options {
    pub json: bool,
    pub arrays: bool,
    pub no_tensors: bool,
}

pub fn run(path: &Path, opts: &Options) -> Result<(), Box<dyn std::error::Error>> {
    let file = GgufFile::open(path)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    if opts.json {
        let doc = json_document(path, &file, opts);
        serde_json::to_writer(&mut out, &doc)?;
        writeln!(out)?;
    } else {
        text_document(&mut out, path, &file, opts)?;
    }
    out.flush()?;
    Ok(())
}

fn float(v: f64) -> Json {
    Number::from_f64(v).map_or(Json::Null, Json::Number)
}

fn value_json(v: &Value) -> Json {
    match v {
        Value::U8(x) => json!(x),
        Value::I8(x) => json!(x),
        Value::U16(x) => json!(x),
        Value::I16(x) => json!(x),
        Value::U32(x) => json!(x),
        Value::I32(x) => json!(x),
        Value::U64(x) => json!(x),
        Value::I64(x) => json!(x),
        Value::F32(x) => float(*x as f64),
        Value::F64(x) => float(*x),
        Value::Bool(x) => json!(x),
        Value::Str(s) => json!(s),
        Value::Array(a) => array_json(a),
    }
}

fn array_json(a: &Array) -> Json {
    fn list<T>(v: &[T], f: impl Fn(&T) -> Json) -> Json {
        Json::Array(v.iter().map(f).collect())
    }
    match a {
        Array::U8(v) => list(v, |x| json!(x)),
        Array::I8(v) => list(v, |x| json!(x)),
        Array::U16(v) => list(v, |x| json!(x)),
        Array::I16(v) => list(v, |x| json!(x)),
        Array::U32(v) => list(v, |x| json!(x)),
        Array::I32(v) => list(v, |x| json!(x)),
        Array::U64(v) => list(v, |x| json!(x)),
        Array::I64(v) => list(v, |x| json!(x)),
        Array::F32(v) => list(v, |x| float(*x as f64)),
        Array::F64(v) => list(v, |x| float(*x)),
        Array::Bool(v) => list(v, |x| json!(x)),
        Array::Str(v) => list(v, |x| json!(x)),
        Array::Array(v) => list(v, array_json),
    }
}

/// `gguf-py`'s `field.types[1:]` for an array: the element type, then the
/// element's own chain for the first element of a nested array. An empty
/// array has none (gguf-py only learns types from elements).
fn array_types(a: &Array) -> Vec<&'static str> {
    if a.is_empty() {
        return Vec::new();
    }
    let mut types = vec![a.elem_type().name()];
    if let Array::Array(v) = a {
        types.extend(array_types(&v[0]));
    }
    types
}

fn json_document(path: &Path, file: &GgufFile, opts: &Options) -> Json {
    let mut metadata = Map::new();
    // gguf-py lists three synthetic header fields first.
    let header = [
        ("GGUF.version", "UINT32", 4u64, json!(file.version)),
        ("GGUF.tensor_count", "UINT64", 8, json!(file.tensors.len())),
        ("GGUF.kv_count", "UINT64", 16, json!(file.metadata.len())),
    ];
    for (i, (key, ty, offset, value)) in header.into_iter().enumerate() {
        metadata.insert(
            key.to_owned(),
            json!({"index": i, "type": ty, "offset": offset, "value": value}),
        );
    }
    for (i, e) in file.metadata.iter().enumerate() {
        let mut m = Map::new();
        m.insert("index".into(), json!(i + header_len()));
        m.insert("type".into(), json!(e.value.value_type().name()));
        m.insert("offset".into(), json!(e.offset));
        if let Value::Array(a) = &e.value {
            m.insert("array_types".into(), json!(array_types(a)));
            if opts.arrays {
                m.insert("value".into(), array_json(a));
            }
        } else {
            m.insert("value".into(), value_json(&e.value));
        }
        metadata.insert(e.key.clone(), Json::Object(m));
    }
    let mut tensors = Map::new();
    if !opts.no_tensors {
        for (i, t) in file.tensors.iter().enumerate() {
            tensors.insert(
                t.name.clone(),
                json!({
                    "index": i,
                    "shape": t.dims,
                    "type": t.ty.name(),
                    "offset": t.info_offset,
                }),
            );
        }
    }
    json!({
        "filename": path.display().to_string(),
        "endian": "LITTLE",
        "metadata": metadata,
        "tensors": tensors,
    })
}

fn header_len() -> usize {
    3
}

fn text_document(
    out: &mut impl Write,
    path: &Path,
    file: &GgufFile,
    opts: &Options,
) -> io::Result<()> {
    writeln!(out, "* File: {}", path.display())?;
    writeln!(
        out,
        "* GGUF v{}, little-endian, alignment {}, tensor data at byte {} of {}",
        file.version, file.alignment, file.data_offset, file.file_len
    )?;
    writeln!(out)?;
    writeln!(out, "* {} metadata key/value pair(s)", file.metadata.len())?;
    for (i, e) in file.metadata.iter().enumerate() {
        let ty = e.value.value_type();
        let (count, shown) = match &e.value {
            Value::Array(a) => (a.len(), array_text(a, opts.arrays)),
            v => (1, scalar_text(v)),
        };
        let ty = match &e.value {
            Value::Array(a) => format!("ARRAY[{}]", array_types(a).join(",")),
            _ => ty.name().to_owned(),
        };
        writeln!(
            out,
            "{:5}: {ty:<14} | {count:8} | {} = {shown}",
            i + 1,
            e.key
        )?;
    }
    if !opts.no_tensors {
        writeln!(out)?;
        writeln!(out, "* {} tensor(s)", file.tensors.len())?;
        for (i, t) in file.tensors.iter().enumerate() {
            let mut dims = t.dims.clone();
            dims.resize(4, 1);
            writeln!(
                out,
                "{:5}: {:11} | {:>6}, {:>6}, {:>6}, {:>6} | {:<7} | {}",
                i + 1,
                t.n_elements,
                dims[0],
                dims[1],
                dims[2],
                dims[3],
                t.ty.name(),
                t.name
            )?;
        }
    }
    Ok(())
}

fn scalar_text(v: &Value) -> String {
    match v {
        Value::Str(s) => format!("{s:?}"),
        Value::U8(x) => x.to_string(),
        Value::I8(x) => x.to_string(),
        Value::U16(x) => x.to_string(),
        Value::I16(x) => x.to_string(),
        Value::U32(x) => x.to_string(),
        Value::I32(x) => x.to_string(),
        Value::U64(x) => x.to_string(),
        Value::I64(x) => x.to_string(),
        Value::F32(x) => x.to_string(),
        Value::F64(x) => x.to_string(),
        Value::Bool(x) => x.to_string(),
        Value::Array(a) => array_text(a, false),
    }
}

fn array_text(a: &Array, all: bool) -> String {
    const SHOWN: usize = 6;
    let limit = if all { usize::MAX } else { SHOWN };
    let items = match array_json(a) {
        Json::Array(v) => v,
        _ => Vec::new(),
    };
    let mut parts: Vec<String> = items.iter().take(limit).map(Json::to_string).collect();
    if items.len() > limit {
        parts.push("...".into());
    }
    format!("[{}]", parts.join(", "))
}
