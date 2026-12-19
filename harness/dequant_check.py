"""Bit-exact check of pinfer's dequantisation against the `gguf` package.

For each model this script

  1. dumps the reference f32 values of every tensor, computed by
     `gguf.quants.dequantize`, to `<index>__<tensor name>.npy`;
  2. runs `cargo test -p pinfer-gguf --test reference`, which dequantises the
     same tensors with pinfer-gguf and compares every element by bit pattern;
  3. deletes the dumps (they are as large as the f32 model) unless --keep.

    python harness/dequant_check.py MODEL.gguf [MODEL2.gguf ...]
    python harness/dequant_check.py --synthetic        # CI: needs no model files

Exit status is 0 only if every tensor of every model is bit-identical.  The
`.npy` dumps never go in git (.gitignore covers *.npy).
"""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import gguf
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Reference values are produced in slices of whole rows so the largest tensors
# (the 151936-row embedding) need a few hundred MB, not several GB.
CHUNK_ELEMENTS = 16 * 1024 * 1024


def dump_references(model: Path, out: Path) -> dict[str, int]:
    """Write one .npy per tensor; return {storage type name: tensor count}."""
    reader = gguf.GGUFReader(str(model), "r")
    counts: dict[str, int] = {}
    for index, t in enumerate(reader.tensors):
        # numpy shape is the ggml dims reversed (row-major, last axis contiguous).
        np_shape = tuple(int(d) for d in reversed(t.shape.tolist()))
        path = out / f"{index:04d}__{t.name}.npy"
        dst = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=np_shape)
        src = t.data
        last = np_shape[-1]
        rows = int(np.prod(np_shape[:-1], dtype=np.int64)) if len(np_shape) > 1 else 1
        src2 = src.reshape(rows, -1)
        dst2 = dst.reshape(rows, last)
        step = max(1, CHUNK_ELEMENTS // last)
        for r in range(0, rows, step):
            piece = gguf.quants.dequantize(src2[r : r + step], t.tensor_type)
            assert piece.dtype == np.float32, (t.name, piece.dtype)
            dst2[r : r + step] = piece.reshape(-1, last)
        dst.flush()
        del dst, dst2, src, src2
        counts[t.tensor_type.name] = counts.get(t.tensor_type.name, 0) + 1
    return counts


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def run_rust(model: Path, refs: Path) -> tuple[int, str]:
    env = dict(os.environ, PINFER_REF_GGUF=str(model), PINFER_REF_DIR=str(refs))
    # Release for real models (hundreds of millions of elements); debug is quicker to build for the fixture.
    profile = ["--release"] if model.stat().st_size > 50_000_000 else []
    cmd = ["cargo", "test", *profile, "--locked", "-p", "pinfer-gguf", "--test", "reference", "--", "--nocapture"]
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def check_model(model: Path, work: Path, keep: bool, log: list[str]) -> bool:
    t0 = time.time()
    refs = work / (model.stem + ".refs")
    shutil.rmtree(refs, ignore_errors=True)
    refs.mkdir(parents=True)
    log.append(f"## {model.name}")
    log.append(f"size: {model.stat().st_size} bytes")
    log.append(f"sha256: {sha256(model)}")
    counts = dump_references(model, refs)
    t1 = time.time()
    log.append(f"reference dump: {sum(counts.values())} tensors {counts} in {t1 - t0:.1f} s")
    code, out = run_rust(model, refs)
    log.append(f"cargo test exit code: {code} ({time.time() - t1:.1f} s)")
    # The test prints a short summary; keep the whole output for the failing case.
    lines = out.splitlines()
    summary = [ln for ln in lines if ln.startswith(("model:", "  ")) and not ln.lstrip().startswith(("Compiling", "Finished", "Running"))]
    log.extend(summary if code == 0 else lines[-60:])
    if not keep:
        shutil.rmtree(refs, ignore_errors=True)
    log.append("")
    return code == 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", type=Path)
    ap.add_argument("--synthetic", action="store_true", help="also check a freshly written synthetic GGUF")
    ap.add_argument("--keep", action="store_true", help="keep the .npy dumps")
    ap.add_argument("--work", type=Path, help="directory for the dumps (default: a temp dir)")
    ap.add_argument("--log", type=Path, help="write the report here as well")
    args = ap.parse_args()

    models = list(args.models)
    if not models and not args.synthetic:
        ap.error("give at least one GGUF file or --synthetic")

    tmp = tempfile.TemporaryDirectory()
    work = args.work or Path(tmp.name)
    work.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        from synth import write_synthetic

        models.append(write_synthetic(work / "synthetic.gguf"))

    log = [
        "# dequant_check: pinfer-gguf dequantisation vs the gguf Python package, compared bit for bit",
        f"# gguf-py {metadata.version('gguf')}, numpy {np.__version__}, "
        f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        "",
    ]
    ok = True
    for m in models:
        try:
            good = check_model(m, work, args.keep, log)
        except Exception as e:  # report and carry on with the next model
            log.append(f"ERROR {m.name}: {e!r}\n")
            good = False
        ok &= good
        print("\n".join(log[-40:]) if not good else f"OK    {m.name}", flush=True)
    log.append("RESULT: " + ("all tensors bit-identical" if ok else "MISMATCH"))
    text = "\n".join(log) + "\n"
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(text, encoding="utf-8")
    print(text if len(models) < 4 else log[-1])
    tmp.cleanup()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    raise SystemExit(main())
