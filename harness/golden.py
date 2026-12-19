"""Golden-file layout shared by `reference.py` (Hugging Face), `pinfer dump`
and `compare.py` (PLAN.md §4.6).

One directory per run, one sub-directory per prompt:

    <dir>/manifest.json            provenance (reference.py) or dump.json (pinfer dump)
    <dir>/prompts.json             the resolved prompts (reference.py only)
    <dir>/<id>/ids.npy             int32  [T]            prompt tokens
    <dir>/<id>/logits.npy          float32 [T, vocab]    logits at every position
    <dir>/<id>/hidden.npy          float32 [L+2, T, d]   0 = embedding, 1..L = layer
                                                         outputs, L+1 = final RMSNorm
    <dir>/<id>/greedy_ids.npy      int32  [N]            greedy continuation
    <dir>/<id>/greedy_top_ids.npy  int32  [N, k]        best k candidates per step
    <dir>/<id>/greedy_top_logits.npy float32 [N, k]      and their logits

The `.npy` files are never committed (.gitignore); they are cached by sha256.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS_TOML = ROOT / "models" / "MODELS.toml"

FILES = (
    "ids.npy",
    "logits.npy",
    "hidden.npy",
    "greedy_ids.npy",
    "greedy_top_ids.npy",
    "greedy_top_logits.npy",
)

# PLAN.md §4.6.
NMSE_LIMIT = 1e-6


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_models_toml() -> dict:
    with open(MODELS_TOML, "rb") as f:
        return tomllib.load(f)


def nmse(ref: np.ndarray, got: np.ndarray, axis=-1) -> np.ndarray:
    """sum((got - ref)^2) / sum(ref^2) along `axis`, in float64."""
    r = ref.astype(np.float64)
    g = got.astype(np.float64)
    num = ((g - r) ** 2).sum(axis=axis)
    den = (r**2).sum(axis=axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.where(num > 0, np.inf, 0.0))


@dataclass
class Prompt:
    id: str
    ids: np.ndarray  # int32 [T]
    logits: np.ndarray | None = None
    hidden: np.ndarray | None = None
    greedy_ids: np.ndarray | None = None
    greedy_top_ids: np.ndarray | None = None
    greedy_top_logits: np.ndarray | None = None


def write_prompt(directory: Path, p: Prompt) -> None:
    d = directory / p.id
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "ids.npy", p.ids.astype(np.int32))
    np.save(d / "logits.npy", np.ascontiguousarray(p.logits, dtype=np.float32))
    np.save(d / "hidden.npy", np.ascontiguousarray(p.hidden, dtype=np.float32))
    if p.greedy_ids is not None:
        np.save(d / "greedy_ids.npy", p.greedy_ids.astype(np.int32))
        np.save(d / "greedy_top_ids.npy", p.greedy_top_ids.astype(np.int32))
        np.save(d / "greedy_top_logits.npy", np.ascontiguousarray(p.greedy_top_logits, dtype=np.float32))


def read_prompt(directory: Path, pid: str) -> Prompt:
    d = directory / pid

    def load(name: str):
        f = d / name
        return np.load(f) if f.exists() else None

    return Prompt(
        id=pid,
        ids=np.load(d / "ids.npy"),
        logits=load("logits.npy"),
        hidden=load("hidden.npy"),
        greedy_ids=load("greedy_ids.npy"),
        greedy_top_ids=load("greedy_top_ids.npy"),
        greedy_top_logits=load("greedy_top_logits.npy"),
    )


def prompt_ids(directory: Path) -> list[str]:
    """Prompt ids present in a golden directory, in prompts.json order if it exists."""
    pj = directory / "prompts.json"
    if pj.exists():
        listed = [p["id"] for p in json.loads(pj.read_text())["prompts"]]
        return [i for i in listed if (directory / i / "ids.npy").exists()]
    return sorted(p.name for p in directory.iterdir() if (p / "ids.npy").exists())


def file_hashes(directory: Path, ids: list[str]) -> dict[str, str]:
    out = {}
    for pid in ids:
        for name in FILES:
            f = directory / pid / name
            if f.exists():
                out[f"{pid}/{name}"] = sha256_file(f)
    return out
