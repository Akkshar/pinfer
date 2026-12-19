"""M3 checks: the golden harness itself, and the tiny-Qwen3 end-to-end run.

Always run (no model files needed):
  * `compare.py` passes identical goldens and fails each kind of mismatch it
    is meant to catch (a negative control for the thresholds of PLAN.md §4.6);
  * the llama q/k un-permutation in `reference.py` inverts llama.cpp's permute;
  * the prompts files and the fixture entries in MODELS.toml are well formed;
  * `fetch_fixtures.fetch` rejects a wrong sha256.

Run when `PINFER_FIXTURES_DIR` points at a directory built by `make_fixtures.py`
(CI does this) and the pinfer binary exists:
  * `pinfer dump` of the tiny random Qwen3 matches the Hugging Face golden;
  * the dump does not depend on the thread count, bit for bit;
  * `pinfer tokenize` of the tiny GGUF agrees with the Hugging Face tokenizer
    on the test prompts (so the GGUF writer's tokenizer arrays are right).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

import compare
import fetch_fixtures
import golden
import inspect_diff
import reference

PROMPTS = golden.HERE / "prompts"


# --------------------------------------------------------------------------- compare.py


def synthetic_prompt(seed: int = 0, t: int = 6, vocab: int = 50, layers: int = 2, d: int = 8, n_new: int = 5, k: int = 4):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(t, vocab)).astype(np.float32) * 3
    top = np.sort(logits[-1])[::-1][:k]
    return golden.Prompt(
        id="p",
        ids=rng.integers(0, vocab, size=t).astype(np.int32),
        logits=logits,
        hidden=rng.normal(size=(layers + 2, t, d)).astype(np.float32),
        greedy_ids=rng.integers(0, vocab, size=n_new).astype(np.int32),
        greedy_top_ids=np.tile(np.arange(k, dtype=np.int32), (n_new, 1)),
        greedy_top_logits=np.tile(top, (n_new, 1)).astype(np.float32),
    )


def copy_prompt(p: golden.Prompt) -> golden.Prompt:
    return golden.Prompt(**{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.__dict__.items()})


def test_identical_prompts_pass_and_are_bit_identical():
    p = synthetic_prompt()
    r = compare.compare_prompt(p, copy_prompt(p))
    assert r["pass"], r["failures"]
    assert r["logits_nmse_max"] == 0.0 and r["logits_bit_identical"] and r["greedy_identical"]


def test_rounding_level_noise_passes_and_percent_noise_fails():
    p = synthetic_prompt()
    q = copy_prompt(p)
    q.logits = (p.logits * np.float32(1 + 1e-5)).astype(np.float32)  # NMSE 1e-10
    assert compare.compare_prompt(p, q)["pass"]
    q.logits = (p.logits * np.float32(1 + 2e-3)).astype(np.float32)  # NMSE 4e-6 > limit
    r = compare.compare_prompt(p, q)
    assert not r["pass"] and r["logits_positions_over_limit"] == p.logits.shape[0]


def test_top1_flip_is_caught_even_when_nmse_is_small():
    p = synthetic_prompt()
    q = copy_prompt(p)
    row = q.logits[2]
    order = np.argsort(row)
    # swap the top two logits: a tiny NMSE (top two nearly equal) but a different argmax
    a, b = order[-1], order[-2]
    row[a], row[b] = row[b], row[a]
    r = compare.compare_prompt(p, q, limit=1.0)  # NMSE limit out of the way: only top-1 can fail
    assert not r["pass"] and r["top1_mismatches"] == 1 and r["top1_mismatch_positions"] == [2]


def test_greedy_divergence_reports_step_and_margin():
    p = synthetic_prompt()
    q = copy_prompt(p)
    q.greedy_ids[3] += 1
    r = compare.compare_prompt(p, q)
    assert not r["pass"] and r["greedy_first_divergence"] == 3 and "greedy_divergence_ref_margin" in r


def test_hidden_stage_error_is_located_and_non_finite_fails():
    p = synthetic_prompt()
    q = copy_prompt(p)
    q.hidden[2] *= np.float32(1.01)
    r = compare.compare_prompt(p, q)
    assert [s["stage"] for s in r["stages"] if s["nmse"] > 1e-6] == [2]
    q = copy_prompt(p)
    q.logits[0, 0] = np.nan
    assert not compare.compare_prompt(p, q)["pass"]


def test_compare_dirs_roundtrip_and_missing_prompt(tmp_path):
    ref, got = tmp_path / "ref", tmp_path / "got"
    for d in (ref, got):
        golden.write_prompt(d, synthetic_prompt(1))
    p2 = synthetic_prompt(2)
    p2.id = "p2"
    golden.write_prompt(ref, p2)
    rep = compare.compare_dirs(ref, got)
    assert rep["missing_prompts"] == ["p2"] and not rep["pass"]
    golden.write_prompt(got, p2)
    assert compare.compare_dirs(ref, got)["pass"]
    assert "PASS" in compare.render_md(compare.compare_dirs(ref, got))


# --------------------------------------------------------------------------- reference.py pieces


def llama_cpp_permute(w: np.ndarray, n_head: int, n_head_kv: int | None) -> np.ndarray:
    """convert_hf_to_gguf.py's LlamaModel.permute (b13385), verbatim in effect."""
    if n_head_kv is not None and n_head != n_head_kv:
        n_head = n_head_kv
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


@pytest.mark.parametrize("n_head,n_kv", [(9, 3), (4, 4), (8, 2)])
def test_unpermute_inverts_llama_cpp_permute(n_head, n_kv):
    rng = np.random.default_rng(0)
    head_dim = 16
    q = rng.normal(size=(n_head * head_dim, 24)).astype(np.float32)
    k = rng.normal(size=(n_kv * head_dim, 24)).astype(np.float32)
    assert np.array_equal(reference.unpermute(llama_cpp_permute(q, n_head, n_head), n_head), q)
    assert np.array_equal(reference.unpermute(llama_cpp_permute(k, n_head, n_kv), n_kv), k)
    assert not np.array_equal(llama_cpp_permute(q, n_head, n_head), q)


def test_resolve_prompts_takes_ids_and_rejects_duplicates():
    spec = {"prompts": [{"id": "a", "ids": [1, 2, 3]}, {"id": "b", "ids": [4]}]}
    assert reference.resolve_prompts(spec, None, None) == [("a", [1, 2, 3]), ("b", [4])]
    assert reference.resolve_prompts(spec, None, {"b"}) == [("b", [4])]
    with pytest.raises(SystemExit):
        reference.resolve_prompts({"prompts": [{"id": "a", "ids": [1]}, {"id": "a", "ids": [2]}]}, None, None)
    with pytest.raises(SystemExit):
        reference.resolve_prompts(spec, None, {"nope"})


def test_prompt_files_are_well_formed():
    files = sorted(PROMPTS.glob("m3-*.json"))
    assert {f.name for f in files} >= {"m3-0.6b.json", "m3-1.7b.json", "m3-tiny.json", "m3-smollm2.json"}
    for f in files:
        spec = json.loads(f.read_text(encoding="utf-8"))
        ids = [p["id"] for p in spec["prompts"]]
        assert len(ids) == len(set(ids)) and all(re.fullmatch(r"[A-Za-z0-9._-]+", i) for i in ids), f.name
        assert all(("text" in p) != ("ids" in p) for p in spec["prompts"]), f.name
        assert spec["greedy_new_tokens"] > 0
    assert len(json.loads((PROMPTS / "m3-0.6b.json").read_text(encoding="utf-8"))["prompts"]) == 8
    assert len(json.loads((PROMPTS / "m3-1.7b.json").read_text(encoding="utf-8"))["prompts"]) == 4
    assert json.loads((PROMPTS / "m3-0.6b.json").read_text(encoding="utf-8"))["greedy_new_tokens"] == 128


# --------------------------------------------------------------------------- fixtures


def test_fixture_entries_are_pinned():
    fixtures = golden.load_models_toml()["fixtures"]
    assert {"qwen3-tokenizer", "smollm2-135m-q8_0"} <= set(fixtures)
    for name, parts in fixtures.items():
        for key, e in parts.items():
            assert re.fullmatch(r"[0-9a-f]{64}", e["sha256"]), (name, key)
            assert isinstance(e["size"], int) and e["size"] > 0
            assert e["url"].startswith("https://huggingface.co/") and "/resolve/" in e["url"]
            # pinned to a commit, not a branch
            assert re.search(r"/resolve/[0-9a-f]{40}/", e["url"]), (name, key)


def test_fetch_checks_sha256_and_size(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"hello fixtures")
    good = golden.sha256_file(src)
    dest = tmp_path / "d" / "f.bin"
    dest.parent.mkdir()
    fetch_fixtures.fetch(src.as_uri(), dest, src.stat().st_size, good)
    assert dest.read_bytes() == b"hello fixtures"
    bad = tmp_path / "d" / "g.bin"
    with pytest.raises(SystemExit):
        fetch_fixtures.fetch(src.as_uri(), bad, src.stat().st_size, "0" * 64)
    with pytest.raises(SystemExit):
        fetch_fixtures.fetch(src.as_uri(), bad, 3, good)
    assert not bad.exists() and not list((tmp_path / "d").glob("*.part"))


# --------------------------------------------------------------------------- tiny Qwen3 end to end


def fixtures_dir() -> Path:
    d = os.environ.get("PINFER_FIXTURES_DIR")
    if not d or not (Path(d) / "tiny-qwen3" / "model.gguf").exists():
        pytest.skip("PINFER_FIXTURES_DIR not set (python harness/make_fixtures.py --dest DIR)")
    return Path(d)


def pinfer_bin() -> Path:
    try:
        return inspect_diff.find_pinfer(None)
    except FileNotFoundError:
        pytest.skip("pinfer binary not built (cargo build -p pinfer-cli)")


def dump(pinfer: Path, gguf: Path, prompts: Path, out: Path, *extra: str) -> None:
    subprocess.run([str(pinfer), "dump", str(gguf), "--prompts", str(prompts), "--out", str(out), *extra], check=True, capture_output=True)


def test_tiny_qwen3_matches_hugging_face(tmp_path):
    fx, pinfer = fixtures_dir(), pinfer_bin()
    case = fx / "tiny-qwen3"
    dump(pinfer, case / "model.gguf", case / "golden" / "prompts.json", tmp_path / "ours")
    rep = compare.compare_dirs(case / "golden", tmp_path / "ours")
    assert rep["pass"], compare.render_md(rep)
    assert len(rep["prompts"]) == 4
    assert all(p["greedy_identical"] for p in rep["prompts"])


def test_dump_is_independent_of_thread_count(tmp_path):
    fx, pinfer = fixtures_dir(), pinfer_bin()
    case = fx / "tiny-qwen3"
    one, many = tmp_path / "t1", tmp_path / "t4"
    dump(pinfer, case / "model.gguf", case / "golden" / "prompts.json", one, "--threads", "1")
    dump(pinfer, case / "model.gguf", case / "golden" / "prompts.json", many, "--threads", "4")
    for pid in golden.prompt_ids(case / "golden"):
        for name in golden.FILES:
            assert (one / pid / name).read_bytes() == (many / pid / name).read_bytes(), (pid, name)


def test_tiny_gguf_tokenizer_matches_hugging_face():
    fx, pinfer = fixtures_dir(), pinfer_bin()
    tok_file = fx / "qwen3-tokenizer" / "tokenizer.json"
    if not tok_file.exists():
        pytest.skip("tokenizer fixture missing")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_file))
    spec = json.loads((PROMPTS / "m3-tiny.json").read_text(encoding="utf-8"))
    for item in spec["prompts"]:
        want = tok.encode(item["text"]).ids
        out = subprocess.run([str(pinfer), "tokenize", str(fx / "tiny-qwen3" / "model.gguf"), item["text"]], check=True, capture_output=True, text=True).stdout
        assert [int(x) for x in out.split()] == want, item["id"]


def test_dump_rejects_bad_requests(tmp_path):
    fx, pinfer = fixtures_dir(), pinfer_bin()
    case = fx / "tiny-qwen3"
    prompts = case / "golden" / "prompts.json"
    r = subprocess.run([str(pinfer), "dump", str(case / "model.gguf"), "--prompts", str(prompts), "--out", str(tmp_path / "o"), "--ids", "nope"], capture_output=True, text=True)
    assert r.returncode != 0 and "nope" in r.stderr
    r = subprocess.run([str(pinfer), "dump", str(case / "model.gguf"), "--prompts", str(prompts), "--out", str(tmp_path / "o"), "--ctx", "3"], capture_output=True, text=True)
    assert r.returncode != 0 and "smaller" in r.stderr
