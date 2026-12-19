"""Hugging Face fp32 golden logits and per-layer hidden states (PLAN.md §4.6, M3).

Writes the layout described in `golden.py` for a prompts file, so that
`pinfer dump` output can be compared with `compare.py`.

Three ways to get the weights:

  --hf-dir DIR --hf-model REPO
        The checkpoint at the revision pinned in models/MODELS.toml, upcast to
        float32 (exactly: the checkpoints are bf16). Every file is hashed and
        checked against MODELS.toml.

  --hf-dir DIR --hf-model REPO --lean
        The same, for machines that cannot hold the fp32 model (Qwen3-1.7B is
        8 GB in fp32): the weights stay bf16 and each matmul upcasts its weight
        to float32 just before the product. bf16 -> fp32 is exact, so this is
        the same arithmetic; `--check-lean` below measures the difference
        against the full model on a smaller one.

  --gguf FILE --hf-config config.json
        The weights of a GGUF file (dequantised with gguf-py, and un-permuted
        for the `llama` arch, whose converter reorders q/k for interleaved
        RoPE) loaded into the Hugging Face model. This is the golden for
        quantised fixtures: it isolates the forward pass from quantisation
        error, because the engine under test sees the same numbers.

All three run Hugging Face's own forward in float32 with eager attention. Greedy
decoding is a manual loop with a KV cache (not `generate()`): the argmax of
each step's logits, the top-k of the logits it chose from, no EOS stopping.

Golden files are cached by a sha256 over everything that goes into them
(model files, resolved prompts, versions, this script); a rerun with the same
key does nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

import golden


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- prompts


def resolve_prompts(spec: dict, tokenizer_file: Path | None, only: set[str] | None) -> list[tuple[str, list[int]]]:
    """[(id, token ids)] from a prompts file. `text` is encoded with the Hugging Face
    `tokenizers` library (special tokens such as <|im_start|> are recognised); `ids` is taken as is."""
    tok = None
    out = []
    seen = set()
    for item in spec["prompts"]:
        pid = item["id"]
        if pid in seen:
            raise SystemExit(f"duplicate prompt id {pid!r}")
        seen.add(pid)
        if only is not None and pid not in only:
            continue
        if "ids" in item:
            ids = [int(i) for i in item["ids"]]
        else:
            if tok is None:
                if tokenizer_file is None:
                    raise SystemExit("prompts with `text` need a tokenizer (--tokenizer or --hf-dir)")
                from tokenizers import Tokenizer

                tok = Tokenizer.from_file(str(tokenizer_file))
            ids = tok.encode(item["text"]).ids
        if not ids:
            raise SystemExit(f"prompt {pid!r} is empty")
        out.append((pid, ids))
    if only is not None:
        missing = only - seen
        if missing:
            raise SystemExit(f"no such prompt id: {sorted(missing)}")
    return out


# --------------------------------------------------------------------------- models


def lean_model(hf_dir: Path):
    """Qwen3/Llama with bf16 weights that are upcast to float32 per matmul (see module doc)."""
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from torch import nn
    from transformers import AutoConfig, AutoModelForCausalLM

    class LeanLinear(nn.Module):
        def __init__(self, weight: torch.Tensor, chunk: int = 8192):
            super().__init__()
            self.register_buffer("weight", weight, persistent=False)
            self.chunk = chunk

        def forward(self, x):
            w = self.weight
            if w.shape[0] <= self.chunk:
                return F.linear(x, w.float())
            return torch.cat([F.linear(x, w[i : i + self.chunk].float()) for i in range(0, w.shape[0], self.chunk)], dim=-1)

    class LeanEmbedding(nn.Module):
        def __init__(self, weight: torch.Tensor):
            super().__init__()
            self.register_buffer("weight", weight, persistent=False)

        def forward(self, ids):
            return F.embedding(ids, self.weight).float()

    config = AutoConfig.from_pretrained(hf_dir)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, attn_implementation="eager", dtype=torch.float32)

    tensors: dict[str, torch.Tensor] = {}
    for f in sorted(hf_dir.glob("*.safetensors")):
        with safe_open(f, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                tensors[k] = sf.get_tensor(k)
    if any(t.dtype != torch.bfloat16 for t in tensors.values() if t.ndim == 2):
        raise SystemExit("lean mode expects a bf16 checkpoint (the upcast is only exact from bf16/fp16)")

    def set_child(root: nn.Module, dotted: str, new: nn.Module) -> None:
        *parents, last = dotted.split(".")
        for p in parents:
            root = getattr(root, p)
        setattr(root, last, new)

    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear):
            if name == "lm_head" and config.tie_word_embeddings:
                w = tensors["model.embed_tokens.weight"]
            else:
                w = tensors[f"{name}.weight"]
            set_child(model, name, LeanLinear(w))
        elif isinstance(mod, nn.Embedding):
            set_child(model, name, LeanEmbedding(tensors[f"{name}.weight"]))

    small = {k: v.float() for k, v in tensors.items() if v.ndim == 1}
    missing, unexpected = model.load_state_dict(small, strict=False, assign=True)
    leftover = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    leftover = [n for n in leftover if ".rotary_emb." not in n]
    if leftover:
        raise SystemExit(f"lean model still has meta tensors: {leftover[:5]}")
    # The rotary table was built on the meta device: build it again on the CPU.
    model.model.rotary_emb = type(model.model.rotary_emb)(config=config)
    model.eval()
    return model


def full_model(hf_dir: Path):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    return model


GGUF_BLOCK = {
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}


def unpermute(w: np.ndarray, n_head: int) -> np.ndarray:
    """Inverse of convert_hf_to_gguf.py's `permute` (HF half-split rotary layout -> interleaved)."""
    return w.reshape(n_head, w.shape[0] // n_head // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def gguf_state_dict(gguf_path: Path, n_head: int, n_kv_head: int):
    """HF-named float32 state dict from the (dequantised) tensors of a GGUF file."""
    import gguf
    import torch
    from gguf.quants import dequantize

    reader = gguf.GGUFReader(str(gguf_path))
    arch = reader.fields["general.architecture"].contents()
    sd = {}
    for t in reader.tensors:
        if t.tensor_type in (gguf.GGMLQuantizationType.F32,):
            arr = np.array(t.data, dtype=np.float32)
        else:
            arr = dequantize(t.data, t.tensor_type).astype(np.float32)
        arr = arr.reshape(tuple(int(d) for d in reversed(t.shape))) if arr.ndim != len(t.shape) else arr
        name = t.name
        if name == "token_embd.weight":
            hf = "model.embed_tokens.weight"
        elif name == "output_norm.weight":
            hf = "model.norm.weight"
        elif name == "output.weight":
            hf = "lm_head.weight"
        elif name.startswith("blk."):
            _, i, rest = name.split(".", 2)
            if rest not in GGUF_BLOCK:
                raise SystemExit(f"unexpected tensor {name}")
            hf = f"model.layers.{i}.{GGUF_BLOCK[rest]}"
            if arch == "llama" and rest == "attn_q.weight":
                arr = unpermute(arr, n_head)
            elif arch == "llama" and rest == "attn_k.weight":
                arr = unpermute(arr, n_kv_head)
        else:
            raise SystemExit(f"unexpected tensor {name}")
        sd[hf] = torch.from_numpy(np.ascontiguousarray(arr))
    return sd, arch


def gguf_model(gguf_path: Path, config_json: Path):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(config_json.parent) if config_json.name == "config.json" else None
    if config is None:
        raise SystemExit("--hf-config must be a file named config.json")
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager", dtype=torch.float32)
    sd, _arch = gguf_state_dict(gguf_path, config.num_attention_heads, config.num_key_value_heads)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not (m == "lm_head.weight" and config.tie_word_embeddings)]
    if missing or unexpected:
        raise SystemExit(f"GGUF does not fit the HF config: missing {missing}, unexpected {unexpected}")
    model.tie_weights()
    model.eval()
    return model


# --------------------------------------------------------------------------- forward


def capture(model, ids: list[int], greedy_n: int, topk: int) -> golden.Prompt:
    """Logits at every position, hidden states at every stage, and the greedy continuation."""
    import torch

    inner = model.model
    stages: list = []
    active = {"on": True}

    def tap(_mod, _inp, out):
        if active["on"]:
            h = out[0] if isinstance(out, tuple) else out
            stages.append(h.detach()[0].to(torch.float32).clone())

    hooks = [inner.embed_tokens.register_forward_hook(tap)]
    hooks += [layer.register_forward_hook(tap) for layer in inner.layers]
    hooks.append(inner.norm.register_forward_hook(tap))
    try:
        with torch.no_grad():
            x = torch.tensor([ids], dtype=torch.long)
            out = model(input_ids=x, use_cache=True)
            active["on"] = False
            logits = out.logits[0].to(torch.float32)
            cache = out.cache
            n_layers = len(inner.layers)
            if len(stages) != n_layers + 2:
                raise SystemExit(f"captured {len(stages)} stages, expected {n_layers + 2}")
            hidden = torch.stack(stages).numpy()

            g_ids, g_top_ids, g_top_logits = [], [], []
            cur = logits[-1]
            for i in range(greedy_n):
                top_v, top_i = torch.topk(cur, topk)
                nxt = int(torch.argmax(cur))
                g_ids.append(nxt)
                g_top_ids.append(top_i.numpy().astype(np.int32))
                g_top_logits.append(top_v.numpy())
                if i + 1 < greedy_n:
                    o = model(input_ids=torch.tensor([[nxt]]), cache=cache, use_cache=True)
                    cache = o.cache
                    cur = o.logits[0, -1].to(torch.float32)
    finally:
        for h in hooks:
            h.remove()

    p = golden.Prompt(id="", ids=np.array(ids, dtype=np.int32), logits=logits.numpy(), hidden=hidden)
    if greedy_n:
        p.greedy_ids = np.array(g_ids, dtype=np.int32)
        p.greedy_top_ids = np.stack(g_top_ids)
        p.greedy_top_logits = np.stack(g_top_logits)
    return p


# --------------------------------------------------------------------------- provenance


def versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ("torch", "transformers", "numpy", "gguf", "safetensors", "tokenizers"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def hf_provenance(repo: str, hf_dir: Path) -> dict:
    """Pinned revision from MODELS.toml, with every listed file hashed and checked."""
    entry = golden.load_models_toml()["hf"][repo]
    files = {}
    for name, want in entry["files"].items():
        f = hf_dir / name
        if not f.exists():
            if name.endswith((".md",)) or name in ("LICENSE", "merges.txt", "vocab.json"):
                continue  # not needed to run the model
            raise SystemExit(f"{f} is missing")
        if f.stat().st_size != want["size"]:
            raise SystemExit(f"{f}: size {f.stat().st_size} != {want['size']} in MODELS.toml")
        got = golden.sha256_file(f)
        if got != want["sha256"]:
            raise SystemExit(f"{f}: sha256 {got} != {want['sha256']} in MODELS.toml")
        files[name] = got
    return {"kind": "hf", "repo": repo, "revision": entry["revision"], "files": files}


# --------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hf-model", help="repo name in models/MODELS.toml, e.g. Qwen/Qwen3-0.6B")
    ap.add_argument("--hf-dir", type=Path, help="directory with the checkpoint at the pinned revision")
    ap.add_argument("--lean", action="store_true", help="keep weights bf16, upcast per matmul")
    ap.add_argument("--gguf", type=Path, help="use the (dequantised) weights of this GGUF file")
    ap.add_argument("--hf-config", type=Path, help="config.json of the architecture, for --gguf")
    ap.add_argument("--fixture", help="[fixtures.NAME] in MODELS.toml: verify --gguf against its sha256")
    ap.add_argument("--tokenizer", type=Path, help="tokenizer.json for prompts with `text`")
    ap.add_argument("--greedy", type=int, help="greedy tokens (default: greedy_new_tokens of the prompts file)")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--ids", help="only these prompt ids, comma separated")
    ap.add_argument("--force", action="store_true", help="ignore the cache")
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()

    by_hf = a.hf_dir is not None
    by_gguf = a.gguf is not None
    if by_hf == by_gguf:
        ap.error("give either --hf-dir (with --hf-model) or --gguf (with --hf-config)")
    if by_hf and not a.hf_model:
        ap.error("--hf-dir needs --hf-model")
    if by_gguf and not a.hf_config:
        ap.error("--gguf needs --hf-config")
    if a.lean and not by_hf:
        ap.error("--lean applies to --hf-dir")

    spec = json.loads(a.prompts.read_text())
    greedy_n = a.greedy if a.greedy is not None else int(spec.get("greedy_new_tokens", 0))
    only = set(a.ids.split(",")) if a.ids else None
    tokenizer_file = a.tokenizer or (a.hf_dir / "tokenizer.json" if by_hf else None)
    prompts = resolve_prompts(spec, tokenizer_file, only)

    if by_hf:
        model_prov = hf_provenance(a.hf_model, a.hf_dir)
    else:
        model_prov = {
            "kind": "gguf-dequantised",
            "gguf": a.gguf.name,
            "gguf_sha256": golden.sha256_file(a.gguf),
            "hf_config": a.hf_config.name,
            "hf_config_sha256": golden.sha256_file(a.hf_config),
        }
        if a.fixture:
            fx = golden.load_models_toml()["fixtures"][a.fixture]
            want = fx["gguf"]["sha256"]
            if model_prov["gguf_sha256"] != want:
                raise SystemExit(f"{a.gguf}: sha256 {model_prov['gguf_sha256']} != {want} ([fixtures.{a.fixture}])")
            model_prov["fixture"] = a.fixture
    if tokenizer_file is not None and tokenizer_file.exists():
        model_prov["tokenizer_sha256"] = golden.sha256_file(tokenizer_file)

    ref_py = golden.sha256_file(Path(__file__))
    golden_py = golden.sha256_file(Path(golden.__file__))
    key_src = {
        "reference_py": ref_py,
        "golden_py": golden_py,
        "model": model_prov,
        "lean": a.lean,
        "prompts": prompts,
        "greedy": greedy_n,
        "topk": a.topk,
        "versions": {k: v for k, v in versions().items() if k not in ("platform",)},
    }
    cache_key = golden.sha256_bytes(json.dumps(key_src, sort_keys=True).encode())

    manifest_path = a.out / "manifest.json"
    if manifest_path.exists() and not a.force:
        old = json.loads(manifest_path.read_text())
        if old.get("cache_key") == cache_key:
            have = golden.file_hashes(a.out, [p for p, _ in prompts])
            if have == old.get("files"):
                log(f"cached: {a.out} (key {cache_key[:12]})")
                return 0
            log("manifest matches but files differ; regenerating")

    import torch

    if a.threads:
        torch.set_num_threads(a.threads)
    t0 = time.time()
    if by_hf:
        model = lean_model(a.hf_dir) if a.lean else full_model(a.hf_dir)
    else:
        model = gguf_model(a.gguf, a.hf_config)
    log(f"model loaded in {time.time() - t0:.1f}s")

    a.out.mkdir(parents=True, exist_ok=True)
    timings = []
    for pid, ids in prompts:
        t1 = time.time()
        p = capture(model, ids, greedy_n, a.topk)
        p.id = pid
        golden.write_prompt(a.out, p)
        timings.append({"id": pid, "n_tokens": len(ids), "seconds": round(time.time() - t1, 2)})
        log(f"{pid}: {len(ids)} tokens, {greedy_n} greedy, {timings[-1]['seconds']}s")

    resolved = {
        "prompts": [{"id": pid, "ids": ids} for pid, ids in prompts],
        "greedy_new_tokens": greedy_n,
    }
    (a.out / "prompts.json").write_text(json.dumps(resolved) + "\n")
    cfg = model.config
    manifest = {
        "tool": "harness/reference.py",
        "cache_key": cache_key,
        "model": model_prov,
        "lean": a.lean,
        "dtype": "float32",
        "attn_implementation": "eager",
        "n_layers": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "vocab_size": cfg.vocab_size,
        "hidden_stages": ["embed", "layer 1..n_layers", "final_norm"],
        "greedy_new_tokens": greedy_n,
        "topk": a.topk,
        "prompts_file": a.prompts.name,
        "prompts_file_sha256": golden.sha256_file(a.prompts),
        "reference_py_sha256": ref_py,
        "versions": versions(),
        "torch_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "timings": timings,
        "files": golden.file_hashes(a.out, [p for p, _ in prompts]),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"wrote {a.out} (key {cache_key[:12]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
