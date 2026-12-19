"""A seeded random tiny Qwen3 as a CI fixture (PLAN.md M3).

Writes, into `--out`:

    model.gguf      F32 GGUF of the tiny model, with the real Qwen3 tokenizer
                    (vocabulary and merges of the pinned tokenizer.json)
    golden/         golden logits and hidden states from the in-memory Hugging
                    Face model (not from the GGUF, so a bug in the GGUF writer
                    shows up as a mismatch instead of cancelling out)

The model: 2 layers, hidden 64, 4 heads / 2 KV heads, head_dim 32 (not
hidden / heads, like Qwen3-0.6B), FFN 128, QK-norm, tied head, vocabulary
151936, theta 1e6. Weights are seeded random with a scale that spreads the
logits (so top-1 is well defined) and norm weights away from 1 (so every norm
matters). Everything is derived from the seed and the tokenizer file; nothing
is downloaded here and nothing large is committed.

    python harness/make_tiny.py --tokenizer tokenizer.json --out fixtures/tiny-qwen3
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import golden
import reference

SEED = 20261220
CONFIG = dict(
    vocab_size=151936,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    rms_norm_eps=1e-6,
    max_position_embeddings=512,
    rope_theta=1_000_000.0,
    tie_word_embeddings=True,
    attention_bias=False,
)

TOKEN_NORMAL, TOKEN_CONTROL, TOKEN_USER_DEFINED, TOKEN_UNUSED = 1, 3, 4, 5


def build_hf_model():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = dict(CONFIG)
    theta = cfg.pop("rope_theta")
    try:
        config = Qwen3Config(**cfg, rope_parameters={"rope_type": "default", "rope_theta": theta})
    except TypeError:
        config = Qwen3Config(**cfg, rope_theta=theta)
    config._attn_implementation = "eager"
    torch.manual_seed(SEED)
    model = Qwen3ForCausalLM(config)
    g = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1:  # RMSNorm weights, including q_norm / k_norm
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            elif "embed_tokens" in name:
                p.copy_(0.5 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) / p.shape[1] ** 0.5)
        # tied head: lm_head shares embed_tokens
        model.tie_weights()
    model.eval()
    return model, config


def looks_special(tok: str) -> bool:
    """convert_hf_to_gguf.py's does_token_look_special, for the cases a Qwen tokenizer has."""
    return bool(re.fullmatch(r"<\|.*\|>", tok)) or tok in ("<s>", "</s>", "<unk>", "<pad>", "<mask>")


def tokenizer_arrays(tokenizer_json: Path, vocab_size: int):
    tj = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    reverse = {i: t for t, i in vocab.items()}
    added = {a["id"]: a for a in tj["added_tokens"]}
    tokens, types = [], []
    for i in range(vocab_size):
        if i in added:
            a = added[i]
            tokens.append(a["content"])
            types.append(TOKEN_CONTROL if (a["special"] or looks_special(a["content"])) else TOKEN_USER_DEFINED)
        elif i in reverse:
            tokens.append(reverse[i])
            types.append(TOKEN_NORMAL)
        else:
            tokens.append(f"[PAD{i}]")
            types.append(TOKEN_UNUSED)
    merges = [m if isinstance(m, str) else " ".join(m) for m in tj["model"]["merges"]]
    return tokens, types, merges


def write_gguf(model, config, tokenizer_json: Path, path: Path) -> None:
    import gguf

    tokens, types, merges = tokenizer_arrays(tokenizer_json, config.vocab_size)
    w = gguf.GGUFWriter(str(path), "qwen3")
    w.add_name("pinfer tiny qwen3 (random, seeded)")
    w.add_block_count(config.num_hidden_layers)
    w.add_context_length(config.max_position_embeddings)
    w.add_embedding_length(config.hidden_size)
    w.add_feed_forward_length(config.intermediate_size)
    w.add_head_count(config.num_attention_heads)
    w.add_head_count_kv(config.num_key_value_heads)
    w.add_key_length(config.head_dim)
    w.add_value_length(config.head_dim)
    w.add_layer_norm_rms_eps(config.rms_norm_eps)
    w.add_rope_freq_base(CONFIG["rope_theta"])
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_eos_token_id(151645)
    w.add_pad_token_id(151643)
    w.add_bos_token_id(151643)
    w.add_add_bos_token(False)

    sd = {k: v.detach().to("cpu").numpy().astype(np.float32) for k, v in model.state_dict().items()}
    inverse = {v: k for k, v in reference.GGUF_BLOCK.items()}
    for name, arr in sd.items():
        if name == "lm_head.weight":
            continue  # tied to the embedding
        if name == "model.embed_tokens.weight":
            gname = "token_embd.weight"
        elif name == "model.norm.weight":
            gname = "output_norm.weight"
        else:
            _, _, i, rest = name.split(".", 3)
            gname = f"blk.{i}.{inverse[rest]}"
        w.add_tensor(gname, np.ascontiguousarray(arr))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", type=Path, required=True, help="Qwen3 tokenizer.json at the pinned revision")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, default=golden.HERE / "prompts" / "m3-tiny.json")
    a = ap.parse_args()

    import torch

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    a.out.mkdir(parents=True, exist_ok=True)
    spec = json.loads(a.prompts.read_text())
    greedy_n = int(spec.get("greedy_new_tokens", 0))
    prompts = reference.resolve_prompts(spec, a.tokenizer, None)

    model, config = build_hf_model()
    gguf_path = a.out / "model.gguf"
    write_gguf(model, config, a.tokenizer, gguf_path)

    gdir = a.out / "golden"
    gdir.mkdir(exist_ok=True)
    for pid, ids in prompts:
        p = reference.capture(model, ids, greedy_n, 8)
        p.id = pid
        golden.write_prompt(gdir, p)
    (gdir / "prompts.json").write_text(json.dumps({"prompts": [{"id": i, "ids": t} for i, t in prompts], "greedy_new_tokens": greedy_n}) + "\n")
    manifest = {
        "tool": "harness/make_tiny.py",
        "seed": SEED,
        "config": CONFIG,
        "tokenizer_sha256": golden.sha256_file(a.tokenizer),
        "gguf_sha256": golden.sha256_file(gguf_path),
        "prompts_file_sha256": golden.sha256_file(a.prompts),
        "versions": reference.versions(),
        "greedy_new_tokens": greedy_n,
        "files": golden.file_hashes(gdir, [i for i, _ in prompts]),
    }
    (gdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {gguf_path} ({gguf_path.stat().st_size / 1e6:.1f} MB) and {gdir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
