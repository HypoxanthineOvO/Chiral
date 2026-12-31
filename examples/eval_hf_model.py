# SPDX-License-Identifier: MIT
"""Example: calibrate, quantize, and evaluate a HuggingFace causal LM on WikiText-2.

Requires optional extras:
    pip install "chiral-torch[eval]"
"""

from __future__ import annotations

import argparse
import math
import time
from typing import List

import torch

from chiral_torch import collect_activation_importance, quantize_model


def _require_eval_deps():
    try:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "This example requires optional dependencies. Install them with:\n"
            '    pip install "chiral-torch[eval]"'
        ) from exc
    return AutoModelForCausalLM, AutoTokenizer, load_dataset


def _parse_dtype(name: str) -> torch.dtype:
    mapping = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype {name!r}; choose from {list(mapping)}")
    return mapping[name]


def _chunk_token_ids(input_ids: torch.Tensor, seq_len: int) -> List[torch.Tensor]:
    n_chunks = input_ids.numel() // seq_len
    return [
        input_ids[:, i * seq_len : (i + 1) * seq_len]
        for i in range(n_chunks)
    ]


@torch.no_grad()
def _eval_ppl(model: torch.nn.Module, chunks: List[torch.Tensor], device: torch.device) -> float:
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    for chunk in chunks:
        ids = chunk.to(device)
        out = model(input_ids=ids, labels=ids)
        n_tok = ids.numel() - 1
        total_nll += out.loss.item() * n_tok
        total_tokens += n_tok
    return math.exp(total_nll / max(total_tokens, 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Chiral-quantized HuggingFace LM on WikiText-2.")
    parser.add_argument("--model", required=True, help="HuggingFace model ID or local path.")
    parser.add_argument("--fmt", default="chiral_35", choices=["none", "chiral_35", "chiral_45"])
    parser.add_argument("--calib-tokens", type=int, default=4096, help="Tokens for E[x^2] calibration (0 to skip).")
    parser.add_argument("--seq-len", type=int, default=2048, help="Sequence length per chunk.")
    parser.add_argument("--max-eval-chunks", type=int, default=0, help="Limit WikiText-2 test chunks (0 = all).")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--packed", dest="packed", action="store_true", default=True)
    parser.add_argument("--no-packed", dest="packed", action="store_false")
    args = parser.parse_args()

    AutoModelForCausalLM, AutoTokenizer, load_dataset = _require_eval_deps()
    device = torch.device(args.device)
    dtype = _parse_dtype(args.dtype)

    print(f"Loading model {args.model} ({dtype}) on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model.eval()

    ds_test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    test_ids = tokenizer("\n\n".join(ds_test["text"]), return_tensors="pt").input_ids
    eval_chunks = _chunk_token_ids(test_ids, args.seq_len)
    if args.max_eval_chunks > 0:
        eval_chunks = eval_chunks[: args.max_eval_chunks]

    if args.fmt != "none":
        importance_map = None
        if args.calib_tokens > 0:
            ds_train = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
            train_ids = tokenizer("\n\n".join(ds_train["text"]), return_tensors="pt").input_ids
            n_calib_chunks = math.ceil(args.calib_tokens / args.seq_len)
            calib_chunks = _chunk_token_ids(train_ids, args.seq_len)[:n_calib_chunks]
            print(f"Collecting E[x^2] importance over {args.calib_tokens} tokens...")
            t0 = time.perf_counter()
            importance_map = collect_activation_importance(
                model,
                [{"input_ids": c} for c in calib_chunks],
                max_tokens=args.calib_tokens,
            )
            print(f"Collected importance for {len(importance_map)} layers in {time.perf_counter() - t0:.2f}s.")

        print(f"Quantizing model to {args.fmt} (packed={args.packed})...")
        t0 = time.perf_counter()
        model, stats = quantize_model(
            model,
            fmt=args.fmt,
            importance_map=importance_map,
            packed=args.packed,
            compute_dtype=dtype,
            return_stats=True,
        )
        print(
            f"Quantized {stats['quantized_layers']} layers "
            f"(skipped {stats['skipped_layers']}) in {time.perf_counter() - t0:.2f}s; "
            f"weight compression ratio: {stats['compression_ratio']:.2f}x."
        )

    print(f"Evaluating WikiText-2 PPL over {len(eval_chunks)} chunks (seq_len={args.seq_len})...")
    ppl = _eval_ppl(model, eval_chunks, device)
    print(f"WikiText-2 PPL ({args.fmt}): {ppl:.4f}")


if __name__ == "__main__":
    main()
