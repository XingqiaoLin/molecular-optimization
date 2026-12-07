#!/usr/bin/env python3
"""Merge Qwen/Qwen3.5-4B + CPT PEFT LoRA (+ optional OPT PEFT LoRA) into a standalone bf16 model."""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor


def strip_peft_attrs(model) -> None:
    for attr in ("peft_config", "_hf_peft_config_loaded"):
        model.__dict__.pop(attr, None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True)
    ap.add_argument("--cpt-lora", required=True)
    ap.add_argument("--opt-lora", default="")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] Loading base {args.base} (bf16, CPU)...", flush=True)
    processor = AutoProcessor.from_pretrained(args.base)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    print(f"[2/4] Merging CPT LoRA {args.cpt_lora}...", flush=True)
    model = PeftModel.from_pretrained(model, args.cpt_lora).merge_and_unload()
    strip_peft_attrs(model)
    if args.opt_lora:
        print(f"[3/4] Merging OPT LoRA {args.opt_lora}...", flush=True)
        model._hf_peft_config_loaded = False
        model = PeftModel.from_pretrained(model, args.opt_lora).merge_and_unload()
        strip_peft_attrs(model)
    else:
        print("[3/4] Skipping OPT LoRA (not provided).", flush=True)
    print(f"[4/4] Saving merged model -> {args.out_dir}...", flush=True)
    model.save_pretrained(args.out_dir, safe_serialization=True)
    processor.save_pretrained(args.out_dir)
    print(f"[DONE] Elapsed {time.monotonic()-t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
