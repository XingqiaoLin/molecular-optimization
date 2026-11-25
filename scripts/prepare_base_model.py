#!/usr/bin/env python3
"""Merge the CPT PEFT LoRA adapter (`COBB2035-Final/Qwen3.5-4B-CPT`) onto official
`Qwen/Qwen3.5-4B` locally so `ms-swift` SFT or inference can load it as a standard base model."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="Qwen/Qwen3.5-4B", help="Base HF model ID or local path")
    parser.add_argument(
        "--cpt-lora",
        default="COBB2035-Final/Qwen3.5-4B-CPT",
        help="HF repo ID or local path to the CPT PEFT LoRA adapter",
    )
    parser.add_argument("--subfolder", default=None, help="Optional subfolder inside --cpt-lora HF repo")
    parser.add_argument("--out-dir", type=Path, default=Path("./models/qwen35_4b_cpt"), help="Output directory")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = parser.parse_args()

    t0 = time.time()
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/3] Loading base model {args.base} ({args.dtype}) ...", flush=True)
    processor = AutoProcessor.from_pretrained(args.base)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base, dtype=torch_dtype, device_map="cpu", low_cpu_mem_usage=True
    )

    print(f"[2/3] Merging CPT PEFT LoRA {args.cpt_lora} (subfolder={args.subfolder}) ...", flush=True)
    peft_kwargs = {"subfolder": args.subfolder} if args.subfolder else {}
    model = PeftModel.from_pretrained(model, args.cpt_lora, **peft_kwargs)
    model = model.merge_and_unload()

    print(f"[3/3] Saving merged CPT base model -> {args.out_dir} ...", flush=True)
    model.save_pretrained(args.out_dir, safe_serialization=True)
    processor.save_pretrained(args.out_dir)
    print(f"[DONE] Saved merged CPT base model in {time.time()-t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
