#!/usr/bin/env python3
"""Sharded greedy@1 inference for plain Image+SMILES MuMOInstruct molecular optimization."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

DEFAULT_BASE = "Qwen/Qwen3.5-4B"
DEFAULT_CPT_LORA = "COBB2035-Final/Qwen3.5-4B-CPT"
DEFAULT_ADAPTER = "COBB2035-Final/molecular-optimization"
DECODE_POLICY = "greedy_success_at_1_256_tokens_image_smiles"


def model_messages(row: dict) -> list[dict]:
    images = iter(row["images"])
    result = []
    for message in row["messages"]:
        if message["role"] == "assistant":
            continue
        content = []
        for idx, piece in enumerate(message["content"].split("<image>")):
            if idx:
                content.append({"type": "image", "image": next(images)})
            if piece:
                content.append({"type": "text", "text": piece})
        result.append({"role": message["role"], "content": content})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=str, default=DEFAULT_BASE, help="HF repo ID or local base model path")
    parser.add_argument(
        "--cpt-lora",
        type=str,
        default=DEFAULT_CPT_LORA,
        help="CPT PEFT LoRA HF ID or local path to merge first (pass '' if --base is already merged)",
    )
    parser.add_argument("--adapter", type=str, default=DEFAULT_ADAPTER, help="HF repo ID or local LoRA path")
    parser.add_argument("--data", type=Path, required=True, help="Prepared test.jsonl path")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for prediction shards")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / f"predictions_{args.rank}.jsonl"
    if destination.exists():
        raise FileExistsError(destination)

    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(args.base)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
    )
    if args.cpt_lora:
        model = PeftModel.from_pretrained(model, args.cpt_lora).merge_and_unload()
        for attr in ("peft_config", "_hf_peft_config_loaded"):
            if hasattr(model, attr):
                delattr(model, attr)
    model = PeftModel.from_pretrained(model, args.adapter).eval()

    rows = [json.loads(line) for i, line in enumerate(args.data.open()) if i % args.world == args.rank]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("empty inference shard")

    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    started = time.monotonic()

    with destination.open("x", buffering=1) as fout, torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            texts = [
                processor.apply_chat_template(
                    model_messages(row),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for row in batch
            ]
            images = []
            for row in batch:
                for path in row["images"]:
                    with Image.open(path) as img:
                        images.append(img.convert("RGB"))
            inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to("cuda:0")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                generated = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=True,
                    pad_token_id=processor.tokenizer.pad_token_id,
                )
            suffixes = generated[:, inputs.input_ids.shape[1] :]
            predictions = processor.tokenizer.batch_decode(suffixes, skip_special_tokens=True)
            for row, prediction, token_ids in zip(batch, predictions, suffixes.tolist()):
                stopped = any(tok in eos_ids for tok in token_ids)
                fout.write(
                    json.dumps(
                        {
                            "id": row["id"],
                            "task_family": "optimize",
                            "prediction": prediction.strip(),
                            "hit_max_new_tokens": not stopped,
                            "decode_policy": DECODE_POLICY,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            done = min(start + len(batch), len(rows))
            if done % (args.batch_size * 20) == 0 or done == len(rows):
                print(
                    json.dumps(
                        {
                            "rank": args.rank,
                            "done": done,
                            "total": len(rows),
                            "elapsed_seconds": round(time.monotonic() - started, 1),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
