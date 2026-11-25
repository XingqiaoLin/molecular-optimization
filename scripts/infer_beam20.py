#!/usr/bin/env python3
"""Sharded beam-20 inference on the 5 IND molecular optimization tasks (BDP, BDQ, BPQ, DPQ, BDPQ)."""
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
IND_TASKS = {
    "bbbp+drd2+plogp",
    "bbbp+drd2+qed",
    "bbbp+plogp+qed",
    "drd2+plogp+qed",
    "bbbp+drd2+plogp+qed",
}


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
    parser.add_argument("--base", type=str, default=DEFAULT_BASE)
    parser.add_argument(
        "--cpt-lora",
        type=str,
        default=DEFAULT_CPT_LORA,
        help="CPT PEFT LoRA HF ID or local path to merge first (pass '' if --base is already merged)",
    )
    parser.add_argument("--adapter", type=str, default=DEFAULT_ADAPTER)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--beams", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--setting", default="seen", choices=["seen", "unseen", "both"])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / f"predictions_{args.rank}.jsonl"
    if destination.exists():
        raise FileExistsError(destination)

    policy = f"beam{args.beams}_best_of_{args.beams}_{args.max_new_tokens}_tokens_image_smiles"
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

    rows = []
    matched = 0
    for line in args.data.open():
        row = json.loads(line)
        if row.get("task") not in IND_TASKS:
            continue
        if args.setting != "both" and row.get("instr_setting") != args.setting:
            continue
        if matched % args.world == args.rank:
            rows.append(row)
        matched += 1
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("empty IND inference shard")

    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    started = time.monotonic()

    def run_batch(sub_batch: list[dict]) -> list[tuple[dict, list[str], list[list[int]]]]:
        texts = [
            processor.apply_chat_template(
                model_messages(row),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for row in sub_batch
        ]
        images = []
        for row in sub_batch:
            for path in row["images"]:
                with Image.open(path) as img:
                    images.append(img.convert("RGB"))
        inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to("cuda:0")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            generated = model.generate(
                **inputs,
                do_sample=False,
                num_beams=args.beams,
                num_return_sequences=args.beams,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
        suffixes = generated[:, inputs.input_ids.shape[1] :]
        decoded = processor.tokenizer.batch_decode(suffixes, skip_special_tokens=True)
        token_lists = suffixes.tolist()
        out = []
        for pos, row in enumerate(sub_batch):
            lo = pos * args.beams
            hi = lo + args.beams
            out.append((row, decoded[lo:hi], token_lists[lo:hi]))
        return out

    def run_with_oom_split(sub_batch: list[dict]) -> list[tuple[dict, list[str], list[list[int]]]]:
        try:
            return run_batch(sub_batch)
        except torch.cuda.OutOfMemoryError:
            if len(sub_batch) == 1:
                raise
            torch.cuda.empty_cache()
            mid = len(sub_batch) // 2
            print(json.dumps({"rank": args.rank, "oom_split": len(sub_batch), "sub": [mid, len(sub_batch) - mid]}), flush=True)
            return run_with_oom_split(sub_batch[:mid]) + run_with_oom_split(sub_batch[mid:])

    with destination.open("x", buffering=1) as fout, torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            for row, pred_slice, tok_slice in run_with_oom_split(batch):
                for offset in range(args.beams):
                    prediction = pred_slice[offset].strip()
                    stopped = any(tok in eos_ids for tok in tok_slice[offset])
                    fout.write(
                        json.dumps(
                            {
                                "id": row["id"],
                                "task_family": "optimize",
                                "task": row["task"],
                                "beam": offset,
                                "prediction": prediction,
                                "hit_max_new_tokens": not stopped,
                                "decode_policy": policy,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            done = min(start + len(batch), len(rows))
            elapsed = time.monotonic() - started
            print(
                json.dumps(
                    {
                        "rank": args.rank,
                        "done": done,
                        "total": len(rows),
                        "elapsed_seconds": round(elapsed, 1),
                        "eta_seconds": round(elapsed / done * (len(rows) - done), 1),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
