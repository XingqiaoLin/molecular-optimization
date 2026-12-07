#!/usr/bin/env python3
"""Sharded beam-N inference on the 5 IND tasks supporting --image-mode none or real (or blank).

Loads either a pre-merged standalone model or base + CPT LoRA + OPT LoRA.
Resumable per shard via --resume. Output schema matches scripts/infer_beam20.py.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from PIL import Image
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

IND_TASKS = {
    "bbbp+drd2+plogp",
    "bbbp+drd2+qed",
    "bbbp+plogp+qed",
    "drd2+plogp+qed",
    "bbbp+drd2+plogp+qed",
}


def build_messages(row: dict, image_mode: str, loaded_imgs: list[Image.Image]) -> list[dict]:
    img_iter = iter(loaded_imgs)
    result = []
    for message in row["messages"]:
        if message["role"] == "assistant":
            continue
        text = message["content"]
        if image_mode == "none":
            if "<image>" in text:
                raise ValueError(f"Row {row.get('id')} contains '<image>' under --image-mode none")
            result.append({"role": message["role"], "content": [{"type": "text", "text": text}]})
        else:
            if "<image>" not in text:
                raise ValueError(f"Row {row.get('id')} missing '<image>' under --image-mode {image_mode}")
            content = []
            for idx, piece in enumerate(text.split("<image>")):
                if idx:
                    content.append({"type": "image", "image": next(img_iter)})
                if piece:
                    content.append({"type": "text", "text": piece})
            result.append({"role": message["role"], "content": content})
    return result


def load_model(args):
    processor = AutoProcessor.from_pretrained(args.base)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation=args.attn_impl
    )
    if args.cpt_lora:
        model = PeftModel.from_pretrained(model, args.cpt_lora).merge_and_unload()
        for attr in ("peft_config", "_hf_peft_config_loaded"):
            model.__dict__.pop(attr, None)
    if args.adapter:
        m = PeftModel.from_pretrained(model, args.adapter)
        model = m.merge_and_unload() if args.merge_adapter else m
    model.eval()
    return processor, model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=str, required=True, help="Pre-merged model path or Qwen3.5-4B path")
    ap.add_argument("--cpt-lora", type=str, default="")
    ap.add_argument("--adapter", type=str, default="")
    ap.add_argument("--merge-adapter", action="store_true")
    ap.add_argument("--attn-impl", type=str, default="sdpa")
    ap.add_argument("--image-mode", default="none", choices=["none", "real", "blank"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--beams", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--setting", default="seen", choices=["seen", "unseen", "both"])
    ap.add_argument("--per-task-limit", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / f"predictions_{args.rank}.jsonl"

    done_ids: set[str] = set()
    if destination.exists():
        if not args.resume:
            raise FileExistsError(destination)
        id_counts: Counter[str] = Counter()
        kept_lines: list[tuple[str, str]] = []
        with destination.open("r", encoding="utf-8") as fin:
            for line in fin:
                line_s = line.strip()
                if not line_s:
                    continue
                try:
                    obj = json.loads(line_s)
                except json.JSONDecodeError:
                    continue
                id_counts[obj["id"]] += 1
                kept_lines.append((obj["id"], line_s))
        done_ids = {rid for rid, cnt in id_counts.items() if cnt == args.beams}
        tmp = destination.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as ftmp:
            for rid, line_s in kept_lines:
                if rid in done_ids:
                    ftmp.write(line_s + "\n")
        tmp.replace(destination)
        print(json.dumps({"rank": args.rank, "resumed_complete_ids": len(done_ids)}), flush=True)

    all_rows = []
    with args.data.open("r", encoding="utf-8") as fin:
        for line in fin:
            row = json.loads(line)
            if row.get("task") not in IND_TASKS:
                continue
            if args.setting != "both" and row.get("instr_setting") != args.setting:
                continue
            all_rows.append(row)

    if args.per_task_limit:
        per_task: dict[str, int] = {}
        kept = []
        for row in all_rows:
            n = per_task.get(row["task"], 0)
            if n < args.per_task_limit:
                per_task[row["task"]] = n + 1
                kept.append(row)
        all_rows = kept

    rows = [row for i, row in enumerate(all_rows) if i % args.world == args.rank]
    if args.limit:
        rows = rows[: args.limit]
    todo_rows = [row for row in rows if row["id"] not in done_ids]
    print(
        json.dumps(
            {
                "rank": args.rank,
                "world": args.world,
                "beams": args.beams,
                "batch_size": args.batch_size,
                "image_mode": args.image_mode,
                "rows_shard": len(rows),
                "rows_todo": len(todo_rows),
                "rows_total": len(all_rows),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            }
        ),
        flush=True,
    )
    if not todo_rows:
        print(json.dumps({"rank": args.rank, "status": "already_complete"}), flush=True)
        return

    policy = f"beam{args.beams}_best_of_{args.beams}_{args.max_new_tokens}_tokens_img-{args.image_mode}"
    torch.set_num_threads(2)
    t_load = time.monotonic()
    processor, model = load_model(args)
    print(json.dumps({"rank": args.rank, "model_loaded_sec": round(time.monotonic() - t_load, 1)}), flush=True)

    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    started = time.monotonic()

    def run_batch(sub_batch: list[dict]) -> list[tuple[dict, list[str], list[list[int]]]]:
        texts = []
        all_images: list[Image.Image] = []
        for row in sub_batch:
            row_imgs: list[Image.Image] = []
            if args.image_mode != "none":
                for p in row["images"]:
                    with Image.open(p) as im:
                        sz = im.size
                        if args.image_mode == "real":
                            row_imgs.append(im.convert("RGB"))
                        else:
                            row_imgs.append(Image.new("RGB", sz, (255, 255, 255)))
            all_images.extend(row_imgs)
            texts.append(
                processor.apply_chat_template(
                    build_messages(row, args.image_mode, row_imgs),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        inputs = processor(
            text=texts,
            images=all_images if args.image_mode != "none" else None,
            padding=True,
            return_tensors="pt",
        ).to("cuda:0")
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

    def run_with_oom_split(sub_batch: list[dict]):
        try:
            return run_batch(sub_batch)
        except torch.cuda.OutOfMemoryError:
            if len(sub_batch) == 1:
                raise
            torch.cuda.empty_cache()
            mid = len(sub_batch) // 2
            print(
                json.dumps({"rank": args.rank, "oom_split": len(sub_batch), "sub": [mid, len(sub_batch) - mid]}),
                flush=True,
            )
            return run_with_oom_split(sub_batch[:mid]) + run_with_oom_split(sub_batch[mid:])

    mode = "a" if args.resume and destination.exists() else "x"
    batch_idx = 0
    with destination.open(mode, encoding="utf-8", buffering=1) as fout, torch.inference_mode():
        for start in range(0, len(todo_rows), args.batch_size):
            batch = todo_rows[start : start + args.batch_size]
            for row, pred_slice, tok_slice in run_with_oom_split(batch):
                buf = []
                for offset in range(args.beams):
                    prediction = pred_slice[offset].strip()
                    stopped = any(tok in eos_ids for tok in tok_slice[offset])
                    buf.append(
                        json.dumps(
                            {
                                "id": row["id"],
                                "task_family": "optimize",
                                "task": row["task"],
                                "beam": offset,
                                "prediction": prediction,
                                "hit_max_new_tokens": not stopped,
                                "decode_policy": policy,
                                "image_mode": args.image_mode,
                            },
                            ensure_ascii=False,
                        )
                    )
                fout.write("\n".join(buf) + "\n")
            batch_idx += 1
            done = min(start + len(batch), len(todo_rows))
            if batch_idx % args.log_every == 0 or done == len(todo_rows) or batch_idx == 1:
                elapsed = time.monotonic() - started
                peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                print(
                    json.dumps(
                        {
                            "rank": args.rank,
                            "image_mode": args.image_mode,
                            "beams": args.beams,
                            "done": done,
                            "total": len(todo_rows),
                            "mol_per_sec": round(done / max(elapsed, 1e-6), 3),
                            "elapsed_sec": round(elapsed, 1),
                            "eta_sec": round(elapsed / max(done, 1) * (len(todo_rows) - done), 1),
                            "peak_vram_gb": round(peak_gb, 2),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
