#!/usr/bin/env python3
"""Sharded greedy@1 (1 output per input, do_sample=False, num_beams=1) iterative optimization
across 1..K steps (default K=4) on the 5 IND tasks, supporting --image-mode none or real.

  * --image-mode none: pure SMILES prompt (pass test_noimage.jsonl), 0 image tokens.
  * --image-mode real: Image + SMILES prompt (pass test_ind_real.jsonl). At step 1 uses the
    exact dataset 300x300 RDKit PNG; at step t >= 2 re-renders y_{t-1} as a 300x300 RDKit PNG
    using the exact MolDraw2DCairo renderer from scripts/demo_single.py.

Edge cases:
  * Invalid output (extract_smiles returns None): terminates chain; remaining steps emit empty
    prediction with status='terminated_after_invalid' so denominator stays exact (n=2,496).
  * Fixed point (pred_can == input_can AND identical prompt/image representation): carries
    forward deterministically with status='fixed_point_carry'. For --image-mode real at step 1,
    always re-decodes step 2 with the newly rendered PNG unless image source is also identical.
  * Cycles (e.g. A -> B -> A): flagged with is_cycle=True, cycle_back_to_step=k, and run faithfully.
"""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import re
import time

from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

RDLogger.DisableLog("rdApp.*")

IND_TASKS = {
    "bbbp+drd2+plogp",
    "bbbp+drd2+qed",
    "bbbp+plogp+qed",
    "drd2+plogp+qed",
    "bbbp+drd2+plogp+qed",
}
STRICT_RE = re.compile(r"^<SMILES>[^<\s]+</SMILES>$")
TAG_FULL_RE = re.compile(r"<SMILES>\s*(.*?)\s*</SMILES>", re.S)
SOURCE_LINE_RE = re.compile(r"^(Source SMILES: )(\S+)$", re.M)


def canonical(smi: str | None) -> str | None:
    if not isinstance(smi, str) or not smi.strip():
        return None
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol is not None else None


def extract_smiles_official(text: str) -> tuple[str | None, str | None, bool]:
    """Matches scripts/mumo_property_oracles.extract_smiles exactly."""
    s = (text or "").strip()
    strict = bool(STRICT_RE.match(s))
    m = TAG_FULL_RE.fullmatch(s)
    ext = m.group(1) if m else s
    return ext, canonical(ext), strict


def render_smiles_300(can_smi: str, size: tuple[int, int] = (300, 300)) -> Image.Image:
    """Exact renderer from scripts/demo_single.py."""
    mol = Chem.MolFromSmiles(can_smi)
    if mol is None:
        raise ValueError(f"Cannot render invalid SMILES: {can_smi!r}")
    prepared = Draw._prepareMol(mol, drawOptions=None)
    drawer = rdMolDraw2D.MolDraw2DCairo(*size)
    drawer.drawOptions().prepareMolsBeforeDrawing = False
    drawer.DrawMolecule(prepared, legend="", highlightAtoms=[])
    drawer.FinishDrawing()
    return Image.open(BytesIO(drawer.GetDrawingText())).convert("RGB")


def replace_source_smiles(user_text: str, new_smiles: str, image_mode: str) -> str:
    if image_mode == "none" and "<image>" in user_text:
        raise ValueError("Prompt contains '<image>' under --image-mode none")
    if image_mode != "none" and "<image>" not in user_text:
        raise ValueError(f"Prompt missing '<image>' under --image-mode {image_mode}")
    out, count = SOURCE_LINE_RE.subn(lambda m: m.group(1) + new_smiles, user_text)
    if count != 1:
        raise ValueError(f"Expected 1 Source SMILES line, replaced {count}: {user_text[:200]!r}")
    return out


def build_chat_message(user_text: str, img: Image.Image | None) -> list[dict]:
    if img is None:
        return [{"role": "user", "content": [{"type": "text", "text": user_text}]}]
    content = []
    for idx, piece in enumerate(user_text.split("<image>")):
        if idx:
            content.append({"type": "image", "image": img})
        if piece:
            content.append({"type": "text", "text": piece})
    return [{"role": "user", "content": content}]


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
    ap.add_argument("--base", type=str, required=True)
    ap.add_argument("--cpt-lora", type=str, default="")
    ap.add_argument("--adapter", type=str, default="")
    ap.add_argument("--merge-adapter", action="store_true")
    ap.add_argument("--attn-impl", type=str, default="sdpa")
    ap.add_argument("--image-mode", default="none", choices=["none", "real"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--setting", default="seen", choices=["seen", "unseen", "both"])
    ap.add_argument("--per-task-limit", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    traj_path = args.output / f"trajectories_{args.rank}.jsonl"
    if traj_path.exists():
        raise FileExistsError(traj_path)
    for t in range(1, args.steps + 1):
        d = args.output / f"step_{t}"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"predictions_{args.rank}.jsonl"
        if p.exists():
            raise FileExistsError(p)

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

    print(
        json.dumps(
            {
                "rank": args.rank,
                "world": args.world,
                "image_mode": args.image_mode,
                "steps": args.steps,
                "batch_size": args.batch_size,
                "rows_shard": len(rows),
                "rows_total": len(all_rows),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            }
        ),
        flush=True,
    )

    torch.set_num_threads(2)
    t_load = time.monotonic()
    processor, model = load_model(args)
    print(json.dumps({"rank": args.rank, "model_loaded_sec": round(time.monotonic() - t_load, 1)}), flush=True)

    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])

    states = []
    for row in rows:
        orig_raw = row["source_smiles"]
        orig_can = canonical(orig_raw)
        if orig_can is None:
            raise ValueError(f"Unparseable source SMILES on {row['id']}: {orig_raw}")
        base_user_text = row["messages"][0]["content"]
        _ = replace_source_smiles(base_user_text, orig_raw, args.image_mode)
        orig_img_path = row["images"][0] if args.image_mode == "real" else None
        states.append(
            {
                "id": row["id"],
                "task": row["task"],
                "instr_setting": row["instr_setting"],
                "orig_raw": orig_raw,
                "orig_can": orig_can,
                "orig_img_path": orig_img_path,
                "base_user_text": base_user_text,
                "cur_prompt_smiles": orig_raw,
                "cur_can": orig_can,
                "using_rendered_img": False,
                "history_can": {orig_can: 0},
                "terminated": False,
                "terminated_at": None,
                "fixed_point": False,
                "fixed_raw_pred": None,
                "fixed_can": None,
                "fixed_strict_tag": False,
                "fixed_hit_max": False,
                "steps": [],
            }
        )

    def decode_batch(items: list[tuple[str, Image.Image | None]]) -> list[tuple[str, bool]]:
        texts = [
            processor.apply_chat_template(
                build_chat_message(prompt, img),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for prompt, img in items
        ]
        imgs = [img for _, img in items] if args.image_mode == "real" else None
        inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda:0")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            generated = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                num_return_sequences=1,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
        suffixes = generated[:, inputs.input_ids.shape[1] :]
        decoded = processor.tokenizer.batch_decode(suffixes, skip_special_tokens=True)
        tok_lists = suffixes.tolist()
        out = []
        for text, toks in zip(decoded, tok_lists):
            stopped = any(tok in eos_ids for tok in toks)
            out.append((text.strip(), not stopped))
        return out

    def decode_with_oom_split(items: list[tuple[str, Image.Image | None]]) -> list[tuple[str, bool]]:
        try:
            return decode_batch(items)
        except torch.cuda.OutOfMemoryError:
            if len(items) == 1:
                raise
            torch.cuda.empty_cache()
            mid = len(items) // 2
            return decode_with_oom_split(items[:mid]) + decode_with_oom_split(items[mid:])

    render_cache: dict[str, Image.Image] = {}
    def get_step_image(st: dict, step: int) -> Image.Image | None:
        if args.image_mode == "none":
            return None
        if step == 1:
            with Image.open(st["orig_img_path"]) as im:
                return im.convert("RGB")
        smi = st["cur_prompt_smiles"]
        if smi not in render_cache:
            if len(render_cache) > 4096:
                render_cache.clear()
            render_cache[smi] = render_smiles_300(smi, size=(300, 300))
        return render_cache[smi]

    t0_all = time.monotonic()
    with torch.inference_mode():
        for step in range(1, args.steps + 1):
            t_step = time.monotonic()
            active_idx = [i for i, st in enumerate(states) if not st["terminated"] and not st["fixed_point"]]
            n_term = sum(1 for st in states if st["terminated"])
            n_fp = sum(1 for st in states if st["fixed_point"])
            decoded_map: dict[int, tuple[str, bool]] = {}

            for s in range(0, len(active_idx), args.batch_size):
                chunk = active_idx[s : s + args.batch_size]
                items = [
                    (
                        replace_source_smiles(states[i]["base_user_text"], states[i]["cur_prompt_smiles"], args.image_mode),
                        get_step_image(states[i], step),
                    )
                    for i in chunk
                ]
                res = decode_with_oom_split(items)
                for i, pair in zip(chunk, res):
                    decoded_map[i] = pair

            policy = f"greedy1_iter_step{step}_of_{args.steps}_{args.max_new_tokens}_tokens_img-{args.image_mode}"
            step_pred_path = args.output / f"step_{step}" / f"predictions_{args.rank}.jsonl"
            n_ok = n_inv = n_new_fp = n_cyc = 0
            with step_pred_path.open("x", encoding="utf-8", buffering=1) as fpred:
                for i, st in enumerate(states):
                    if st["terminated"]:
                        rec = {
                            "step": step,
                            "input_smiles": None,
                            "input_can": None,
                            "prediction": "",
                            "extracted_smiles": None,
                            "canonical_smiles": None,
                            "valid": False,
                            "strict_tag": False,
                            "hit_max_new_tokens": False,
                            "status": "terminated_after_invalid",
                            "is_copy_prev": False,
                            "is_copy_orig": False,
                            "is_cycle": False,
                            "cycle_back_to_step": None,
                        }
                    elif st["fixed_point"]:
                        rec = {
                            "step": step,
                            "input_smiles": st["cur_prompt_smiles"],
                            "input_can": st["cur_can"],
                            "prediction": st["fixed_raw_pred"],
                            "extracted_smiles": st["fixed_can"],
                            "canonical_smiles": st["fixed_can"],
                            "valid": True,
                            "strict_tag": st["fixed_strict_tag"],
                            "hit_max_new_tokens": st["fixed_hit_max"],
                            "status": "fixed_point_carry",
                            "is_copy_prev": True,
                            "is_copy_orig": st["fixed_can"] == st["orig_can"],
                            "is_cycle": False,
                            "cycle_back_to_step": None,
                        }
                    else:
                        raw_pred, hit_max = decoded_map[i]
                        in_raw = st["cur_prompt_smiles"]
                        in_can = st["cur_can"]
                        ext, pred_can, strict_tag = extract_smiles_official(raw_pred)
                        if pred_can is None:
                            st["terminated"] = True
                            st["terminated_at"] = step
                            n_inv += 1
                            rec = {
                                "step": step,
                                "input_smiles": in_raw,
                                "input_can": in_can,
                                "prediction": raw_pred,
                                "extracted_smiles": ext,
                                "canonical_smiles": None,
                                "valid": False,
                                "strict_tag": strict_tag,
                                "hit_max_new_tokens": hit_max,
                                "status": "invalid",
                                "is_copy_prev": False,
                                "is_copy_orig": False,
                                "is_cycle": False,
                                "cycle_back_to_step": None,
                            }
                        else:
                            is_copy_prev = pred_can == in_can
                            is_copy_orig = pred_can == st["orig_can"]
                            is_cycle = (not is_copy_prev) and (pred_can in st["history_can"])
                            cyc_step = st["history_can"][pred_can] if is_cycle else None
                            if is_cycle:
                                n_cyc += 1
                            if is_copy_prev:
                                status = "fixed_point"
                                n_new_fp += 1
                                # Only short-circuit deterministic greedy if exact prompt AND image source match
                                same_img = (args.image_mode == "none") or st["using_rendered_img"]
                                if pred_can == in_raw and same_img:
                                    st["fixed_point"] = True
                                    st["fixed_raw_pred"] = raw_pred
                                    st["fixed_can"] = pred_can
                                    st["fixed_strict_tag"] = strict_tag
                                    st["fixed_hit_max"] = hit_max
                            else:
                                status = "ok"
                                n_ok += 1
                            if pred_can not in st["history_can"]:
                                st["history_can"][pred_can] = step
                            st["cur_prompt_smiles"] = pred_can
                            st["cur_can"] = pred_can
                            st["using_rendered_img"] = (args.image_mode == "real")
                            rec = {
                                "step": step,
                                "input_smiles": in_raw,
                                "input_can": in_can,
                                "prediction": raw_pred,
                                "extracted_smiles": ext,
                                "canonical_smiles": pred_can,
                                "valid": True,
                                "strict_tag": strict_tag,
                                "hit_max_new_tokens": hit_max,
                                "status": status,
                                "is_copy_prev": is_copy_prev,
                                "is_copy_orig": is_copy_orig,
                                "is_cycle": is_cycle,
                                "cycle_back_to_step": cyc_step,
                            }
                    st["steps"].append(rec)
                    fpred.write(
                        json.dumps(
                            {
                                "id": st["id"],
                                "task_family": "optimize",
                                "task": st["task"],
                                "step": step,
                                "beam": 0,
                                "prediction": rec["prediction"],
                                "status": rec["status"],
                                "hit_max_new_tokens": rec["hit_max_new_tokens"],
                                "decode_policy": policy,
                                "image_mode": args.image_mode,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            print(
                json.dumps(
                    {
                        "rank": args.rank,
                        "image_mode": args.image_mode,
                        "step": step,
                        "decoded": len(active_idx),
                        "prev_terminated": n_term,
                        "prev_fixed_point": n_fp,
                        "ok": n_ok,
                        "new_invalid": n_inv,
                        "new_fixed_point": n_new_fp,
                        "cycles": n_cyc,
                        "step_sec": round(time.monotonic() - t_step, 1),
                    }
                ),
                flush=True,
            )

    with traj_path.open("x", encoding="utf-8") as ftraj:
        for st in states:
            ftraj.write(
                json.dumps(
                    {
                        "id": st["id"],
                        "task": st["task"],
                        "instr_setting": st["instr_setting"],
                        "source_smiles": st["orig_raw"],
                        "source_can": st["orig_can"],
                        "terminated_at": st["terminated_at"],
                        "steps": st["steps"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    print(
        json.dumps(
            {
                "rank": args.rank,
                "image_mode": args.image_mode,
                "status": "complete",
                "total_sec": round(time.monotonic() - t0_all, 1),
                "peak_vram_gb": round(peak_gb, 2),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
