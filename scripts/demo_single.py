#!/usr/bin/env python3
"""Single-molecule optimization demo: renders a 300x300 RDKit PNG from SMILES
and formats the exact prompt template used in training/evaluation."""
from __future__ import annotations

import argparse
from io import BytesIO

import torch
from PIL import Image
from peft import PeftModel
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D
from transformers import AutoModelForImageTextToText, AutoProcessor

DEFAULT_BASE = "Qwen/Qwen3.5-4B"
DEFAULT_CPT_LORA = "COBB2035-Final/Qwen3.5-4B-CPT"
DEFAULT_ADAPTER = "COBB2035-Final/molecular-optimization"


def render_smiles(smiles: str, size: tuple[int, int] = (300, 300)) -> tuple[str, Image.Image]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid source SMILES: {smiles!r}")
    can = Chem.MolToSmiles(mol)
    mol = Chem.MolFromSmiles(can)
    prepared = Draw._prepareMol(mol, drawOptions=None)
    drawer = rdMolDraw2D.MolDraw2DCairo(*size)
    drawer.drawOptions().prepareMolsBeforeDrawing = False
    drawer.DrawMolecule(prepared, legend="", highlightAtoms=[])
    drawer.FinishDrawing()
    img = Image.open(BytesIO(drawer.GetDrawingText())).convert("RGB")
    return can, img


def build_user_messages(can_smi: str, objectives: str, img: Image.Image) -> list[dict]:
    """Matches the exact `<OPTIMIZE>\\n<image>\\nSource SMILES: ...` layout of train.jsonl / test.jsonl."""
    raw_content = (
        f"<OPTIMIZE>\n"
        f"<image>\n"
        f"Source SMILES: {can_smi}\n"
        f"Modify the reference molecule shown in the image while keeping structural changes as minimal as possible.\n"
        f"Objectives: {objectives}.\n"
        f"Return only a valid target SMILES enclosed in <SMILES> and </SMILES> tags."
    )
    content = []
    for idx, piece in enumerate(raw_content.split("<image>")):
        if idx:
            content.append({"type": "image", "image": img})
        if piece:
            content.append({"type": "text", "text": piece})
    return [{"role": "user", "content": content}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smiles", required=True, help="Input source SMILES")
    parser.add_argument(
        "--objectives",
        default="increase BBBP, increase penalized logP, and increase QED",
        help="Optimization objective phrase",
    )
    parser.add_argument("--base", default=DEFAULT_BASE, help="Base HF ID or local model path")
    parser.add_argument(
        "--cpt-lora",
        default=DEFAULT_CPT_LORA,
        help="CPT PEFT LoRA HF ID or local path to merge first (pass '' if --base is already merged)",
    )
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER, help="Optimization LoRA HF ID or local path")
    parser.add_argument("--beams", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    can_smi, img = render_smiles(args.smiles)
    messages = build_user_messages(can_smi, args.objectives, img)

    processor = AutoProcessor.from_pretrained(args.base)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    )
    if args.cpt_lora:
        model = PeftModel.from_pretrained(model, args.cpt_lora).merge_and_unload()
        for attr in ("peft_config", "_hf_peft_config_loaded"):
            if hasattr(model, attr):
                delattr(model, attr)
    model = PeftModel.from_pretrained(model, args.adapter).eval()

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = processor(text=[text], images=[img], return_tensors="pt").to(model.device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(
            **inputs,
            do_sample=False,
            num_beams=args.beams,
            num_return_sequences=args.beams,
            max_new_tokens=args.max_new_tokens,
            use_cache=True,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
    decoded = processor.tokenizer.batch_decode(out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
    print(f"Source SMILES: {can_smi}")
    for i, s in enumerate(decoded):
        print(f"[{i}] {s.strip()}")


if __name__ == "__main__":
    main()
