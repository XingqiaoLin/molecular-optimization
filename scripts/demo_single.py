#!/usr/bin/env python3
"""Single-molecule optimization demo: renders a 300x300 RDKit PNG from SMILES and queries checkpoint-23290."""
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
DEFAULT_ADAPTER = "Xingqiao-2002/Qwen3.5-4B-MuMO-Opt-ckpt23290"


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smiles", required=True, help="Input source SMILES")
    parser.add_argument(
        "--objectives",
        default="increase BBBP, increase penalized logP, and increase QED",
        help="Optimization objective phrase",
    )
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER)
    parser.add_argument("--beams", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    can_smi, img = render_smiles(args.smiles)
    prompt_text = (
        f"<OPTIMIZE>\n"
        f"Source SMILES: {can_smi}\n"
        f"Modify the reference molecule shown in the image while keeping structural changes as minimal as possible.\n"
        f"Objectives: {args.objectives}.\n"
        f"Return only a valid target SMILES enclosed in <SMILES> and </SMILES> tags."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "<OPTIMIZE>\n"},
                {"type": "image", "image": img},
                {"type": "text", "text": prompt_text.split("<OPTIMIZE>\n", 1)[1]},
            ],
        }
    ]

    processor = AutoProcessor.from_pretrained(args.base)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    )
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
