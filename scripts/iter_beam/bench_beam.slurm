#!/bin/bash
#SBATCH --job-name=molopt_bench
#SBATCH --partition=test_gpu,dept_gpu,any_gpu
#SBATCH --constraint=RTXPRO6000|L40|A100|RTXPRO4000|A4500|RTX4000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=/net/dali/home/mscbio/xil673/COBB2035-Final/work/logs/%x_%j.log
set -euo pipefail
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "RLIMIT_AS=$(ulimit -v)"

~/miniconda3/envs/mol_opt/bin/python - <<'PY'
import json, os, re, time
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

RDLogger.DisableLog("rdApp.*")
work = Path(os.path.expanduser("~/COBB2035-Final/work"))
m_real = os.path.expanduser("~/COBB2035-Final/models/qwen35_4b_cpt_opt_merged")
m_ni   = os.path.expanduser("~/COBB2035-Final/models/qwen35_4b_cpt_noimage_merged")
base_p = os.path.expanduser("~/COBB2035-Final/models/Qwen3.5-4B")
cpt_p  = os.path.expanduser("~/COBB2035-Final/models/Qwen3.5-4B-CPT")
opt_p  = os.path.expanduser("~/COBB2035-Final/models/molecular-optimization")
ni_p   = os.path.expanduser("~/COBB2035-Final/models/molecular-optimization/noimage")

# 10 rows (2 per IND task)
cnt = {}; real_rows = []
with (work / "test_ind_real.jsonl").open() as f:
    for line in f:
        r = json.loads(line)
        t = r["task"]
        if cnt.get(t, 0) < 2:
            cnt[t] = cnt.get(t, 0) + 1
            real_rows.append(r)
        if len(real_rows) == 10: break
ids = {r["id"] for r in real_rows}
none_map = {}
with (work / "test_noimage.jsonl").open() as f:
    for line in f:
        r = json.loads(line)
        if r["id"] in ids:
            none_map[r["id"]] = r
none_rows = [none_map[r["id"]] for r in real_rows]

# Renderer check
with Image.open(real_rows[0]["images"][0]) as im:
    a0 = np.array(im.convert("RGB"))
mol = Chem.MolFromSmiles(Chem.MolToSmiles(Chem.MolFromSmiles(real_rows[0]["source_smiles"])))
prep = Draw._prepareMol(mol, drawOptions=None)
dr = rdMolDraw2D.MolDraw2DCairo(300, 300)
dr.drawOptions().prepareMolsBeforeDrawing = False
dr.DrawMolecule(prep, legend="", highlightAtoms=[])
dr.FinishDrawing()
a1 = np.array(Image.open(BytesIO(dr.GetDrawingText())).convert("RGB"))
print("PNG check:", a0.shape, a1.shape, "mean_abs_diff:", round(float(np.abs(a0.astype(float)-a1.astype(float)).mean()), 4), flush=True)

TAG_RE = re.compile(r"<SMILES>\s*(.*?)\s*</SMILES>", re.S)
STRICT_RE = re.compile(r"^<SMILES>[^<\s]+</SMILES>$")
def stats(preds, srcs):
    v = st = cp = 0
    for p, s in zip(preds, srcs):
        p = p.strip()
        if STRICT_RE.match(p): st += 1
        m = TAG_RE.fullmatch(p)
        mm = Chem.MolFromSmiles(m.group(1) if m else p)
        if mm is not None:
            v += 1
            if Chem.MolToSmiles(mm) == Chem.MolToSmiles(Chem.MolFromSmiles(s)): cp += 1
    return f"valid={v}/{len(preds)} strict={st}/{len(preds)} copy={cp}"

def mk(proc, batch, mode):
    texts, imgs = [], []
    for r in batch:
        if mode == "none":
            msg = [{"role":"user","content":[{"type":"text","text":r["messages"][0]["content"]}]}]
        else:
            im = Image.open(r["images"][0]).convert("RGB"); imgs.append(im)
            content = []
            for idx, pc in enumerate(r["messages"][0]["content"].split("<image>")):
                if idx: content.append({"type":"image","image":im})
                if pc: content.append({"type":"text","text":pc})
            msg = [{"role":"user","content":content}]
        texts.append(proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    return proc(text=texts, images=imgs if mode=="real" else None, padding=True, return_tensors="pt").to("cuda:0")

proc = AutoProcessor.from_pretrained(m_real)
proc.tokenizer.padding_side = "left"

# Bench img_ckpt_merged (real & none)
model = AutoModelForImageTextToText.from_pretrained(m_real, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa").eval()
with torch.inference_mode():
    g_real_merged = {}
    for mode, rl in [("real", real_rows), ("none", none_rows)]:
        torch.cuda.reset_peak_memory_stats(); t0 = time.monotonic()
        inp = mk(proc, rl, mode)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(**inp, do_sample=False, num_beams=1, max_new_tokens=256, use_cache=True, pad_token_id=proc.tokenizer.pad_token_id)
        dec = [s.strip() for s in proc.tokenizer.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)]
        dt = time.monotonic() - t0
        g_real_merged[mode] = dec
        print(f"GREEDY img_ckpt mode={mode} seq={inp.input_ids.shape[1]} dt={dt:.2f}s ({len(rl)/dt:.2f} mol/s) vram={torch.cuda.max_memory_allocated()/1e9:.2f}G {stats(dec,[r['source_smiles'] for r in rl])}", flush=True)
    for mode, rl in [("none", none_rows), ("real", real_rows)]:
        for beams, bs in [(20, 4), (20, 2), (40, 2), (40, 1), (60, 1), (80, 1)]:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t0 = time.monotonic()
            b = rl[:bs]
            try:
                inp = mk(proc, b, mode)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    gen = model.generate(**inp, do_sample=False, num_beams=beams, num_return_sequences=beams, max_new_tokens=256, use_cache=True, pad_token_id=proc.tokenizer.pad_token_id)
                dec = [s.strip() for s in proc.tokenizer.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)]
                dt = time.monotonic() - t0
                print(f"BENCH img_ckpt mode={mode:4s} B={beams:2d} bs={bs} dt={dt:5.2f}s ({bs/dt:.3f} mol/s) vram={torch.cuda.max_memory_allocated()/1e9:5.2f}G {stats(dec,[r['source_smiles'] for r in b for _ in range(beams)])}", flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"BENCH img_ckpt mode={mode:4s} B={beams:2d} bs={bs} OOM", flush=True)

    # Check noimage merged
    del model; torch.cuda.empty_cache()
    model = AutoModelForImageTextToText.from_pretrained(m_ni, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa").eval()
    inp = mk(proc, none_rows, "none")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        gen = model.generate(**inp, do_sample=False, num_beams=1, max_new_tokens=256, use_cache=True, pad_token_id=proc.tokenizer.pad_token_id)
    g_ni_merged = [s.strip() for s in proc.tokenizer.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)]
    print(f"GREEDY noimage_ckpt mode=none {stats(g_ni_merged,[r['source_smiles'] for r in none_rows])}", flush=True)

    # Equiv vs unmerged PEFT for both adapters
    del model; torch.cuda.empty_cache()
    mb = AutoModelForImageTextToText.from_pretrained(base_p, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa")
    mb = PeftModel.from_pretrained(mb, cpt_p).merge_and_unload()
    for a in ("peft_config","_hf_peft_config_loaded"):
        mb.__dict__.pop(a, None)
    mp = PeftModel.from_pretrained(mb, opt_p).eval()
    for mode, rl in [("real", real_rows), ("none", none_rows)]:
        inp = mk(proc, rl, mode)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = mp.generate(**inp, do_sample=False, num_beams=1, max_new_tokens=256, use_cache=True, pad_token_id=proc.tokenizer.pad_token_id)
        dec = [s.strip() for s in proc.tokenizer.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)]
        print(f"EQUIV img_ckpt mode={mode}: {sum(a==b for a,b in zip(dec,g_real_merged[mode]))}/10 exact", flush=True)
    del mp, mb; torch.cuda.empty_cache()
    mb = AutoModelForImageTextToText.from_pretrained(base_p, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa")
    mb = PeftModel.from_pretrained(mb, cpt_p).merge_and_unload()
    for a in ("peft_config","_hf_peft_config_loaded"):
        mb.__dict__.pop(a, None)
    mp = PeftModel.from_pretrained(mb, ni_p).eval()
    inp = mk(proc, none_rows, "none")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        gen = mp.generate(**inp, do_sample=False, num_beams=1, max_new_tokens=256, use_cache=True, pad_token_id=proc.tokenizer.pad_token_id)
    dec = [s.strip() for s in proc.tokenizer.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)]
    print(f"EQUIV noimage_ckpt mode=none: {sum(a==b for a,b in zip(dec,g_ni_merged))}/10 exact", flush=True)
PY
echo "BENCH_ALL_DONE"
