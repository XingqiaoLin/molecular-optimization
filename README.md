# MuMO-Image-SMILES-SFT

Plain `Image + SMILES` multimodal Supervised Fine-Tuning (SFT) and inference codebase for multi-objective molecular optimization with **Qwen3.5-4B** (`ms-swift`, non-thinking mode).

## Hosted Resources on Hugging Face

| Resource | Hugging Face Repo | Description |
| --- | --- | --- |
| **Trained LoRA (`checkpoint-23290`)** | [`Xingqiao-2002/Qwen3.5-4B-MuMO-Opt-ckpt23290`](https://huggingface.co/Xingqiao-2002/Qwen3.5-4B-MuMO-Opt-ckpt23290) | 1-epoch (`23,290` steps) LoRA adapter (`r=64, alpha=128`) |
| **SFT + Test Dataset** | [`Xingqiao-2002/MuMOInstruct-Image-SMILES-Opt`](https://huggingface.co/Xingqiao-2002/MuMOInstruct-Image-SMILES-Opt) | `745,260` train / `82,837` valid / `2,048` val subset / `44,318` test + `192,996` RDKit PNGs |

---

## Verified Benchmark Results (`checkpoint-23290`)

### Clean Test Set (`n = 44,318`, greedy@1)
- **Validity**: `96.10%`
- **Objective Success (strict two-decimal)**: **`49.78%`** (`seen`: `52.88%`, `unseen`: `46.67%`)
- **Mean Morgan Tanimoto Similarity (valid)**: `0.6399`
- **Strict `<SMILES>...</SMILES>` Tag Rate**: `99.90%`

### 5 IND `seen` Tasks (`n = 2,496`, `beam=20` best-of-20)
| Criterion | BDP | BDQ | BPQ | DPQ | BDPQ | 5-Task Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw** | `94.0%` | `95.4%` | `98.8%` | `82.6%` | `71.3%` | **`88.4%`** |
| **Two-decimal** | `85.4%` | `90.2%` | `98.6%` | `65.3%` | `57.5%` | **`79.4%`** |

---

## 1. Environment Setup

Tested on Python 3.10+, PyTorch 2.x (CUDA BF16), `ms-swift >= 4.0`, and `transformers` with Qwen3.5 support:

```bash
git clone https://github.com/XingqiaoLin/MuMO-Image-SMILES-SFT.git
cd MuMO-Image-SMILES-SFT

pip install -r requirements.txt
```

> **Note on `transformers` for Qwen3.5**: Qwen3.5 requires a recent `transformers` release supporting `qwen3_5` (e.g., `transformers>=5.0` or `pip install git+https://github.com/huggingface/transformers.git`).

---

## 2. Download & Prepare Dataset from Hugging Face

This downloads `Xingqiao-2002/MuMOInstruct-Image-SMILES-Opt`, extracts the 4 image tar shards (`images_0..3.tar`), and writes local ready-to-train `train.jsonl`, `valid.jsonl`, `valid_2048.jsonl`, and `test.jsonl` with resolved local image paths:

```bash
python scripts/download_dataset.py --out-dir ./data
```

---

## 3. Run Plain Image+SMILES SFT

By default, `scripts/train_sft.sh` reproduces the exact 1-epoch (`23,290` steps, global batch size `32`) training recipe starting from `Qwen/Qwen3.5-4B` (or override `BASE_MODEL=/path/to/your_qwen3_5_base` if starting from an OCR-adapted base model) on 4 GPUs (with automatic OOM fallback & checkpoint resume):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
DATA_DIR=./data \
RUN_DIR=./runs/exp03-mumo-opt-sft \
bash scripts/train_sft.sh
```

Override `BASE_MODEL`, `CUDA_VISIBLE_DEVICES`, `LR`, or `EPOCHS` via environment variables as needed:
```bash
# Example: 1-GPU run (adjusts grad_accum automatically via OOM ladder or manual override)
CUDA_VISIBLE_DEVICES=0 DATA_DIR=./data RUN_DIR=./runs/single_gpu bash scripts/train_sft.sh
```

---

## 4. Inference with `checkpoint-23290`

### A. Single-Molecule Quick Demo (renders 2D image via RDKit automatically)
```bash
python scripts/demo_single.py \
  --smiles "COc1ccc(CCNC(=O)c2ccccc2)cc1" \
  --objectives "increase BBBP, increase penalized logP, and increase QED"
```

### B. Full Clean Test Greedy Inference (`44,318` rows, 4-GPU sharded)
```bash
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python scripts/infer_greedy.py \
    --base Qwen/Qwen3.5-4B \
    --adapter Xingqiao-2002/Qwen3.5-4B-MuMO-Opt-ckpt23290 \
    --data ./data/test.jsonl \
    --output ./runs/eval_greedy \
    --rank $i --world 4 --batch-size 16 &
done
wait
```

### C. 5 IND Tasks `beam=20` Inference (`2,496` rows, 4-GPU sharded)
```bash
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python scripts/infer_beam20.py \
    --base Qwen/Qwen3.5-4B \
    --adapter Xingqiao-2002/Qwen3.5-4B-MuMO-Opt-ckpt23290 \
    --data ./data/test.jsonl \
    --output ./runs/eval_beam20 \
    --rank $i --world 4 --batch-size 16 --beams 20 --setting seen &
done
wait
```
