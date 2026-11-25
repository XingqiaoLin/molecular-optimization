# molecular-optimization

Plain `Image + SMILES` multimodal Supervised Fine-Tuning (SFT), inference, and evaluation codebase for multi-objective molecular optimization with **Qwen3.5-4B** (`ms-swift`, non-thinking mode).

## Hosted Resources on Hugging Face (Private Organization: `COBB2035-Final`)

| Resource | Hugging Face Repo | Description |
| --- | --- | --- |
| **CPT PEFT LoRA** | [`COBB2035-Final/Qwen3.5-4B-CPT`](https://huggingface.co/COBB2035-Final/Qwen3.5-4B-CPT) | Continual Pre-Trained PEFT LoRA adapter (`r=64, alpha=128`, ~210 MiB) on `Qwen/Qwen3.5-4B` |
| **Optimization LoRA (`checkpoint-23290`)** | [`COBB2035-Final/molecular-optimization`](https://huggingface.co/COBB2035-Final/molecular-optimization) | 1-epoch (`23,290` steps) SFT LoRA adapter (`r=64, alpha=128`) |
| **SFT + Test Dataset** | [`COBB2035-Final/molecular-optimization` (dataset)](https://huggingface.co/datasets/COBB2035-Final/molecular-optimization) | `745,260` train / `82,837` valid / `2,048` val subset / `44,318` test + `192,996` RDKit PNGs + `csv/{train,val,test}.csv` |

---

## Verified Benchmark Results (`checkpoint-23290`)

### Clean Test Set (`n = 44,318`, greedy@1)
- **Validity**: `96.10%`
- **Objective Success**: **`49.78%`** (`seen`: `52.88%`, `unseen`: `46.67%`)
- **Mean Morgan Tanimoto Similarity (valid)**: `0.6399`
- **Strict `<SMILES>...</SMILES>` Tag Rate**: `99.90%`

### 5 IND `seen` Tasks (`n = 2,496`, `beam=20` best-of-20)
| Model | BDP | BDQ | BPQ | DPQ | BDPQ | 5-Task Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GeLLM3O-P(4) Mistral | `81.4%` | `82.6%` | `96.2%` | `66.6%` | `57.4%` | `76.8%` |
| **Ours (`checkpoint-23290`)** | **`94.0%`** | **`95.4%`** | **`98.8%`** | **`82.6%`** | **`71.3%`** | **`88.4%`** |

---

## 1. Environment Setup & Hugging Face Login

Tested on Python 3.10, PyTorch `2.10.0`, `ms-swift==4.0.4`, `peft==0.18.1`, `transformers==5.6.0.dev0` (Qwen3.5 support):

```bash
git clone https://github.com/XingqiaoLin/molecular-optimization.git
cd molecular-optimization

pip install -r requirements.txt
# If your PyPI transformers version does not yet include qwen3_5:
# pip install --upgrade "git+https://github.com/huggingface/transformers.git"

# Required to access private COBB2035-Final repos:
huggingface-cli login
```

---

## 2. Download & Prepare Dataset from Hugging Face

Downloads `COBB2035-Final/molecular-optimization`, extracts `images_0..3.tar`, resolves local absolute image paths, and verifies exact split row counts and PNG files:

```bash
python scripts/download_dataset.py --out-dir ./data
```

---

## 3. Prepare CPT Base Model & Run Plain Image+SMILES SFT

First merge the CPT PEFT LoRA (`COBB2035-Final/Qwen3.5-4B-CPT`) onto official `Qwen/Qwen3.5-4B` locally into `./models/qwen35_4b_cpt`:

```bash
python scripts/prepare_base_model.py \
  --base Qwen/Qwen3.5-4B \
  --cpt-lora COBB2035-Final/Qwen3.5-4B-CPT \
  --out-dir ./models/qwen35_4b_cpt
```

Then run `scripts/train_sft.sh`, which defaults to `BASE_MODEL=./models/qwen35_4b_cpt` and automatically computes `gradient_accumulation_steps` to maintain **`global_batch_size = 32`** (`23,290` steps/epoch) across `1`, `2`, `4`, or `8` GPUs, with automatic OOM fallback and checkpoint resume:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
BASE_MODEL=./models/qwen35_4b_cpt \
DATA_DIR=./data \
RUN_DIR=./runs/mumo-opt-sft \
bash scripts/train_sft.sh
```

---

## 4. Inference & Evaluation

All inference scripts default to `--base Qwen/Qwen3.5-4B --cpt-lora COBB2035-Final/Qwen3.5-4B-CPT --adapter COBB2035-Final/molecular-optimization` (merging the CPT LoRA on the fly). If you already ran `prepare_base_model.py`, pass `--base ./models/qwen35_4b_cpt --cpt-lora ""` instead.

### A. Single-Molecule Quick Demo (auto-renders 300×300 RDKit PNG)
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
    --cpt-lora COBB2035-Final/Qwen3.5-4B-CPT \
    --adapter COBB2035-Final/molecular-optimization \
    --data ./data/test.jsonl \
    --output ./runs/eval_greedy \
    --rank $i --world 4 --batch-size 16 &
done
wait

# Verify validity, tag formatting, Tanimoto similarity, and Murcko scaffold retention:
python scripts/verify_outputs.py --data ./data/test.jsonl --predictions ./runs/eval_greedy
```

### C. 5 IND Tasks `beam=20` Inference & Full Oracle Evaluation (`2,496` rows)

**Step 1 — Generate 20 beam candidates per molecule (4-GPU sharded):**
```bash
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python scripts/infer_beam20.py \
    --base Qwen/Qwen3.5-4B \
    --cpt-lora COBB2035-Final/Qwen3.5-4B-CPT \
    --adapter COBB2035-Final/molecular-optimization \
    --data ./data/test.jsonl \
    --output ./runs/eval_beam20/preds \
    --rank $i --world 4 --batch-size 16 --beams 20 --setting seen &
done
wait
```

**Step 2 — Run parallel 6-property oracle scoring (in an isolated oracle environment):**
```bash
# One-time setup: clone GeLLMO reference oracle assets and create an isolated oracle env
git clone https://github.com/ninglab/GeLLMO.git third_party/GeLLMO
# conda create -n mumo_oracle python=3.10 -y && conda activate mumo_oracle
# pip install -r requirements-oracle.txt

python scripts/parallel_oracles.py \
  --gellmo-dir ./third_party/GeLLMO \
  --data ./data/test.jsonl \
  --predictions ./runs/eval_beam20/preds \
  --output ./runs/eval_beam20/oracles.json \
  --workers 16 --gpus "0,1,2,3" --batch-size 128
```

**Step 3 — Compute 5-task IND `best-of-20` Success Rate:**
```bash
python scripts/score_ind_tasks.py \
  --data ./data/test.jsonl \
  --predictions ./runs/eval_beam20/preds \
  --oracles ./runs/eval_beam20/oracles.json \
  --output ./runs/eval_beam20/ind_metrics.json \
  --setting seen --raw \
  --label "checkpoint-23290 beam20 best-of-20"
```
