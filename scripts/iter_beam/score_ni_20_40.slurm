#!/bin/bash
#SBATCH --job-name=orc_ni2040
#SBATCH --partition=dept_cpu,any_cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/net/dali/home/mscbio/xil673/COBB2035-Final/work/logs/%x_%j.log
set -euo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1

PY=~/miniconda3/envs/mumo_oracle/bin/python
ROOT=~/COBB2035-Final/work
SC=~/molecular-optimization/scripts/iter_beam

"$PY" "$SC/score_oracles_parallel.py" \
    --gellmo-dir ~/molecular-optimization/third_party/GeLLMO \
    --data "$ROOT/test.jsonl" \
    --predictions \
        "$ROOT/runs/noimage_ckpt_none/beam20" \
        "$ROOT/runs/noimage_ckpt_none/beam40" \
    --output "$ROOT/oracles_unified.json" \
    --workers 16 --threads-per-worker 2 --gpus "" --batch-size 256
echo "ORC_NI2040_DONE"
