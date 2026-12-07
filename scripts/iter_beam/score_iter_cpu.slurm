#!/bin/bash
#SBATCH --job-name=orc_iter
#SBATCH --partition=dept_cpu,any_cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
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
        "$ROOT/runs/noimage_ckpt_none/iter_greedy/step_1" \
        "$ROOT/runs/noimage_ckpt_none/iter_greedy/step_2" \
        "$ROOT/runs/noimage_ckpt_none/iter_greedy/step_3" \
        "$ROOT/runs/noimage_ckpt_none/iter_greedy/step_4" \
        "$ROOT/runs/img_ckpt_real/iter_greedy/step_1" \
        "$ROOT/runs/img_ckpt_real/iter_greedy/step_2" \
        "$ROOT/runs/img_ckpt_real/iter_greedy/step_3" \
        "$ROOT/runs/img_ckpt_real/iter_greedy/step_4" \
        "$ROOT/runs/img_ckpt_none/iter_greedy/step_1" \
        "$ROOT/runs/img_ckpt_none/iter_greedy/step_2" \
        "$ROOT/runs/img_ckpt_none/iter_greedy/step_3" \
        "$ROOT/runs/img_ckpt_none/iter_greedy/step_4" \
    --output "$ROOT/oracles_unified.json" \
    --workers 8 --threads-per-worker 2 --gpus "" --batch-size 256

"$PY" "$SC/analyze_iter_beam.py" \
    --data "$ROOT/test.jsonl" \
    --oracles "$ROOT/oracles_unified.json" \
    --runs-root "$ROOT/runs" \
    --arms noimage_ckpt_none img_ckpt_real img_ckpt_none \
    --beams 20 40 60 80 \
    --iter-steps 4 \
    --out-dir "$ROOT/results/iter_only"

echo "ORC_ITER_ALL_DONE"
