#!/bin/bash
#SBATCH --job-name=molopt_mrg_ni
#SBATCH --partition=dept_cpu,any_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/net/dali/home/mscbio/xil673/COBB2035-Final/work/logs/%x_%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
MERGED=~/COBB2035-Final/models/qwen35_4b_cpt_noimage_merged
if [ ! -f "$MERGED/model.safetensors.index.json" ] && [ ! -f "$MERGED/model.safetensors" ]; then
    ~/miniconda3/envs/mol_opt/bin/python ~/molecular-optimization/scripts/iter_beam/merge_full_model.py \
        --base ~/COBB2035-Final/models/Qwen3.5-4B \
        --cpt-lora ~/COBB2035-Final/models/Qwen3.5-4B-CPT \
        --opt-lora ~/COBB2035-Final/models/molecular-optimization/noimage \
        --out-dir "$MERGED"
fi
du -sh "$MERGED"
ls -lh "$MERGED"
