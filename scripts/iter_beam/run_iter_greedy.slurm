#!/bin/bash
#SBATCH --partition=test_gpu,dept_gpu,any_gpu
#SBATCH --constraint=RTXPRO6000|L40|A100|RTXPRO4000|A4500|RTX4000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/net/dali/home/mscbio/xil673/COBB2035-Final/work/logs/%x_%j.log
set -euo pipefail
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

hostname
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
echo "GPU=$GPU_NAME VRAM_MB=$VRAM_MB RLIMIT_AS=$(ulimit -v)"
echo "ARM=$ARM MODEL=$MODEL MODE=$MODE DATA=$DATA OUT=$OUT"

if [ "$VRAM_MB" -ge 80000 ]; then
    BS=64
elif [ "$VRAM_MB" -ge 38000 ]; then
    BS=32
else
    BS=16
fi
echo "Using batch_size=$BS"
rm -rf "$OUT"
~/miniconda3/envs/mol_opt/bin/python ~/molecular-optimization/scripts/iter_beam/infer_iterative_greedy.py \
    --base "$MODEL" \
    --image-mode "$MODE" \
    --data "$DATA" \
    --output "$OUT" \
    --steps 4 \
    --rank 0 --world 1 \
    --batch-size "$BS" \
    --setting seen
echo "ITER_DONE_${ARM}"
