#!/bin/bash
#SBATCH --partition=test_gpu,dept_gpu,any_gpu
#SBATCH --constraint=RTXPRO6000|L40|A100|RTXPRO4000|A4500|RTX4000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=/net/dali/home/mscbio/xil673/COBB2035-Final/work/logs/%x_%A_%a.log
set -euo pipefail
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

RANK=${SLURM_ARRAY_TASK_ID}
hostname
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
echo "GPU=$GPU_NAME VRAM_MB=$VRAM_MB RLIMIT_AS=$(ulimit -v)"
echo "ARM=$ARM MODE=$MODE BEAMS=$BEAMS RANK=$RANK/$WORLD OUT=$OUT"

if [ "$VRAM_MB" -ge 80000 ]; then
    case "$BEAMS" in
        20) BS=8 ;;
        40) BS=4 ;;
        60) BS=3 ;;
        80) BS=2 ;;
        *)  BS=2 ;;
    esac
elif [ "$VRAM_MB" -ge 38000 ]; then
    case "$BEAMS" in
        20) BS=6 ;;
        40) BS=3 ;;
        60) BS=2 ;;
        80) BS=1 ;;
        *)  BS=1 ;;
    esac
else
    case "$BEAMS" in
        20) BS=2 ;;
        *)  BS=1 ;;
    esac
fi
echo "Selected batch_size=$BS (with OOM auto-split & --resume)"

~/miniconda3/envs/mol_opt/bin/python ~/molecular-optimization/scripts/iter_beam/infer_beam_smiles.py \
    --base "$MODEL" \
    --image-mode "$MODE" \
    --data "$DATA" \
    --output "$OUT" \
    --rank "$RANK" --world "$WORLD" \
    --beams "$BEAMS" \
    --batch-size "$BS" \
    --max-new-tokens 256 \
    --setting seen \
    --resume \
    --log-every 20

echo "SHARD_DONE_${ARM}_B${BEAMS}_R${RANK}"
