#!/usr/bin/env bash
set -euo pipefail

# Plain Image+SMILES SFT for MuMOInstruct molecular optimization with Qwen3.5-4B (ms-swift).
# Automatically preserves TARGET_GLOBAL_BS=32 (23,290 steps/epoch) across 1, 2, 4, or 8 GPUs.

BASE_MODEL=${BASE_MODEL:-./models/qwen35_4b_cpt}
DATA_DIR=${DATA_DIR:-./data}
RUN_DIR=${RUN_DIR:-./runs/mumo-optimize-image-smiles}
SWIFT_BIN=${SWIFT_BIN:-swift}
PYTHON_BIN=${PYTHON_BIN:-python3}

TARGET_GLOBAL_BS=${TARGET_GLOBAL_BS:-32}
LR=${LR:-5e-5}
EPOCHS=${EPOCHS:-1}
MAX_LENGTH=${MAX_LENGTH:-1024}
SAVE_STEPS=${SAVE_STEPS:-2500}
EVAL_STEPS=${EVAL_STEPS:-2500}
LOGGING_STEPS=${LOGGING_STEPS:-50}

mkdir -p "$RUN_DIR/checkpoints"
exec > >(tee -a "$RUN_DIR/train.log") 2>&1

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
IFS=',' read -r -a devices <<<"$CUDA_VISIBLE_DEVICES"
export NPROC_PER_NODE=${#devices[@]}
export MASTER_PORT=${MASTER_PORT:-$("$PYTHON_BIN" -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1]); s.close()")}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

command -v "$SWIFT_BIN" >/dev/null 2>&1 || { echo "ERROR: '$SWIFT_BIN' not found in PATH. Install ms-swift first."; exit 1; }

if [ "$BASE_MODEL" = "./models/qwen35_4b_cpt" ] && [ ! -d "$BASE_MODEL" ]; then
  echo "ERROR: $BASE_MODEL not found. First merge the CPT LoRA onto Qwen/Qwen3.5-4B:"
  echo "  python scripts/prepare_base_model.py --out-dir $BASE_MODEL"
  exit 1
fi

if [ ! -f "$DATA_DIR/train.jsonl" ]; then
  echo "ERROR: $DATA_DIR/train.jsonl not found. Run: python scripts/download_dataset.py --out-dir $DATA_DIR"
  exit 1
fi

VAL_FILE="$DATA_DIR/valid_2048.jsonl"
[ -f "$VAL_FILE" ] || VAL_FILE="$DATA_DIR/valid.jsonl"

latest_ckpt() {
  find "$RUN_DIR/checkpoints" -mindepth 2 -maxdepth 2 -type d -name 'checkpoint-*' 2>/dev/null \
    | awk -F'checkpoint-' '{print $NF "\t" $0}' | sort -n | tail -1 | cut -f2
}

DONE_MARK="$RUN_DIR/checkpoints/TRAIN_COMPLETE"
# Fallback ladder of (per_device_bs, grad_ckpt). grad_accum is computed dynamically to keep global_bs == TARGET_GLOBAL_BS.
LADDERS=("4 false" "4 true" "2 true" "1 true")
attempt=0

for ladder in "${LADDERS[@]}"; do
  [ -f "$DONE_MARK" ] && { echo "TRAIN_ALREADY_COMPLETE"; break; }
  read -r PER_DEVICE_BS GRAD_CKPT <<<"$ladder"
  DENOM=$((NPROC_PER_NODE * PER_DEVICE_BS))
  GRAD_ACCUM=$(( (TARGET_GLOBAL_BS + DENOM - 1) / DENOM ))
  [ "$GRAD_ACCUM" -lt 1 ] && GRAD_ACCUM=1
  EFFECTIVE_BS=$((NPROC_PER_NODE * PER_DEVICE_BS * GRAD_ACCUM))

  RESUME=$(latest_ckpt)
  RESUME_ARGS=()
  [ -n "$RESUME" ] && RESUME_ARGS=(--adapters "$RESUME" --resume_from_checkpoint "$RESUME")
  attempt=$((attempt + 1))
  ATTEMPT_LOG="$RUN_DIR/train_attempt_${attempt}_bs${PER_DEVICE_BS}_ga${GRAD_ACCUM}_ckpt${GRAD_CKPT}.log"
  echo "[$(date -Is)] START_TRAIN attempt=$attempt gpus=$NPROC_PER_NODE bs=$PER_DEVICE_BS ga=$GRAD_ACCUM eff_bs=$EFFECTIVE_BS grad_ckpt=$GRAD_CKPT base=$BASE_MODEL resume=${RESUME:-none}"

  set +e
  "$SWIFT_BIN" sft \
    --model "$BASE_MODEL" \
    --model_type qwen3_5 \
    --template qwen3_5 \
    --enable_thinking false \
    --tuner_type lora \
    --lora_rank 64 \
    --lora_alpha 128 \
    --lora_dropout 0.05 \
    --target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --freeze_vit true \
    --freeze_aligner true \
    --freeze_llm false \
    --dataset "$DATA_DIR/train.jsonl" \
    --val_dataset "$VAL_FILE" \
    --output_dir "$RUN_DIR/checkpoints" \
    --num_train_epochs "$EPOCHS" \
    "${RESUME_ARGS[@]}" \
    --per_device_train_batch_size "$PER_DEVICE_BS" \
    --per_device_eval_batch_size 8 \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --learning_rate "$LR" \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --weight_decay 0.1 \
    --adam_beta2 0.95 \
    --max_length "$MAX_LENGTH" \
    --truncation_strategy delete \
    --bf16 true \
    --gradient_checkpointing "$GRAD_CKPT" \
    --ddp_find_unused_parameters false \
    --logging_steps "$LOGGING_STEPS" \
    --eval_strategy steps \
    --eval_steps "$EVAL_STEPS" \
    --save_strategy steps \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit 3 \
    --dataloader_num_workers 4 \
    --dataset_num_proc 8 \
    --report_to none \
    --seed 42 \
    --data_seed 42 >"$ATTEMPT_LOG" 2>&1
  status=$?
  set -e
  echo "[$(date -Is)] TRAIN_ATTEMPT_EXIT=$status"
  if [ "$status" -eq 0 ]; then
    latest_ckpt > "$DONE_MARK"
    break
  fi
  if ! grep -qi "out of memory" "$ATTEMPT_LOG"; then
    tail -n 60 "$ATTEMPT_LOG"
    exit 1
  fi
  echo "OOM_FALLBACK from bs=$PER_DEVICE_BS ga=$GRAD_ACCUM grad_ckpt=$GRAD_CKPT"
done

[ -f "$DONE_MARK" ] || { echo "ERROR: training did not complete"; exit 1; }
echo "[$(date -Is)] TRAIN_DONE CKPT=$(cat "$DONE_MARK")"
