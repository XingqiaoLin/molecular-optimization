#!/usr/bin/env bash
set -euo pipefail

# No-image SFT (Task 4d) for MuMOInstruct with Qwen3.5-4B (ms-swift).
#
# This is scripts/train_sft.sh with ONE variable changed: the depiction is gone. The dataset,
# built by scripts/noimage/make_noimage_dataset.py, has no `images` field and no <image> token; every
# other character of every prompt is byte-identical, including "shown in the image" (constant
# across all 745,260 rows, so it carries no information -- see that script's docstring).
# EVERY hyperparameter below is deliberately identical to train_sft.sh. If you change one here,
# change it there too or the ablation is not a matched pair.
#
# WHY, given the blank-image ablation already exists (doc section 4.1): blanking the image at
# INFERENCE cannot show the image was useless during TRAINING. If the depiction shaped the
# weights, that benefit is already baked in and withholding the input afterwards does not undo
# it. This run is the only thing that separates the two.
#   >> Expect a null. ViT and aligner are frozen, and section 4.1 shows the model learned to
#      barely use the image. Run it for the asymmetry: a null adds one sentence, a NON-null
#      would be the most interesting result in the project.
#
# THE BASELINE ARM is the existing image+SMILES checkpoint -- the row set and order are
# unchanged, so no second run is needed.
#   >> Confirm first that the existing checkpoint was trained with this script's settings
#      (1 epoch, global bs 32, lr 5e-5, seed 42). If it was not, train the baseline arm too.
#
# Build the data first:
#   python scripts/noimage/make_noimage_dataset.py --in-file  $DATA_DIR/train.jsonl \
#                                          --out-file $NOIMG_DIR/train.jsonl
#   python scripts/noimage/make_noimage_dataset.py --in-file  $DATA_DIR/valid_2048.jsonl \
#                                          --out-file $NOIMG_DIR/valid_2048.jsonl
#
# Cost note: dropping the image removes ~97 image tokens per row, so sequences go from a median
# of 227 to 126 -- about 45% shorter than the baseline and well under half the 4b run. The OOM
# ladder therefore STARTS at per-device batch 4 without gradient checkpointing.
#
# Evaluate with infer_beam20.py --image-mode none against the no-image test set.

BASE_MODEL=${BASE_MODEL:-/data/jarret/molecular_optimization/models/qwen35_4b_cpt}
DATA_DIR=${DATA_DIR:-/data/jarret/molecular_optimization}
NOIMG_DIR=${NOIMG_DIR:-/data/jarret/molecular_optimization/noimage_data}
RUN_DIR=${RUN_DIR:-/data/jarret/molecular_optimization/runs/mumo-optimize-noimage}
SWIFT_BIN=${SWIFT_BIN:-swift}
PYTHON_BIN=${PYTHON_BIN:-python3}

TARGET_GLOBAL_BS=${TARGET_GLOBAL_BS:-32}
LR=${LR:-5e-5}
EPOCHS=${EPOCHS:-1}
MAX_LENGTH=${MAX_LENGTH:-1024}   # measured: augmented p99 = 769, max = 794. 1024 drops nothing.
SAVE_STEPS=${SAVE_STEPS:-2500}
EVAL_STEPS=${EVAL_STEPS:-2500}
LOGGING_STEPS=${LOGGING_STEPS:-50}

mkdir -p "$RUN_DIR/checkpoints"
exec > >(tee -a "$RUN_DIR/train.log") 2>&1

# NOTE: this box has 3 GPUs (0,1,2). train_sft.sh defaults to 0,1,2,3, which does not exist here.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2}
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

TRAIN_FILE="$NOIMG_DIR/train.jsonl"
VAL_FILE="$NOIMG_DIR/valid_2048.jsonl"
[ -f "$VAL_FILE" ] || VAL_FILE="$NOIMG_DIR/valid.jsonl"

if [ ! -f "$TRAIN_FILE" ]; then
  echo "ERROR: $TRAIN_FILE not found. Build the no-image dataset first:"
  echo "  python scripts/noimage/make_noimage_dataset.py --in-file $DATA_DIR/train.jsonl --out-file $TRAIN_FILE"
  exit 1
fi

# Matched-pair guard. If the no-image file has a different number of rows than the baseline
# it was derived from, the two arms no longer see the same data and the ablation is void.
BASE_TRAIN="$DATA_DIR/train.jsonl"
if [ -f "$BASE_TRAIN" ]; then
  n_aug=$(wc -l <"$TRAIN_FILE"); n_base=$(wc -l <"$BASE_TRAIN")
  if [ "$n_aug" -ne "$n_base" ]; then
    echo "ERROR: row count mismatch -- no-image $n_aug vs baseline $n_base."
    echo "  The arms must see the same rows. Rebuild with make_noimage_dataset.py,"
    echo "  or train the baseline arm on this same row set."
    exit 1
  fi
  echo "[preflight] row counts match: $n_aug"
  if grep -qm1 '<image>' "$TRAIN_FILE"; then
    echo "ERROR: '<image>' still present in $TRAIN_FILE -- the depiction was not stripped."
    exit 1
  fi
  if grep -qm1 '"images"' "$TRAIN_FILE"; then
    echo "ERROR: an \"images\" field survives in $TRAIN_FILE -- the depiction was not stripped."
    exit 1
  fi
  echo "[preflight] no image tokens and no images field"
else
  echo "[preflight] WARNING: $BASE_TRAIN not found, skipping the row-count match check"
fi

latest_ckpt() {
  find "$RUN_DIR/checkpoints" -mindepth 2 -maxdepth 2 -type d -name 'checkpoint-*' 2>/dev/null \
    | awk -F'checkpoint-' '{print $NF "\t" $0}' | sort -n | tail -1 | cut -f2
}

DONE_MARK="$RUN_DIR/checkpoints/TRAIN_COMPLETE"
# SHORTER sequences than the baseline (no image tokens), so the ladder starts HIGHER than the
# 4b run: per-device 4 without gradient checkpointing should fit, giving global batch 32 on
# two GPUs with grad-accum 4. Falls back the same way if it does not.
LADDERS=("4 false" "2 false" "2 true" "1 true")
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
  echo "[$(date -Is)] START_TRAIN attempt=$attempt gpus=$NPROC_PER_NODE bs=$PER_DEVICE_BS ga=$GRAD_ACCUM eff_bs=$EFFECTIVE_BS grad_ckpt=$GRAD_CKPT base=$BASE_MODEL data=$TRAIN_FILE resume=${RESUME:-none}"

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
    --dataset "$TRAIN_FILE" \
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
    --data_seed 42 2>&1 | tee "$ATTEMPT_LOG"
  status=${PIPESTATUS[0]}
  set -e
  echo "[$(date -Is)] TRAIN_ATTEMPT_EXIT=$status"
  if [ "$status" -eq 0 ]; then
    # --truncation_strategy delete silently removes over-length rows. Measured max is 794
    # tokens so this should never fire, but a silent drop would unmatch the arms.
    if grep -qiE "delete.*(too long|exceed)|truncat" "$ATTEMPT_LOG"; then
      echo "WARNING: possible dropped-row messages in $ATTEMPT_LOG -- check before comparing arms"
      grep -iE "delete.*(too long|exceed)|truncat" "$ATTEMPT_LOG" | head -5
    fi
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
echo
echo "Evaluate against the baseline on the SAME no-image test prompts:"
echo "  python scripts/noimage/make_noimage_dataset.py --in-file $DATA_DIR/test.jsonl --out-file $NOIMG_DIR/test.jsonl"
echo "  # then infer_beam20.py --image-mode none --adapter <this ckpt> --data $NOIMG_DIR/test.jsonl"
