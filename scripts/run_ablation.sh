#!/usr/bin/env bash
# Image-modality ablation: run beam-20 IND inference three times, changing only the image.
#
#   real      the molecule's own depiction                        (control)
#   blank     a white image of identical dimensions               (is the image read at all?)
#   mismatch  a different molecule's depiction                    (does a WRONG image mislead?)
#
# real vs blank  -> does vision contribute, or is the gain from CPT's chemistry-adapted backbone?
# blank vs mismatch -> distinguishes "ignores the image" from "actively uses the image".
#
# Modes run sequentially, each using all GPUs. Resumable: a finished mode is skipped.
set -euo pipefail

PY=${PY:-/home/jarret/miniconda3/envs/mol_opt/bin/python}
BASE=${BASE:-/data/jarret/molecular_optimization/models/qwen35_4b_cpt}
ADAPTER=${ADAPTER:-/data/jarret/molecular_optimization/models/molopt_lora}
DATA=${DATA:-/data/jarret/molecular_optimization/test.jsonl}
OUT_ROOT=${OUT_ROOT:-/data/jarret/molecular_optimization/ablation}
GPUS=${GPUS:-0,1,2}
BEAMS=${BEAMS:-20}
BATCH=${BATCH:-4}          # 8 OOMs on a 24GB 3090 at beam 20; 4 is the working value
PER_TASK=${PER_TASK:-0}    # 0 = all 2496; set e.g. 200 for a 1000-row subsample
MODES=${MODES:-real blank mismatch}
SETTING=${SETTING:-seen}

# HF_HOME must point at /data: the token lives at $HF_HOME/token and / has <8GB free.
export HF_HOME=${HF_HOME:-/data/jarret/hf_cache}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

IFS=',' read -r -a GPU_ARR <<<"$GPUS"
WORLD=${#GPU_ARR[@]}
mkdir -p "$OUT_ROOT"

echo "[ablation] base=$BASE"
echo "[ablation] adapter=$ADAPTER"
echo "[ablation] gpus=$GPUS world=$WORLD beams=$BEAMS batch=$BATCH per_task=$PER_TASK setting=$SETTING"
echo "[ablation] modes: $MODES"

for mode in $MODES; do
  OUT="$OUT_ROOT/$mode"
  if [ -f "$OUT/COMPLETE" ]; then
    echo "[ablation] $mode already COMPLETE -> skipping"
    continue
  fi
  mkdir -p "$OUT"
  echo "[ablation] === $mode === $(date -Is)"
  START=$(date +%s)

  pids=()
  for r in "${!GPU_ARR[@]}"; do
    # infer_beam20.py refuses to overwrite an existing shard; clear partials from a failed run
    rm -f "$OUT/predictions_${r}.jsonl"
    CUDA_VISIBLE_DEVICES="${GPU_ARR[$r]}" "$PY" scripts/infer_beam20.py \
      --base "$BASE" --cpt-lora "" --adapter "$ADAPTER" \
      --data "$DATA" --output "$OUT" \
      --rank "$r" --world "$WORLD" \
      --beams "$BEAMS" --batch-size "$BATCH" --setting "$SETTING" \
      --image-mode "$mode" --per-task-limit "$PER_TASK" \
      > "$OUT/infer_r${r}.log" 2>&1 &
    pids+=($!)
  done

  fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  if [ "$fail" -ne 0 ]; then
    echo "[ablation] $mode FAILED -- see $OUT/infer_r*.log"
    grep -h -m2 -iE "error|Traceback|OutOfMemory" "$OUT"/infer_r*.log | head -6 || true
    exit 1
  fi

  ROWS=$(cat "$OUT"/predictions_*.jsonl | wc -l)
  MOLS=$(cat "$OUT"/predictions_*.jsonl | $PY -c "import sys,json; print(len({json.loads(l)['id'] for l in sys.stdin}))")
  echo "$mode rows=$ROWS molecules=$MOLS seconds=$(( $(date +%s) - START ))" > "$OUT/COMPLETE"
  echo "[ablation] $mode done: $MOLS molecules, $ROWS rows, $(( $(date +%s) - START ))s"
done

echo "[ablation] ALL MODES COMPLETE $(date -Is)"
echo
echo "Next: score each mode against the SAME oracle cache."
echo "Generated molecules differ per mode, so the cache must be extended with all three"
echo "prediction dirs before scoring, or unscored candidates silently count as failures:"
echo
echo "  $PY scripts/parallel_oracles.py --data $DATA \\"
echo "    --predictions $OUT_ROOT/real $OUT_ROOT/blank $OUT_ROOT/mismatch \\"
echo "    --output $OUT_ROOT/oracles.json --gpus $GPUS --workers 8"
echo
for mode in $MODES; do
echo "  $PY scripts/score_ind_tasks.py --data $DATA --predictions $OUT_ROOT/$mode \\"
echo "    --oracles $OUT_ROOT/oracles.json --setting $SETTING --label img-$mode"
done
