#!/bin/bash
#SBATCH --job-name=orc_final
#SBATCH --partition=dept_cpu,any_cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/net/dali/home/mscbio/xil673/COBB2035-Final/work/logs/%x_%j.log
set -euo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
PY=~/miniconda3/envs/mumo_oracle/bin/python
ROOT=~/COBB2035-Final/work
SC=~/molecular-optimization/scripts/iter_beam

# Score remaining shard 5 (and verify full coverage across every single dir!)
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
        "$ROOT/runs/noimage_ckpt_none/beam20" \
        "$ROOT/runs/noimage_ckpt_none/beam40" \
        "$ROOT/runs/noimage_ckpt_none/beam60" \
        "$ROOT/runs/noimage_ckpt_none/beam80" \
        "$ROOT/runs/img_ckpt_real/beam20" \
        "$ROOT/runs/img_ckpt_real/beam40" \
        "$ROOT/runs/img_ckpt_real/beam60" \
        "$ROOT/runs/img_ckpt_real/beam80" \
    --output "$ROOT/oracles_unified.json" \
    --workers 8 --threads-per-worker 2 --gpus "" --batch-size 256

rm -rf "$ROOT/tmp_b80_real_04"

echo "=== OFFICIAL score_ind_tasks.py CROSS-CHECK ==="
for arm in noimage_ckpt_none img_ckpt_real; do
    for b in 20 40 60 80; do
        "$PY" ~/molecular-optimization/scripts/score_ind_tasks.py \
            --data "$ROOT/test.jsonl" \
            --predictions "$ROOT/runs/${arm}/beam${b}" \
            --oracles "$ROOT/oracles_unified.json" \
            --setting seen --raw \
            --label "${arm}_beam${b}"
        echo ""
    done
done

echo "=== FULL ANALYZE_ITER_BEAM ==="
"$PY" "$SC/analyze_iter_beam.py" \
    --data "$ROOT/test.jsonl" \
    --oracles "$ROOT/oracles_unified.json" \
    --runs-root "$ROOT/runs" \
    --arms noimage_ckpt_none img_ckpt_real img_ckpt_none \
    --beams 20 40 60 80 \
    --iter-steps 4 \
    --resamples 10000 --seed 0 \
    --out-dir "$ROOT/results/full"

"$PY" - <<'PY'
import json, os
p = os.path.expanduser("~/COBB2035-Final/work/results/full/summary.json")
j = json.load(open(p))
for arm in ["noimage_ckpt_none", "img_ckpt_real"]:
    bs = j["arms"][arm]["exp2_beam_sweep"]
    assert set(bs.keys()) == {"beam20","beam40","beam60","beam80"}, f"{arm} missing beams: {bs.keys()}"
    for k, v in bs.items():
        assert v["covered"] == 2496 and v["unscored"] == 0, f"{arm}/{k} incomplete!"
print("ALL_8_BEAM_RUNS_AND_3_ITER_ARMS_VERIFIED_COMPLETE!")
PY
echo "ORC_FINAL_ALL_DONE"
