#!/usr/bin/env bash
# 4c part 2: AIMNet2 features -> plausibility filter -> conformer sensitivity.
# Any failure stops the chain; a failure inside a `tee` pipe counts (pipefail).
set -euo pipefail

cd /home/jarret/molecular-optimization
ENV=/home/jarret/miniconda3/envs/aimnet2_csp/bin/python
ORA=/data/jarret/envs/mumo_oracle/bin/python
C=/data/jarret/molecular_optimization/cand_4c
export CUDA_VISIBLE_DEVICES=0

step() { echo; echo "=============== $* ($(date +%H:%M:%S)) ==============="; }

step "3/5  AIMNet2 features, 37,746 candidates"
nice -n 10 $ENV scripts/aimnet2/aimnet2_features.py \
  --conf-dir $C/conformers --out-dir $C/feats \
  --relax --device cuda:0 2>&1 | tee $C/feats.log

step "4/5  plausibility filter"
nice -n 10 $ORA scripts/eval_protocol/plausibility.py \
  --cand-feat-dir $C/feats \
  --modes real aimnet2 noimage \
  --percentiles 95 99 99.9 2>&1 | tee $C/plausibility.log

step "5/5  conformer ensemble, 19 extra ETKDG seeds"
for s in $(seq 1 19); do
  echo "--- seed $s ---"
  nice -n 10 $ENV scripts/aimnet2/gen_conformers.py \
    --smiles-file $C/candidates_subsample.smi \
    --out-dir $C/ens/conf_s$s --workers 64 --shard-size 2000 --seed $s
  nice -n 10 $ENV scripts/aimnet2/aimnet2_features.py \
    --conf-dir $C/ens/conf_s$s --out-dir $C/ens/feats_s$s \
    --relax --device cuda:0
done 2>&1 | tee $C/ens.log

nice -n 10 $ORA scripts/eval_protocol/ensemble_sensitivity.py \
  --seed-dirs $C/feats $(for s in $(seq 1 19); do echo $C/ens/feats_s$s; done) \
  2>&1 | tee $C/sensitivity.log

step "DONE"
