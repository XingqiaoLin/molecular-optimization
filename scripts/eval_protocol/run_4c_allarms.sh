#!/usr/bin/env bash
# Three-arm plausibility: extract candidates for aimnet2 + noimage too, featurize the new
# molecules, then re-run the filter over both feature stores.
set -euo pipefail

cd /home/jarret/molecular-optimization
ENV=/home/jarret/miniconda3/envs/aimnet2_csp/bin/python
ORA=/data/jarret/envs/mumo_oracle/bin/python
D=/data/jarret/molecular_optimization
C=$D/cand_4c
export CUDA_VISIBLE_DEVICES=0

step() { echo; echo "=============== $* ($(date +%H:%M:%S)) ==============="; }

step "1/4  extract candidates for all three arms"
nice -n 10 $ORA scripts/eval_protocol/extract_candidates.py \
  --modes real aimnet2 noimage \
  --ref-feat-dir $D/aimnet2_feats_fixed $C/feats \
  --out $C/candidates_all.smi \
  --manifest $C/candidates_all.manifest.json \
  --subsample 0

step "2/4  conformers"
nice -n 10 $ENV scripts/aimnet2/gen_conformers.py \
  --smiles-file $C/candidates_all.smi --out-dir $C/conformers_all \
  --workers 64 --shard-size 5000

step "3/4  AIMNet2 features"
nice -n 10 $ENV scripts/aimnet2/aimnet2_features.py \
  --conf-dir $C/conformers_all --out-dir $C/feats_all \
  --relax --device cuda:0 --rebuild-every 2

step "4/4  plausibility, three arms"
nice -n 10 $ORA scripts/eval_protocol/plausibility.py \
  --cand-feat-dir $C/feats $C/feats_all \
  --modes real aimnet2 noimage \
  --percentiles 95 99 99.9

step "DONE"
