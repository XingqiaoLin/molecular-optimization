# Evaluation-protocol analysis

These scripts interrogate **the metric**, not a model arm. Everything in `../ablation_eval/`
compares systems under a fixed protocol; everything here holds the system fixed and varies the
protocol, asking what the reported Success Rate actually means.

The headline SR — ours and GeLLM3O's — is best-of-20 with **oracle selection**: a molecule counts
as solved if any of the 20 beams improves every target property, and the oracle reveals which.
No user has that oracle at deployment, and the protocol applies no plausibility or similarity
gate of any kind. These scripts quantify both gaps.

All of them read saved predictions and a shared oracle cache. None runs inference.

| script | what it answers | writes |
| --- | --- | --- |
| `sr_ladder.py` | How much of the headline is hindsight? Recomputes SR under selection rules a user could apply: `SR@1` (the model's top-ranked beam, no oracle), `SR@k` for intermediate budgets, `SR@20` (the published protocol), and `SR@1_random` (expected success of a uniformly drawn beam, as a floor). | `docs/artifacts/sr_ladder.json` |

Planned, Task 4c (see `docs/PROJECT_PLAN.md` §6): a chemical plausibility filter and a
physics-based reranker, both built on the AIMNet2 pipeline in `../aimnet2/`.

Run from the repo root, in the oracle environment (RDKit + property oracles):

```bash
/data/jarret/envs/mumo_oracle/bin/python scripts/eval_protocol/sr_ladder.py
```

Defaults cover all three trained arms (`real`, `aimnet2`, `noimage`) and score them against
`/data/jarret/molecular_optimization/merged_oracles.json`, the 162,762-value table built for the
three-arm McNemar. That file is **outside the repo**; if it is missing, regenerate it before
trusting any cross-arm comparison.

## Reading the output

`beam` is the model's own ordering — HF beam search returns sequences sorted by mean per-token
log-probability (`length_penalty` defaults to 1.0), best first. That is **typicality, not
quality**: the model never sees the oracles, so beam rank reflects what optimized molecules
looked like in training, not which candidate best satisfies the objectives.

Two things to check before using the numbers:

- **`SR@20` must reproduce the headline** (88.18 / 87.62 / 87.26). It is computed here from raw
  predictions by an independent code path; a mismatch means something is wrong and the rest of
  the table should not be trusted.
- **`SR@1` vs `SR@1_random`.** Above the floor, the model's likelihood ordering carries real
  signal about success. At the floor, beam rank is uninformative — which is the case for physics
  reranking (4c) having something to improve on.

`SR@20 − SR@1` is the hindsight gap: how much of the reported performance depends on being told
which of 20 guesses worked. It applies to the published baseline equally, since the protocol is
the same.

Caveat worth one line if `SR@1` reaches the poster: length normalization biases the top beam
toward uniformly-confident sequences, which in SMILES favours shorter, more conventional strings.
That is a property of beam search, not of the chemistry.

Results and interpretation: `docs/PROJECT_PLAN.md` §4.
