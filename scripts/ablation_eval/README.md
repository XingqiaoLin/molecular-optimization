# Image-modality ablation analysis

Scoring and significance testing for the three-mode ablation produced by
`../run_ablation.sh` (`real` / `blank` / `mismatch`). Both read the saved predictions and the
shared oracle cache — neither runs inference, so they are cheap and re-runnable.

Per-task success rates come from `../score_ind_tasks.py`; these two cover what it does not.

| script | what it answers | writes |
| --- | --- | --- |
| `mcnemar_ablation.py` | Is the real-vs-blank gap real? The three modes score the same molecules, so the outcomes are paired and independent-proportion tests do not apply. Exact McNemar on the discordant pairs. | `docs/artifacts/ablation_mcnemar.json` |
| `image_pull_analysis.py` | Does the model read the image as *structure*? Tests whether a mismatched depiction pulls the generated molecule toward the partner molecule, against the same pairing scored on the `real` run as the chance-similarity null. | `docs/artifacts/image_pull.json` |

Both need the oracle environment (RDKit + the property oracles), run from the repo root:

```bash
/data/jarret/envs/mumo_oracle/bin/python scripts/ablation_eval/mcnemar_ablation.py
/data/jarret/envs/mumo_oracle/bin/python scripts/ablation_eval/image_pull_analysis.py
```

`image_pull_analysis.py` must be given the same `--mismatch-seed` that
`../infer_beam20.py` used for the run, or the pairing it reconstructs will not match the one
the model actually saw. Default 0 on both sides.

Results and interpretation: `docs/PROJECT_PLAN.md` §4.1 and §4.2.
