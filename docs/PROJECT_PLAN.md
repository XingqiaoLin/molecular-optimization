# Project Background and Plan

**Course:** COBB2035 final project · **Team:** 2 · **Status as of 2026-11-25**

**Deliverable:** research poster (portrait, ≤ 36" × 42", white background), due **Tue Dec 8, 11:59 PM**.
Poster session Wed Dec 9, 12:00–2:30 PM. Optional supplement, max 5 pages.
**~13 days remain.**

**Hardware:** 3 × RTX 3090 (24 GB) on a shared box. Default to **GPUs 0 and 1** during working
hours; GPU 2 is a courtesy reservation for labmates, not off-limits — **usable overnight, on
weekends, and over Thanksgiving break**. Check `nvidia-smi` for other users first, and prefer
jobs that degrade gracefully if someone claims GPU 2 mid-run.

---

## 1. Research question

Does a 2D molecular depiction add information beyond the SMILES string for multi-property
molecular optimization?

> **Note on framing.** The original proposal asked whether a VLM can "understand functional
> groups." That question is operationalized by VLSR's region-localization module, which we have
> not implemented (§3). The question above is what our current system actually tests. If the
> region mini-ablation (§6, Task 4a) lands, we can recover the stronger claim.

**Answer (2026-11-30): no.** A model trained with no image at all scores 87.26% vs the baseline's
88.18% — not significant (McNemar p = 0.185, 95% CI [−0.42, +2.24] pts, §4.5). This is the clean
test: both models are trained identically but for the image and both are evaluated in-distribution.
The bounded claim is that **the image is worth at most ~2 points and cannot be distinguished from
zero.** Removing the depiction at inference only (§4.1) agrees, at 1.1 points, p = 0.11.

**Scale of the numbers (2026-12-06, extended 12-07).** All SR figures here are best-of-20 with
*oracle* selection and no gate of any kind. The baseline scores **44.0%** under single-candidate
selection (§4.6), **75.8%** under magnitude + similarity + plausibility gates (§4.9), and
**32.9%** under both. The
modality conclusion is unchanged at both budgets; only the scale differs.

**Strengthened (2026-12-07).** Widening the beam to 80 closes the gap entirely: the two arms
converge to the same ~93.1% ceiling and the image's lead decays +0.72 → +0.69 → +0.44 → −0.08
(§4.7). The null is no longer only statistical — the text-only arm does not merely score alike, it
*reaches the same molecules*. The image buys a head start of under a point, within the protocol's
own ±0.6-point jitter.

The arms are also **equally plausible chemically**: 6.4 / 6.2 / 6.3% of winning candidates fail
RDKit embedding outright, against 1.9% for real molecules (§4.8). The gap is now null on four
independent axes — oracle SR, SR@1, wide-beam ceiling, and physical plausibility.

**Extended answer (2026-11-29).** The same holds for a modality the SMILES genuinely lacks:
feeding AIMNet2 partial charges per heavy atom changes nothing (87.62% vs 88.18%, p = 0.37, §4.3).
Across all three arms the SMILES string is sufficient, and the +11.3-point gain over GeLLM3O comes
from the backbone and training recipe rather than from any added representation.

> **Correction (2026-11-30).** An earlier version of this section said a *wrong* depiction costing
> 4.3 points (p = 5.4e-08) showed "the image is read." That overstates the evidence: the mismatch
> arm was trained on consistent image/SMILES pairs and tested on inconsistent ones, so the drop is
> equally explained by out-of-distribution input. See §4.5.

---

## 2. Background

### 2.1 The task and benchmark — GeLLM3O / MuMOInstruct

Dey, Hu & Ning, *"GeLLM³O: Generalizing Large Language Models for Multi-property Molecule
Optimization,"* **ACL 2025**, pp. 25192–25221. Code: `github.com/ninglab/GeLLMO`.

Given a hit molecule and a natural-language instruction naming several properties to improve,
generate a structurally similar lead molecule that improves **all** of them.

- **Pairs:** 255,174 source/target pairs (Chen et al. 2021), differing at exactly one
  disconnection site, filtered to Tanimoto > 0.6 and per-property improvement thresholds Δp.
- **Properties (6):** BBBP↑, DRD2↑, HIA↑, Mutagenicity↓, penalized logP↑, QED↑.
- **Oracles:** ADMET-AI for BBBP (`BBB_Martins`), HIA (`HIA_Hou`), Mutag (`AMES`), QED;
  You et al. (2018) official implementations for **DRD2 and plogP**.
- **Tasks:** 63 total; 10 evaluated (5 IND + 5 OOD). IND/OOD is defined over property
  *combinations*, not individual properties.
- **Test set:** sampled from ZINC, disjoint from training, filtered to molecules **worse than the
  training median on every target property**. n = 500 per IND task. Deliberately hard starts.

**Our five IND tasks:** BDP, BDQ, BPQ, DPQ, BDPQ (B=BBBP, D=DRD2, P=plogP, Q=QED).

### 2.2 The metric — read this carefully

> *"Success rate is the proportion of test molecules for which at least one of 20 generated
> molecules has improvements in all desired properties."* (GeLLM3O App. B.3)

Verified against their `evaluate.ipynb`:

| Aspect | Definition |
| --- | --- |
| Generation | Beam search, **20 beams, best-of-20**, 0-shot |
| Success | **Strictly positive** change in every target property; ties fail |
| Magnitude | **None.** The Δp values in their Table 2 are *dataset-construction* thresholds and appear nowhere in the eval code |
| Similarity gate | **None.** Tanimoto is reported but never gates success |
| Denominator | **All** test molecules; no valid generation = failure |

Confirmed by their own limitations section: *"We did not explore scenarios where users specify
precise property-specific improvement thresholds during inference."*

**Consequence:** our **"Raw"** scoring row is the comparable one. The stricter "two-decimal" row
is *not* what Dey et al. measured.

### 2.3 The visual framework — VLSR

Lin, Wang & Tang, *"Localize, Then Reason: Visual Latent Structural Reasoning for Molecular
Properties and Edits,"* arXiv:2608.13244 (Aug 2026). **Our partner is the first author.**
*This should be disclosed to the instructor.*

Three stages:

1. **Stage I — CPT.** OCSR-style continued pretraining on ~1.68M molecular images
   (1M synthetic PubChem + 680K patent). ViT frozen; projector + LLM backbone trained.
2. **Stage II — SFT.** Adds trainable region queries `U` → cross-attention over patch tokens →
   region tokens `R`, supervised by RDKit-derived bounding boxes and region types via Hungarian
   + hybrid matching. Eight auxiliary losses on top of `L_answer`.
3. **Stage III — GRPO.**

**Critical limitation for us:** VLSR is **discriminative** — both the before and after molecules
are *inputs*, and it emits a label or scalar. It has no generative decoder and cannot propose
molecules. Its ablation table is the right place to locate our model: full 0.842 →
**CPT+SFT only 0.821** → SFT only 0.801.

---

## 3. What we actually built

**Qwen3.5-4B, initialized from the VLSR post-CPT checkpoint**, then LoRA SFT on MuMOInstruct
image+SMILES pairs. See [`../scripts/train_sft.sh`](../scripts/train_sft.sh).

```
--tuner_type lora --lora_rank 64 --lora_alpha 128
--target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
--freeze_vit true --freeze_aligner true --freeze_llm false
```

- Input: 300×300 RDKit PNG + prompt containing source SMILES and objectives.
- 1 epoch, 23,290 steps, global batch 32, lr 5e-5, max_length 1024.
- **Single loss: next-token cross-entropy on the target SMILES.**

**ViT is frozen in both CPT and SFT** — the vision encoder has never received a molecule-specific
gradient. All molecular visual adaptation lives in the **projector and LLM backbone**, from CPT.
Freezing the aligner in SFT is deliberate: it preserves the CPT-learned image→LLM mapping.

### Present vs. absent

| Component | Status |
| --- | --- |
| VLSR Stage I CPT (OCSR pretraining) | ✅ inherited via base checkpoint |
| Visual encoder → patch tokens | ✅ frozen |
| Optimization SFT, generative SMILES output | ✅ |
| Region queries `U`, hybrid matching, region tokens `R` | ❌ |
| Eight auxiliary localization losses | ❌ (only `L_answer`) |
| `⟨LAT_*⟩` latent workspace | ❌ |
| Edit module `E` | ❌ (also inapplicable — target doesn't exist at inference) |
| Stage III GRPO | ❌ |

**The project figure must be updated**: add a CPT box, and either implement the region block or
remove it.

---

### RDKit / AIMNet2 feature pipeline (built 2026-11-26)

All of it lives in `scripts/aimnet2/` (see that directory's README); the no-image arm of Task 4d
is in `scripts/noimage/`, and the paired statistical tests are in `scripts/ablation_eval/`.

Three new scripts. Environment is **`aimnet2_csp`** (`/home/jarret/miniconda3/envs/aimnet2_csp/bin/python`)
— rdkit 2026.3.3, torch 2.10.0, aimnet 0.2.0, ase 3.27.0. Not the training env.

#### Scope and input

`/data/jarret/molecular_optimization/sources_supported.txt` — **184,478 unique source molecules**,
parsed from every train prompt's `Source SMILES:` line plus every test row's `source_smiles`,
deduplicated. Source-only is deliberate: the target does not exist at inference, so any feature
computed on it is unusable. Coverage is essentially total — 0 unparseable, and exactly **1**
molecule (a tin compound) falls outside AIMNet2's 14 supported elements
(`H B C N O F Si P S Cl As Se Br I`). Median 47 atoms incl. H, p99 = 77. 26,683 molecules carry a
nonzero formal charge; AIMNet2 takes charge as input, so these are handled.

#### `scripts/aimnet2/gen_conformers.py` — CPU, ~50 min on 96–112 cores

**One** ETKDGv3 conformer per molecule (seed `0xF00D`), MMFF94-optimized up to 500 iterations.
Falls back to random coordinates if embedding fails; keeps ETKDG geometry and flags `mmff_fail`
if MMFF does not converge. Not an ensemble — sufficient for charges and energy residuals, *not*
for conformational strain.

Output: 37 shards in `/data/jarret/molecular_optimization/conformers/`, flat ragged format
(`smiles`, `natoms`, `offset`, `numbers`, `coords`, `charge`, `status`), atomic `.tmp`-then-rename,
resumable by skipping completed shards.

**Validated:** 184,479 written = input exactly, 0 duplicates / missing / unexpected, no offset
mismatches, no non-finite or degenerate geometries, charges match RDKit on a 5,000-molecule
sample. Status: 98.07% `ok`, 1.79% `mmff_fail`, 0.14% `embed_fail` (263 rows with `natoms=0`,
excluded downstream). Two apparent anomalies were false alarms from the checker's thresholds:
34,517 sub-1.0 Å contacts are ordinary **O–H bonds** at ~0.97 Å, and the one "fragmented"
molecule is a **C–I bond** at 2.28 Å.

#### `scripts/aimnet2/aimnet2_features.py` — GPU, multi-GPU via `--rank`/`--world`

Batched AIMNet2 (`aimnet2`, wb97m-d3). Molecules are sorted by atom count so padding stays cheap;
batches are capped by a padded-atom budget. The padded grid is an internal convenience only —
`call_padded` strips it and hands the model a flat atom list plus `mol_idx`, which is required
for correctness (see the zero-padding bug below).

Per-atom outputs: **partial charges** and **atomic energy**. The latter is not in `keys_out`, so
it is captured with a forward pre-hook on `outputs.atomic_sum`, the module that reduces the
per-atom energy tensor to a scalar. **Watch `atomic_energy_captured` in the log — if it ever
prints `false`, the residual feature is silently missing.**

Element normalization is deliberately *not* baked in. `atomic_energy` is raw and dominated by
element self-energies, so the residual is a cheap post-pass over the shards; keeping it raw means
the reference (empirical per-element mean, or the `.sae` at
`/home/jarret/models/og_aimnet2/aimnet2_2025_b973c.sae`) can change without recomputing.

Flags: `--forces` (needs autograd, ~2–3× slower; adds `forces`, `max_force`, `rms_force` —
diagnostics on unrelaxed geometries, **not** a clean input feature), `--relax` with
`--optimizer {lbfgs,fire,ase-lbfgs}`, `--rank`/`--world` for multi-GPU, `--rebuild-every` plus
automatic rebuild-and-retry on `NeighborOverflowError`.

Energies are **eV**. Atom order is RDKit `AddHs` order (heavy atoms in SMILES-parse order, then
appended H). **To align features to canonical SMILES token positions for prompt injection you
must canonicalize and read `mol.GetProp('_smilesAtomOutputOrder')`** — the stored indices will
not line up on their own. This is the step most likely to be silently wrong later.

#### `scripts/aimnet2/relax_tests/` — optimizer validation

`compare_relax.py` relaxes the same molecules three ways and reports agreement. Written because
the batched optimizers are custom code and "faster but unvalidated" is a bad trade on this
timeline. `validate_padfix.py` checks the padding fix against serial ASE on the molecules it had
corrupted. Neither is part of the pipeline; run them by hand when `aimnet2_features.py` changes.

Measured on 96 molecules, all 100% converged:

| optimizer | mol/s | mean steps | median \|ΔE\| vs ASE | median RMSD | speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ase-lbfgs` (reference) | 2.25 | 26.3 | — | — | 1× |
| `lbfgs` (batched) | 42.4 | 25.9 | 0.0023 eV | 0.0000 Å | 18.8× |
| `fire` (batched) | 70.3 | 43.1 | 0.0057 eV | 0.0159 Å | 31.2× |

Step counts match ASE **exactly per molecule**, so the batched L-BFGS reproduces ASE's trajectory
rather than merely landing nearby. **Use `lbfgs`**; FIRE is faster per step but takes 1.66× more
steps and occasionally finds a different nearby minimum.

Why custom rather than ASE: ASE drives one `Atoms` object at a time, and a 48-atom AIMNet2 pass
uses a few percent of a 3090. Sharding serial ASE would buy ~10–25×; batching buys ~100–200×
because it fixes the underutilization instead of parallelizing it.

**The stale-calculator issue seen previously with crystals does not reproduce here.** Running the
same 50 molecules with and without `--ase-rebuild-each` gave identical energy
(−109917.0930 eV), identical step counts and identical wall-clock. Consistent with the mechanism:
`AdaptiveNeighborList` holds persistent `max_neighbors` state, but with no PBC and homogeneous
molecular density it settles once. Leave `--rebuild-every 0`.

Note the batched path is **not bit-deterministic** across runs (GPU scatter-add), at the
~0.001 eV level. Do not use exact energy equality as a regression test.

#### ✅ Zero-padding bug (found 2026-11-26, fixed 2026-11-27)

**What it was.** Batches were built as a padded `(B, width, 3)` tensor with `numbers=0` at
`(0,0,0)`, so every padded slot sat at *exactly zero distance* from every other one and the
pairwise term produced NaN. Width-dependent, so it hit large molecules: 323 of 184,216 (0.18%),
81–139 atoms. The dangerous part was the silence — `max_f < fmax` is False for NaN, so a
molecule left the active set on step 1 and was written out as `relax_converged=True`.

**The fix** (`call_padded` in `scripts/aimnet2/aimnet2_features.py`). Batches are still assembled on the
padded grid, so the L-BFGS/FIRE math validated against ASE is untouched; only the calculator
boundary changed. `call_padded` strips padded slots, hands AIMNet2 the flat atom list plus
`mol_idx` (its native internal representation), and scatters per-atom outputs back onto the
grid. Padding never reaches the model, so the degenerate pair cannot exist. ~70 lines, three
call sites. A **non-finite guard** now also forces `relax_converged=False` and warns, so a
recurrence cannot be silent.

> Relocating the padded atoms instead — the obvious cheap fix — was tested and **does not
> work**: `Z=0` atoms are not fully masked, so they carry self-energy and steal charge from
> real atoms (silent 84 eV error). Do not retry it.

**Validation.** Shards 0–2 (14,967 molecules, 19 of the 323 failures), production flags:

| | finite | converged **and** finite | falsely "converged" |
| --- | ---: | ---: | ---: |
| old | 14,948 (99.87%) | 14,947 | **19** |
| new | **14,967 (100.00%)** | **14,954** | **0** |

Throughput unchanged (47.6 mol/s). Agreement with the old run proves only consistency, and the
19 rescued molecules had no old value at all, so they were re-relaxed against the independent
serial ASE reference at **width = 139, the width that produced the NaN**
(`scripts/aimnet2/relax_tests/validate_padfix.py`): median |ΔE| 0.0036 eV, median RMSD 0.0060 Å, all 25
converged — the same agreement as the size-matched controls (0.0023 eV, 0.0036 Å).

**Re-run complete (2026-11-27).** All 37 shards regenerated into
`aimnet2_feats_fixed/` in 21 min across 3 GPUs; `atomic_energy_captured: true` on every shard
and no guard warnings. **Use `aimnet2_feats_fixed/`, not `aimnet2_feats_relaxed/`.**

| | molecules | non-finite | converged **and** finite | falsely "converged" |
| --- | ---: | ---: | ---: | ---: |
| `aimnet2_feats_relaxed/` (old) | 184,216 | **323** | 183,857 (99.805%) | **323** |
| `aimnet2_feats_fixed/` (new) | 184,216 | **0** | **184,129 (99.953%)** | **0** |

Net +272 genuinely converged molecules and every silent failure gone, so no filtering is needed
any more. The old directory is kept only because `scripts/aimnet2/relax_tests/validate_padfix.py` reads
it to locate the formerly-broken molecules; it is otherwise superseded.

> Expect small legitimate differences on re-run: removing padding changes the floating-point
> reduction order, and up to 200 path-dependent L-BFGS steps amplify that. 96.2% of molecules
> are bit-identical; 16 of 14,967 moved >0.1 eV, ending at lower force in 7 cases and higher in
> 9 — optimizer chaos, not improvement, and not the molecules padding corrupted. Say so rather
> than explaining it away.

**Relaxation — BENCHMARKED, feasible.** Measured ~40–50 mol/s/GPU with batched L-BFGS
(mean 23–26 steps to `fmax=0.05`, 100% converged), so all 184,479 sources relax in **~20–40 min
across 3 GPUs**. Validated against serial ASE: median |ΔE| 0.0023 eV, median RMSD 0.0000 Å, and
step counts matching ASE exactly per molecule. Relaxed geometries are worth taking, since charges
and energy residuals then sit on self-consistent AIMNet2 structures rather than MMFF ones.

Caveat that survives: `E(MMFF min) − E(AIMNet2 min)` is largely force-field disagreement, not
conformational strain. Use it as a geometry-quality flag; **do not label it "strain energy"** on
the poster without that qualification.

#### Commands

```bash
ENV=/home/jarret/miniconda3/envs/aimnet2_csp/bin/python
# conformers (CPU)
nice -n 10 $ENV scripts/aimnet2/gen_conformers.py \
  --smiles-file /data/jarret/molecular_optimization/sources_supported.txt \
  --out-dir /data/jarret/molecular_optimization/conformers --workers 112 --shard-size 5000

# features + relaxation, 3 GPUs
for i in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$i $ENV scripts/aimnet2/aimnet2_features.py \
    --conf-dir /data/jarret/molecular_optimization/conformers \
    --out-dir  /data/jarret/molecular_optimization/aimnet2_feats_relaxed \
    --device cuda:0 --rank $i --world 3 \
    --relax --optimizer lbfgs --max-atoms-per-batch 8000 \
    > /data/jarret/molecular_optimization/relax_r$i.log 2>&1 &
done; wait
```

---

## 4. Current results

5 IND tasks, beam = 20, best-of-20, n = 2,496. Baselines **quoted from Dey et al., not re-run.**

| Model | BDP | BDQ | BPQ | DPQ | BDPQ | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ours (Raw)** | 94.0 | 95.4 | 98.8 | 82.6 | 71.3 | **88.4** |
| Ours (two-decimal) | 85.4 | 90.2 | 98.6 | 65.3 | 57.5 | 79.4 |
| GeLLM3O-P(4) Mistral | 81.4 | 82.6 | 96.2 | 66.6 | 57.4 | 76.8 |
| GeLLM3O-P(6) Mistral | 83.0 | 85.8 | 96.8 | 60.8 | 54.0 | 76.1 |
| LlaSMol Mistral | 43.6 | 31.4 | 86.0 | 24.0 | 14.0 | 39.8 |
| Claude-3.5 (5-shot) | 35.4 | 29.4 | 76.8 | 29.2 | 20.8 | 38.3 |

Also on hand: 96.10% validity, 0.6399 mean Morgan Tanimoto, 49.78% greedy@1 objective success on
a separate 44,318-row "clean test set."

> The 44,318-row set is a **different population** and is not comparable to anything in Dey et al.
> Keep it in the supplement or label it very explicitly.

### 4.1 Modality ablation (Phase B, 2026-11-27)

Same checkpoint, same 2,496 instances, same beam-20 decode, same oracle cache. Only the image
pixels change. Scored with `score_ind_tasks.py --label img-{mode}`.

| Image | BDP | BDQ | BPQ | DPQ | BDPQ | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| real | 94.2 | 94.4 | 98.8 | 82.4 | 71.1 | **88.2** |
| blank (white, same size) | 94.0 | 88.8 | 98.2 | 83.8 | 70.5 | 87.1 |
| mismatch (another molecule) | 90.8 | 87.0 | 93.6 | 80.2 | 67.7 | 83.9 |
| GeLLM3O-P(4) Mistral | 81.4 | 82.6 | 96.2 | 66.6 | 57.4 | 76.8 |

Paired significance, exact McNemar on per-molecule success (discordant counts shown):

| Comparison | Δ mean | only A | only B | p |
| --- | ---: | ---: | ---: | ---: |
| real vs blank | +1.12 | 157 | 129 | **0.11 — not significant** |
| real vs mismatch | +4.33 | 250 | 142 | 5.4e-08 |
| blank vs mismatch | +3.21 | 223 | 143 | 3.4e-05 |

**Interpretation.** The visual pathway is *live but redundant*. The correct depiction is
statistically indistinguishable from a blank one — 157 molecules solved only with the real image
vs 129 only with the blank is the signature of noise. But a contradictory depiction significantly
degrades both, so the model is attending to the image and is misled by a wrong one; it does not
simply ignore the channel. That second condition is what makes this a clean negative result
rather than an inconclusive one. §4.2 shows the attention is specifically *structural*, which is
what licenses the word "redundant" over "ignored".

Consequence for the headline number: **+10.3 of our +11.4 points over GeLLM3O-P(4) survive with no
image at all.** The gain is attributable to the CPT-adapted backbone, the newer base model, and
broader task coverage — not to vision.

Poster-safe claim: *"Image+SMILES multimodal SFT substantially outperforms SMILES-only LLM
baselines on MuMOInstruct, but a controlled ablation shows the gain is not attributable to the
visual input."*

### 4.2 Is the image read as *structure*? (2026-11-27)

`real ≈ blank` on its own admits two mechanisms, and they license different claims:

- **W1 — informative but redundant.** The model really does recover structure from the depiction;
  the SMILES simply supplies it first.
- **W2 — not read as structure.** The mismatch penalty is generic distraction from conflicting
  tokens, with no specific wrong molecule extracted.

Test, on predictions already on disk — no extra inference. If W1 holds, a wrong depiction should
drag the output toward *that* molecule. Control: the same seeded pairing scored on the **real**
run, where the partner image was never shown. Same molecules, same pairing, same in-distribution
prompt format; the only difference is whether the partner's picture was visible.
Metric: Morgan (r=2, 2048 bit) Tanimoto from the **top beam** to the partner's source molecule,
paired per molecule. `scripts/image_pull_analysis.py` → `docs/artifacts/image_pull.json`.

| | → partner | → true source | top beam valid |
| --- | ---: | ---: | ---: |
| real (control) | 0.1085 | 0.6550 | 96.6% |
| mismatch | 0.1863 | 0.5661 | 93.4% |
| shift | **+0.0778** | −0.0889 | −3.2 pts |

Wilcoxon signed-rank, one-sided, n = 2,264: **p = 9.3e-66**. 58.2% of molecules move toward the
partner. Excluding the exact transcriptions below: +0.0726, p = 4.3e-63 — the effect is
distributional, not carried by a few cases.

Outright emission of the partner molecule is **rare but one-sided**:

| | top beam | any of 20 beams |
| --- | ---: | ---: |
| real | 0 / 2,496 = 0.00% | 0 / 2,496 = 0.00% |
| mismatch | 14 / 2,496 = 0.56% | 45 / 2,496 = **1.80%** |

> Report this as a footnote, not as headline evidence. 1.8% is a rare event; it is meaningful
> only because the control is a hard zero, so the asymmetry cannot be chance. The load-bearing
> number is the +0.078 distributional shift.

**Scope.** 2,496 IND/`seen` molecules (the same population as §4.1, *not* all 44,318 rows of
`test.jsonl`); paired denominator 2,264 (90.7%), the rest being top-beam parse failures in one
run or the other; top beam only, not all 20.

**Conclusion.** W2 is ruled out. The model performs genuine optical structure recognition on the
depiction — and what it recovers is information the SMILES already carried. "Redundant" is now
measured rather than inferred.

> **Why not test image-only (SMILES removed)?** It answers the same question worse. No training
> example omitted the SMILES, so an image-only prompt is out of distribution and a low score
> could not distinguish "the image is insufficient" from "the model never learned that format."
> The analysis above is free, has no OOD confound, and already settles W1 vs W2. If we later want
> to quantify *how completely* the image encodes the structure, the right probe is OCSR
> transcription (show image → ask for SMILES → exact match), which is in-distribution for the
> CPT'd backbone and costs one greedy decode.

---

### 4.3 Do AIMNet2 partial charges add anything? (Phase C / 4b, 2026-11-29)

The §4.2 result says the depiction is redundant with the SMILES. 4b asks the same question of a
feature the SMILES genuinely does *not* carry: quantum-chemical partial charges, one per heavy
atom, from AIMNet2 (wb97m-d3) on relaxed geometries.

**Design.** One added line in the user turn, between `Source SMILES:` and the instruction:

```
Partial charges (per heavy atom, SMILES order): N-0.64 C-0.05 C-0.12 ... O-0.37
```

Everything else is held fixed — same CPT base, same LoRA (r=64, α=128), same 745,260 rows in the
same order, same 23,290 optimizer steps at global batch 32, lr 5e-5, seed 42. The prompt's source
SMILES is an exact string match for the conformer key, so `MolFromSmiles` reproduces the feature
atom order with no canonicalization step; `scripts/aimnet2/make_aimnet2_dataset.py` re-parses and asserts
the element sequence, so a silent misalignment cannot pass. Energy residuals were available but
**not used** — charge-only, because AIMNet2's energy partition is model-internal rather than a
physical observable, and it halves the added tokens.

Coverage is not complete: AIMNet2 supports 11 elements, so 100% of train rows carry the line but
only **94.27% of the 2,496 scored molecules** do. The remainder are emitted unchanged
(`--on-missing keep`), preserving an exactly matched row set. Those molecules see baseline-format
prompts, which dilutes the measured effect — toward null.

**Result.** Same 2,496 instances, beam = 20, best-of-20.

| Model | BDP | BDQ | BPQ | DPQ | BDPQ | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (real image) | 94.2 | 94.4 | 98.8 | 82.4 | 71.1 | **88.18** |
| + AIMNet2 charges | 93.2 | 93.0 | 99.2 | 83.0 | 69.7 | **87.62** |

Exact McNemar on the paired per-molecule outcomes: 112 solved by the baseline only, 98 by the
feature model only. **Δ = −0.56 points, p = 0.37.** `docs/artifacts/aimnet2_mcnemar.json`.

**Conclusion.** No effect. The sign is negative but the per-task pattern has no consistent
direction (charges win BPQ and DPQ, lose the other three), which is what noise looks like. This
is the predicted outcome, not a surprise: §6 Phase C already recorded that all six oracles are
pure 2D graph functions, leaving 3D physics no causal path to the target. The inductive-bias
argument — that electronics correlate with the substructures the oracles key on — was the one
surviving reason to expect a gain, and it does not survive measurement.

> **Oracle provenance.** The two arms were scored in separate oracle runs. Before testing, the
> tables were compared on their 20,228 shared molecules: `drd2`, `plogp`, `qed` bit-identical;
> `bbbp`, `hia`, `mutagenicity` differ by ≤ 2.4e-07 (GPU float nondeterminism in the ADMET
> D-MPNNs), same oracle version string on both. The test uses one merged table so every SMILES
> has a single value across both arms.

**Cost, for the methods section.** 27.2 h on 2×3090 (global batch 32, no gradient checkpointing,
`flash-linear-attention` installed — without it the hybrid-attention fallback costs ~1.5×).
Inference needed `--batch-size 2`, not the README's 16: beam-20 holds `batch × 20` sequences and
the feature line raises median prompt length from 227 to 562 tokens.

**What this closes.** 4b is answered and does not need a second run with energy residuals added —
a feature with no causal path to a 2D target is not going to acquire one by being described in
more detail. §4.1, §4.2 and §4.3 now agree: neither the depiction nor the 3D electronic structure
adds anything the SMILES string does not already carry.

---

### 4.4 Why are DPQ and BDPQ low? (Task 4e, 2026-11-29)

Run on the **baseline arm** (`ablation/real`, SR 88.18%), not the §4.3 feature arm, so the
numbers describe the model the poster leads with. `scripts/ablation_eval/failure_modes.py` →
`docs/artifacts/failure_modes.json`. Success is recomputed from raw predictions with the same
rule as `score_ind_tasks.py`, so the joint SR column reproduces the scorer exactly.

Under best-of-20, "which objective blocked the failure" is ambiguous — different candidates fail
on different objectives — so three readings are reported and they agree.

**A. Marginal best-of-20**: did *any* of the 20 candidates improve that objective, ignoring what
it did to the others. A ceiling for that property alone; always ≥ the joint SR.

| task | joint SR | drd2 | bbbp | plogp | qed |
| --- | ---: | ---: | ---: | ---: | ---: |
| BPQ (no drd2) | **98.8** | — | 99.6 | 98.8 | 99.4 |
| BDP | 94.2 | **97.0** | 99.6 | 99.8 | — |
| BDQ | 94.4 | **96.8** | 99.4 | — | 99.6 |
| DPQ | 82.4 | **93.4** | — | 99.0 | 99.4 |
| BDPQ | 71.1 | **83.8** | 99.2 | 98.4 | 99.2 |

**B. Failure type.** *Unreachable* = some objective no beam improved. *Combination* = every
objective reachable alone, never together.

| task | fails | unreachable | combination |
| --- | ---: | ---: | ---: |
| BPQ | 6 | 6 (100%) | 0 (0%) |
| BDP | 29 | 16 (55%) | 13 (45%) |
| BDQ | 28 | 16 (57%) | 12 (43%) |
| DPQ | 88 | 38 (43%) | 50 (57%) |
| BDPQ | 144 | 89 (62%) | 55 (38%) |

**C. Of the failures, % where NO beam improved that property** (rows exceed 100% when several
objectives are unreachable at once).

| task | fails | drd2 | bbbp | plogp | qed |
| --- | ---: | ---: | ---: | ---: | ---: |
| BDP | 29 | **51.7** | 6.9 | 3.5 | — |
| BDQ | 28 | **57.1** | 10.7 | — | 7.1 |
| DPQ | 88 | **37.5** | — | 5.7 | 3.4 |
| BDPQ | 144 | **56.2** | 2.8 | 5.6 | 2.8 |

**D. Objectives short** — how far the best *single* candidate fell.

| task | fails | 1 short | 2 short | 3+ short |
| --- | ---: | ---: | ---: | ---: |
| BDP | 29 | 28 (97%) | — | 1 (3%) |
| BDQ | 28 | 25 (89%) | 1 (4%) | 2 (7%) |
| DPQ | 88 | 86 (98%) | 1 (1%) | 1 (1%) |
| BDPQ | 144 | 137 (95%) | 6 (4%) | 1 (1%) |

**E. Conflict** — % of failures where each objective of the pair was met alone, but never by one
and the same candidate.

| task | drd2·plogp | drd2·qed | bbbp·drd2 | plogp·qed | bbbp·plogp | bbbp·qed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BDP | 20.7 | — | 13.8 | — | 3.5 | — |
| BDQ | — | 17.9 | 17.9 | — | — | 3.6 |
| DPQ | 17.1 | 20.4 | — | 6.8 | — | — |
| BDPQ | 11.8 | 6.9 | 13.9 | 4.2 | 0.7 | 0.7 |

**Finding: DRD2 is the bottleneck, in both failure modes, in every task that contains it —
for every model on the benchmark, not just ours.**
Its marginal runs 1–15 points below every other objective, which sit at 98–100% throughout (A).
It accounts for 37–57% of each task's failures while nothing else exceeds 11% (C). Every
DRD2-containing pair conflicts at 7–21% against 0–7% for every pair without it (E). And across
rows, the one task that omits DRD2 scores highest at 98.8% while the task combining it with three
others scores lowest at 71.1%.

**F. The ordering holds for every published model** (SRs from the §4 table; no new compute).

| model | highest | lowest | rank corr vs ours | mean WITH drd2 | WITHOUT | gap |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Ours (baseline arm) | BPQ | BDPQ | 1.000 | 85.5 | 98.8 | +13.3 |
| GeLLM3O-P(4) Mistral | BPQ | BDPQ | 1.000 | 72.0 | 96.2 | +24.2 |
| GeLLM3O-P(6) Mistral | BPQ | BDPQ | 1.000 | 70.9 | 96.8 | +25.9 |
| LlaSMol Mistral | BPQ | BDPQ | 0.900 | 28.2 | 86.0 | +57.8 |
| Claude-3.5 (5-shot) | BPQ | BDPQ | 0.900 | 28.7 | 76.8 | +48.1 |

Two Mistral fine-tunes and a prompted Claude put BPQ first and BDPQ last, exactly as we do. The
DRD2-free task beats the DRD2 mean by 13–58 points in every system, so the explanation below is
not a story about our checkpoint.

**And the gap is smallest for us: +13.3 against GeLLM3O-P(4)'s +24.2.** We do not merely score
higher on average, we close roughly half of the hard-objective penalty. This is a sharper and
more defensible claim than the headline mean, and — unlike §4.1–§4.3 — it is a positive result.
It is still subject to the four-confounds caveat in §6: it says *that* our system handles DRD2
better, not *why*.

This is a property of the benchmark, not of our model. `drd2` is a binary activity classifier —
an SVM over ECFP fingerprints where most molecules sit near zero and improvement means hitting a
specific pharmacophore. `bbbp`, `plogp` and `qed` are smooth graph descriptors that move under
almost any small edit. MuMOInstruct's hard tasks are the ones containing the single
needle-in-a-haystack objective, and any model is going to find them hard for the same reason.

**The two low tasks are low for different reasons** — worth keeping separate on the poster. BDPQ
is 62% unreachable: DRD2 frequently cannot be moved at all. DPQ is 57% *combination*: each
objective is individually attainable and the model cannot land them on one molecule. Only BDPQ is
a "hard property" story; DPQ is a trade-off story.

**Failures are near-misses.** 89–98% of failed molecules had a candidate meeting all but one
objective (D). The model is not flailing on these tasks; it loses a conjunction by one term.

> **Hypothesis refuted, recorded deliberately.** §6 pre-registered the guess that plogp and QED
> would fight each other (plogp rewards lipophilicity and ring count, QED penalises both). They
> do not: that pair is 6.8% of DPQ failures and 4.2% of BDPQ's, the smallest non-zero entries in
> E. The prediction was written before the analysis ran and is kept here rather than quietly
> replaced.

**Caveats.** BPQ has 6 failures, so every entry in its row moves by 17 points per molecule — it
is in table B for completeness and should not be interpreted. All figures are IND/`seen`
(n = 2,496) on the baseline arm; the §4.3 feature arm was not re-analysed, since its per-task
numbers differ from the baseline by less than the noise McNemar already measured.

**For the poster.** This converts "DPQ and BDPQ score lower" from an unexplained weakness into a
statement about the benchmark: one of the six properties is categorically harder than the others,
and the task ordering follows from which tasks include it. It costs no extra compute and is the
only analysis here that says something about MuMOInstruct rather than about us.

---

### 4.5 Does the image help during *training*? (Task 4d, 2026-11-30)

§4.1 removed the image at **inference** only. That cannot distinguish "the image is useless" from
"the image scaffolded training and the model no longer needs it at test time." 4d settles it by
training a model that never sees an image at all.

**Design.** `scripts/noimage/make_noimage_dataset.py` drops the `images` key and removes the single
`<image>` line, leaving every other byte identical. The constant phrase " shown in the image" is
**kept** (it is identical across all 745,260 rows, so it carries no information; keeping it makes
image *presence* the only variable). Same CPT base, same LoRA, same 23,290 steps at global batch 32,
lr 5e-5, seed 42. Trained in 11.3 h; `eval_token_acc` 0.9694 vs the §4.3 arm's 0.9696.

**Result.** Beam = 20, best-of-20, IND/`seen`, n = 2,496 instances. All arms scored against one
merged oracle table, so the columns are directly comparable.

| Model | BDP | BDQ | BPQ | DPQ | BDPQ | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GeLLM3O (published) | 81.4 | 82.6 | 96.2 | 66.6 | 57.4 | 76.8 |
| baseline (real image) | 94.2 | 94.4 | 98.8 | 82.4 | 71.1 | **88.18** |
| + AIMNet2 charges (§4.3) | 93.2 | 93.0 | 99.2 | 83.0 | 69.7 | **87.62** |
| no image (4d) | 92.8 | 93.4 | 97.8 | 80.2 | 72.1 | **87.26** |

Exact McNemar on the paired per-instance outcomes:

| Comparison | Δ (pts) | only A | only B | p |
| --- | ---: | ---: | ---: | ---: |
| real vs no-image | +0.92 | 149 | 126 | 0.185 |
| real vs AIMNet2 | +0.56 | 112 | 98 | 0.37 |
| no-image vs AIMNet2 | −0.36 | 118 | 127 | 0.609 |

**Reading.** Removing the image from training entirely costs 0.92 points, not significant
(95% CI **[−0.42, +2.24]**). All three arms are statistically indistinguishable and each wins at
least one task — real takes BDP/BDQ, AIMNet2 takes BPQ/DPQ, no-image takes BDPQ, the hardest. That
alternation is noise, not a modality effect. The defensible claim is bounded: **the image is worth
at most ~2 points and cannot be distinguished from zero.**

All four systems share the same task ordering (BPQ easiest, BDPQ hardest), which is the §4.4
DRD2 bottleneck reappearing — a property of the benchmark, not of any model.

**Comparability of the arms (important).** The four arms do not control the same thing:

| Comparison | Models | Isolates | Strength |
| --- | --- | --- | --- |
| real vs no-image | two, trained identically but for the image | image in training **and** test, both in-distribution | **the clean one** |
| real vs blank/mismatch (§4.1) | one model, test-time swap | sensitivity to perturbed input | confounded |
| no-image vs blank | two models, one perturbed | nothing cleanly | weakest |

Two consequences. (1) The §4.1 mismatch result (−4.3 pts, p = 5.4e-08) shows the model is disturbed
by a *wrong* image, but the mismatch arm was trained on consistent pairs and tested on inconsistent
ones — an out-of-distribution input, and any model degrades under OOD input. It is **not** evidence
that the model extracts information from the depiction. Separating those needs a trained mismatch
arm (~11 h). (2) The headline should rest on **real vs no-image**, which is unaffected.

**Caveats.** Single training runs with no seed-variance estimate, so a 0.92-point gap cannot be
compared against run-to-run noise; a second baseline seed (~11 h) is the cheapest fix. The GeLLM3O
row is published reference, not rerun. n = 2,496 counts (molecule, task) **instances**, not
molecules — only 1,937 sources are unique, so discordant pairs are mildly clustered and exact
McNemar is slightly anti-conservative; this can only lower p, so the nulls are safe. The
partner-checkpoint question (§7) is load-bearing: if the baseline arm used different
hyperparameters, §4.3 and §4.5 both compare a modality difference confounded with a training
difference.

**Artifacts.** `docs/artifacts/noimage_mcnemar.json` (4-arm), `docs/artifacts/three_arm_mcnemar.json`.

---

### 4.6 How much of the headline is hindsight? (Task 4c part 1, 2026-12-06)

Every SR in §4.1–§4.5 — ours and GeLLM3O's — is **best-of-20 with oracle selection**: a molecule
counts as solved if *any* of the 20 beams improves every property, and the oracle reveals which.
No user has that oracle. At deployment you pick one candidate and synthesize it. This section
recomputes the same metric under selection rules a user could actually apply.

`beam` is the model's own ordering (HF beam search sorts by mean per-token log-probability). That
is **typicality, not quality** — the model never sees the oracles.

**Result.** `scripts/eval_protocol/sr_ladder.py`, n = 2,496 instances, IND/`seen`.

| arm | SR@1 | SR@2 | SR@5 | SR@10 | SR@20 | random beam | **@20 − @1** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| real | 44.03 | 57.69 | 73.68 | 82.17 | **88.18** | 40.14 | 44.15 |
| + AIMNet2 charges | 45.71 | 58.21 | 73.88 | 82.65 | **87.62** | 41.44 | 41.91 |
| no image | 42.39 | 55.77 | 72.00 | 81.29 | **87.26** | 38.93 | 44.87 |

SR@20 reproduces §4.5's headline exactly, by an independent code path — the table's correctness
check.

**Two findings.**

1. **Half the reported performance is hindsight.** 88.2% → **44.0%** when the model must commit to
   one candidate. The protocol roughly doubles apparent capability, and it is GeLLM3O's protocol
   too, so their 76.8% carries the same inflation.
2. **The model cannot rank its own outputs.** SR@1 = 44.03 against a random-beam floor of 40.14:
   beam rank is worth **+3.9 points over guessing**. The model usually *produces* a working
   candidate and usually cannot *identify* it. That 44-point gap between generation and selection
   is the entire case for physics reranking (4c part 2).

**Does the modality conclusion survive realistic selection?** Tested, because the arm ordering
flips at SR@1. Significance uses `scripts/ablation_eval/cluster_bootstrap.py`, which resamples the
**1,937 unique source molecules** rather than the 2,496 instances: an instance is a (molecule,
task) pair, 371 molecules appear in more than one task, and exact McNemar's independence
assumption is therefore violated in the anti-conservative direction. Every p below rose relative
to McNemar, confirming that diagnosis.

| k | comparison | Δ | p (cluster bootstrap) | 95% CI |
| --- | --- | ---: | ---: | --- |
| 1 | real vs no-image | +1.64 | 0.179 | [−0.69, +4.06] |
| 1 | real vs AIMNet2 | −1.68 | 0.146 | [−3.94, +0.60] |
| 1 | **AIMNet2 vs no-image** | **+3.33** | **0.0042** | [+0.97, +5.75] |
| 20 | real vs no-image | +0.92 | 0.222 | [−0.57, +2.36] |
| 20 | real vs AIMNet2 | +0.56 | 0.394 | [−0.68, +1.82] |
| 20 | AIMNet2 vs no-image | +0.36 | 0.625 | [−0.98, +1.74] |

**Yes — the §4.5 answer is unchanged.** `real vs no-image` is null at both budgets. The image adds
nothing under realistic selection either.

**One cell is significant, and we do not claim it.** AIMNet2 beats no-image by 3.3 points at SR@1
(p = 0.0042; Bonferroni over all six tests, 0.025). It survives clustering, but we decline to
build on it: the image-only arm sits statistically **between** the two and is distinguishable from
neither, which is the signature of an underpowered comparison rather than a real ordering; the
comparison was **post-hoc**, run because the ordering flipped; and with one seed per arm we have
no run-to-run variance against which to judge a 3-point swing. Report it, attribute nothing.

**For the poster.** The ladder is a statement about MuMOInstruct's protocol, not about us, and it
applies to the published baseline equally. Quote both numbers: *88.2% best-of-20 with oracle
selection, 44.0% for the model's single best guess.*

**Caveat.** Beam search's length normalization biases the top beam toward uniformly-confident
sequences, which in SMILES favours shorter, more conventional strings — a property of the decoder,
not of the chemistry.

**Artifacts.** `docs/artifacts/sr_ladder.json`, `docs/artifacts/cluster_bootstrap.json`.

### 4.7 Beam sweep and iterative refinement (Phase D, partner, 2026-12-07)

Two runs by the partner, code on `main` under `scripts/iter_beam/`: the published protocol swept
to wider beams, and greedy iterative optimization where each step re-feeds the previous output
(re-rendering a fresh PNG for the image arm). Same 2,496 IND/`seen` instances throughout.

#### Widening the beam closes the modality gap to zero

| beam | no image | image | gap |
| ---: | ---: | ---: | ---: |
| 20 | 87.14 | 87.86 | **+0.72** |
| 40 | 91.02 | 91.71 | **+0.69** |
| 60 | 92.55 | 92.99 | **+0.44** |
| 80 | 93.15 | 93.07 | **−0.08** |

Both arms converge to ~93.1 and the image's lead decays to nothing, then reverses. **This is the
strongest modality evidence we have.** If the depiction carried information absent from the SMILES,
the image arm would reach molecules the text arm cannot and the gap would hold or widen as the pool
grows. Instead the text arm catches up completely — the image was buying a small head start, not
extra reach. The beam-20 gap also reproduces §4.6's bootstrap on an independent run (+0.72 here,
+0.92 there, p = 0.22).

#### The sweep supplies its own noise floor

SR@k is **not nested** here: a beam-80 search is a different search, not beam-20 plus 60 more
candidates, so SR may fall as k rises — and it does. Within the image arm, BDP drops 97.39 → 96.79
and BDQ drops 95.00 → 94.40 from beam 60 to 80, with nothing changed but beam width. **A per-task
effect below ~0.6 points is indistinguishable from protocol jitter**, which is the scale of the
whole modality gap.

Per-task gaps are inconsistent in sign at every width, and scatter wider as they average to zero:

| beam | BDP | BDQ | BPQ | DPQ | BDPQ | mean |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | +1.40 | +1.00 | +0.60 | +3.00 | −2.40 | +0.72 |
| 80 | +0.40 | −3.40 | −0.20 | +0.20 | +2.61 | −0.08 |

BDPQ swings from −2.40 to +2.61 — a five-point reversal on one task, same two models.

#### The headline grows with the budget and does not converge

87 → 91 → 93 as the beam widens. SR@80 means an oracle screened 80 molecules per target. The
model's own top pick stays near 44% (§4.6) regardless of beam width. **Quadrupling the beam buys
+5.3 points of reported success and zero points of deployable capability.** Same argument as §4.6,
now demonstrated rather than inferred.

#### Iterative refinement loses to beam search at matched oracle budget

`SR(t)` in the iterative run is **cumulative** (`micro_SR_cum`): solved if *any* of steps 1..t
worked, with an oracle revealing which. That is §4.6's hindsight structure again, accumulated over
sequential steps. Lining the two protocols up at equal numbers of oracle-scored candidates:

| candidates | beam, image | beam, no image | iterative, image | iterative, no image |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 44.03 | 42.39 | 44.15 | 41.03 |
| 2 | 57.69 | 55.77 | 52.80 | 49.28 |
| 3 | 65.54 | 63.70 | 58.65 | 54.41 |
| 4 | **70.35** | 68.31 | **58.85** | 57.25 |

At one candidate the protocols agree (greedy ≈ beam top-1). After that beam search pulls away:
**70.35 vs 58.85 at four candidates — 11.5 points — and iterating costs four sequential forward
passes against beam's one.** The match is on *oracle evaluations*, not generation compute (SR@4
takes the top 4 of a beam-20 decode); oracle calls are the quantity that stands in for assays, so
that is the meaningful axis. **Conclusion: refinement is a worse use of a candidate budget than
breadth.** Phase D does not change the Phase B/C conclusions and should not headline the poster.

#### One anomaly, not yet explained

Cumulative increments decay smoothly for the no-image arm (+8.25, +5.13, +2.84) but cliff for the
image arm (+8.65, +5.85, **+0.20**). A cumulative curve should not do that. The likely cause is
mechanical rather than chemical: `infer_iterative_greedy.py` stops chains on invalid output
(`terminated_after_invalid`) and carries fixed points forward (`fixed_point_carry`), and a stopped
chain can never add a new success. The image arm re-renders its own output as a PNG at every step,
which the no-image arm has no analogue of — a plausible route to earlier fixed points. Until the
step-4 `status_counts` / `copy_prev_pct` / `cycle_pct` are checked, **the +1.60 gap at t = 4 should
not be read as convergence.**

#### Asked of the partner

- Step-wise SR (`micro_SR_step`) alongside cumulative — if it is flat while cumulative climbs,
  iteration generates lottery tickets rather than better molecules.
- Chain-status counts at each step, both arms (resolves the anomaly above).
- Paired-test output; `analyze_iter_beam.py:138` already implements the cluster bootstrap.
- Which oracle cache was used. Their no-image t = 1 of 41.03 vs our 42.39 is a larger discrepancy
  than greedy-vs-beam-top-1 should produce.

**Bottom line.** The beam sweep converts §4.5's statistical null into a mechanistic one: the two
arms do not merely score alike, they converge to the same ceiling. The image buys a head start of
under a point, inside the protocol's own noise. **A second training seed remains the only thing
that would let us put a number on that head start rather than bounding it.**

### 4.8 Do the successes survive a physics filter? (Task 4c part 2, 2026-12-07)

§4.6 showed half the headline is oracle hindsight. This asks whether what remains is *chemistry*.
MuMOInstruct applies no plausibility gate, and its oracles are 2D graph models that will score a
structure no chemist would draw.

**Method.** Every candidate SMILES across the three arms (103k unique) → RDKit ETKDGv3 + MMFF
conformer → AIMNet2 (wb97m-d3) relaxation. The score is the **element-normalized energy residual**
(per-atom energy minus that element's mean, averaged over heavy atoms), with cuts calibrated on the
**184,216 real source molecules** — so "implausible" means *unusual against actual drug-like
chemistry*, not an arbitrary threshold. Three further flags need no threshold at all: RDKit cannot
embed it, the relaxation did not converge, or the relaxed geometry has an atomic clash.

| arm | SR | p95 | p99 | p99.9 | coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| image + SMILES | 88.18 | 84.90 (−3.29) | **86.54** (−1.64) | 87.10 (−1.08) | 96.5% |
| + AIMNet2 charges | 87.62 | 85.10 (−2.52) | **86.38** (−1.24) | 86.58 (−1.04) | 96.5% |
| no image | 87.26 | 84.50 (−2.76) | **85.82** (−1.44) | 86.22 (−1.04) | 96.2% |

Flag incidence among winning candidates at p99:

| arm | high residual | **embed fail** | unconverged | clash | unsupported element |
| --- | ---: | ---: | ---: | ---: | ---: |
| image + SMILES | 1.1% | **6.4%** | 0.4% | 0.0% | 0.0% |
| + charges | 1.1% | **6.2%** | 0.3% | 0.0% | 0.1% |
| no image | 1.2% | **6.3%** | 0.3% | 0.0% | 0.0% |

**Four findings.**

1. **The headline survives.** 1.64 points at p99 (88.18 → 86.54, 41 of 2,496 instances). Reported
   success is not propped up by chemical nonsense. A negative result, and stated as one.
2. **The real signal is geometric, not energetic.** Energy residual flags ~1.1% of winners, but
   **6.2–6.4% cannot be embedded by RDKit at all**, against **1.9%** of real source molecules —
   a **3.3× elevation requiring no threshold**. The conformer stage was meant to be plumbing; it
   turned out to be the measurement.
3. **Generation quality is a property of the task, not the modality.** Embed-failure rates are
   6.4 / 6.2 / 6.3% — indistinguishable across arms. Neither the depiction nor quantum-chemical
   charges make the chemistry more physical. With §4.7, the modality gap is now null on four
   independent axes: oracle SR, SR@1, wide-beam ceiling, and physical plausibility.
4. **Filtering hides no modality effect.** real − no-image is +0.92 unfiltered, +0.72 at p99.

**The single-conformer shortcut is justified, not assumed.** One conformer gives a local minimum,
so the residual is an upper bound, loosest for flexible molecules. Re-running 1,929 molecules at
20 ETKDG seeds: mean residual drop **+0.0077 eV/atom** (median +0.0057, p90 +0.0147) — **2.5%** of
the reference's median→p99.9 spread. Verdict flips to plausible: 25 at p95 (1.30%), **6 at p99
(0.31%)**, 1 at p99.9 (0.05%). The flip rate *among flagged* molecules is 14.6% at p99, but
residual accounts for only 1.1% of flags, bounding the SR effect below 0.1 points. Reference and
candidates are both single-conformer, so the comparison is internally consistent.

**Two bugs this surfaced, both now fixed in the pipeline** (§3):

- `EmbedMolecule` can raise a C++ `Invariant Violation` on pathological geometry, which killed the
  worker pool and segfaulted. Caught and recorded as `embed_error`. It never fired on curated
  source molecules — only generated candidates are this broken.
- AIMNet2 covers a restricted element set. 52 candidates fall outside it, including a cholesterol
  skeleton with a ring carbon replaced by **calcium** and twenty **tributylstannyl** pyrimidines.
  They are now flagged `unsupported_element` rather than passing as "no features". At 0.0–0.1% of
  winners they do not move SR, but they are the clearest illustration of what unconstrained SMILES
  editing produces — and the oracles scored them without complaint.

**Artifacts.** `docs/artifacts/plausibility.json`, `docs/artifacts/ensemble_sensitivity.json`.
**Driver.** `scripts/eval_protocol/run_4c.sh`, `run_4c_allarms.sh`.

### 4.9 Every gate at once — the honest number (2026-12-07)

§4.6 and §4.8 each remove one allowance the published metric grants. A third has been sitting in
§2.2 unmeasured: success requires a **strictly positive** change with **no magnitude threshold**,
so a plogP gain of 1e-6 counts. `scripts/eval_protocol/combined_gate.py` applies all three gates
separately and together, so the headline can be quoted against one number instead of three
scattered caveats.

| gate | meaning |
| --- | --- |
| magnitude | improvements must survive rounding to 2 decimals (GeLLM3O report this variant themselves) |
| similarity | Morgan/Tanimoto to the source ≥ 0.4 — the prompt asks for minimal change; nothing enforces it |
| plausibility | the AIMNet2 filter of §4.8 at the p99 reference cut |

**Result** (n = 2,496, IND/`seen`). `published` reproduces §4.1's headline exactly — the table's
correctness check.

| arm | published | magnitude | similarity | plausibility | **ALL** |
| --- | ---: | ---: | ---: | ---: | ---: |
| image + SMILES | 88.18 | 78.77 | 86.90 | 86.54 | **75.80** |
| + AIMNet2 charges | 87.62 | 78.65 | 86.54 | 86.38 | **75.88** |
| no image | 87.26 | 78.00 | 86.06 | 85.82 | **74.88** |

Dropping oracle selection as well (§4.6), i.e. the model's own single best guess under all three
gates:

| arm | published @20 | **ALL @20** | published @1 | **ALL @1** |
| --- | ---: | ---: | ---: | ---: |
| image + SMILES | 88.18 | 75.80 | 44.03 | **32.85** |
| + AIMNet2 charges | 87.62 | 75.88 | 45.71 | **33.89** |
| no image | 87.26 | 74.88 | 42.39 | **30.81** |

**Findings.**

1. **Magnitude is by far the largest gate** — −9.41 points on its own, against −1.64 for
   plausibility and −1.28 for similarity. The weakness of the published metric is not that it
   accepts bad molecules; it is that it accepts **arbitrarily small improvements**.
2. **The model does keep changes minimal.** Tanimoto to source averages 0.62 across winning
   candidates and only 3.1% fall below 0.4, so the similarity gate costs little. A real positive
   result: the "minimal structural change" instruction is being followed even though nothing
   enforces it.
3. **The gates are largely independent.** Applying all three costs 12.4 points versus 9.4 for
   magnitude alone, so each removes a mostly different set of successes.
4. **The modality conclusion is unmoved.** real − no-image is +0.92 published and +0.92 under all
   gates. Gating reveals no hidden difference between the arms.

**For the poster — one line.** *88.2% as published; **75.8%** once improvements must be visible at
two decimals, the molecule must stay similar to its source, and the geometry must be physically
reasonable; **32.9%** if the model must also pick its own candidate without an oracle.*

All three gates are ones the baseline would face equally — this is a statement about the
MuMOInstruct protocol, not about our system.

**Artifact.** `docs/artifacts/combined_gate.json`.

### 4.10 Can physics pick the winner? (physics reranking, 2026-12-07)

§4.6 exposed a **44-point gap** between what the model generates (88.18 with an oracle choosing
among 20 beams) and what it selects (44.03 from its own top beam). That gap is the single largest
number in this study. If a chemistry prior could close part of it, we would have a non-oracle SR@1
worth reporting. `scripts/eval_protocol/rerank.py` tests exactly that: replace beam rank with a
descriptor-based choice over the same 20 candidates, changing **nothing** about generation.

**What was actually run.** No generation, no training, and no new AIMNet2 inference. The 20 beams
per instance were generated back in §4.1 and their AIMNet2 features were computed in 4c part 1/2;
this experiment is a **pure re-selection pass over artifacts that already existed on disk**. For
each of the 2,496 instances it walks the 20 stored predictions, parses each to a canonical SMILES,
looks up that molecule's cached descriptors, applies each ranking rule to choose exactly one
candidate, and asks the cached oracle table whether that one candidate succeeded. Seven rankers ×
3 arms over the same fixed candidate pool, so every column below is the *same generations* scored
under a *different choice rule*.

| ranker | rule — pick the candidate with... |
| --- | --- |
| `random` | *(not a pick)* the mean success rate over all 20 beams — the floor |
| `likelihood` | the best beam rank, i.e. the model's own first choice — reproduces SR@1 |
| `valid_first` | the best beam rank **among** those that parse and embed in 3D — hygiene, not physics |
| `residual` | the lowest element-normalized AIMNet2 energy residual (§4.8), beam rank breaking ties |
| `strain` | the lowest strain energy, E(initial) − E(relaxed) |
| `tanimoto` | the highest Morgan/Tanimoto similarity to the source molecule |
| `oracle` | *(not a pick)* success if **any** of the 20 worked — reproduces SR@20, the ceiling |

Rankers are constrained to be **oracle-free** — no RDKit QED (a target property in 4/5 IND tasks)
and no SA score (it sits inside plogP). The headline comparison is `residual` − `valid_first`, not
`residual` − `likelihood`: the physics rankers inherit validity filtering for free, and charging
that to physics would overstate it.

**Why it took one minute, not the ~25 I estimated.** The estimate was wrong — it priced in
conformer generation and AIMNet2 evaluation, which had already been paid in 4c parts 1 and 2
(~37.8k molecules, several GPU-hours). What remains is 49,920 dictionary lookups plus one RDKit
parse and one cached fingerprint per beam. Nothing in this script touches a GPU or builds a
conformer. The speed is not a sign the run was truncated: it processed all 2,496 × 20 beam slots,
and the `likelihood`/`oracle` columns reproduce the independently-computed SR@1 and SR@20 to the
decimal, which is only possible if every instance was scored.

**Coverage, and proof the null is not degenerate.** A reranker that cannot distinguish its
candidates would return the incumbent's score and look like a null for a trivial reason, so:

| check | value |
| --- | ---: |
| beam slots scored (2,496 × 20) | 49,920 |
| parsed to a valid SMILES | 46,425 (93.0%) |
| had a usable cached 3D descriptor | 41,410 (83.0%) |
| mean *distinct* molecules among an instance's 20 beams | 18.33 |
| instances with no scorable candidate at all | 54 (2.2%) |
| **`residual` chose a different molecule than `valid_first`** | **2,278 / 2,496 (91.3%)** |

The last row is the important one. The physics ranker actively overrides the model's choice in
nine instances out of ten and still lands on the same success rate. This is a genuine null — the
descriptor moves the selection a great deal and moves the outcome not at all.

**Result** (n = 2,496, IND/`seen`, all 20 beams scored).

| arm | random | likelihood | valid_first | **residual** | strain | tanimoto | oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| image + SMILES | 40.14 | 44.03 | 44.59 | **44.27** | 38.46 | 30.57 | 88.18 |
| + AIMNet2 charges | 41.44 | 45.71 | 46.31 | **46.59** | 40.58 | 32.01 | 87.62 |
| no image | 38.93 | 42.39 | 44.03 | **47.04** | 39.22 | 29.49 | 87.26 |

Physics effect (residual − valid_first, i.e. the gain from *ranking* on energy rather than merely
*filtering out* un-embeddable molecules): **−0.32 / +0.28 / +3.01**.

**Findings.**

1. **Physics reranking does not close the gap.** Three arms give three different answers
   straddling zero. Against the ~0.6 pt empirical noise floor (§4.6, SR@k non-nesting) the
   real and AIMNet2 arms are flat; the no-image +3.01 is an outlier with no mechanism — there is
   no reason the arm *without* images should be the one energy helps.
2. **The descriptor separates, but selection on it buys nothing.** Successful candidates average
   an element-normalized residual of 0.0035–0.0049 eV/atom against 0.0170–0.0214 for failures — a
   consistent ~4× separation in every arm. This is the sharpest form of the result: **the physics
   signal is real and the oracles are not listening to it.** Separation on the margin does not
   translate into selection value when the top-20 beams are already a narrow, chemically similar
   set.
3. **A tempting mechanism, falsified.** plogP = logP − SA − ring penalty, so the SA term is the
   one mechanical path from a strain-like 3D descriptor to oracle success; BBBP/DRD2/QED offer
   none. BDQ is the only IND task without plogP, so the hypothesis predicts residual should fail
   there and only there. It does for two arms and reverses for the third:

   | task | has plogP? | real | + AIMNet2 | no image |
   | --- | --- | ---: | ---: | ---: |
   | bbbp+drd2+plogp | yes | +1.60 | +1.00 | +3.61 |
   | bbbp+drd2+plogp+qed | yes | +0.40 | +0.20 | +1.40 |
   | **bbbp+drd2+qed** | **no** | **−6.40** | **−3.40** | **+5.60** |
   | bbbp+plogp+qed | yes | +4.01 | +1.60 | +6.01 |
   | drd2+plogp+qed | yes | +1.60 | +5.01 | +6.61 |

   A mechanism that reverses sign between arms on the same task is not a mechanism; at n ≈ 500 per
   cell these are sampling swings. Recorded because the negative result is load-bearing: we cannot
   claim the oracles smuggle in synthesizability either.
4. **Filtering beats ranking, barely.** `valid_first` (prefer the top beam that RDKit can embed in
   3D) gains +0.56 / +0.60 / +1.64 — small but positive in all three arms, and free. Ranking on
   energy among those survivors adds nothing on top.
5. **Strain and similarity are actively harmful** (−5.6 and −13.5 points). Successes are *less*
   similar to the source than failures (0.62 vs 0.63): the most conservative edit is the one that
   did not change enough to improve anything.

**Conclusion.** The generation–selection gap is **not** closeable by chemistry priors, because the
quantity being selected for is a 2D oracle score, not a physical property. Any real improvement in
non-oracle SR@1 has to come from a better-calibrated model, not a better post-hoc filter. This
also closes the last open thread from §4.8: the physics features we computed are chemically
informative and evaluation-irrelevant at the same time, and that tension is itself the finding.

**Artifact.** `docs/artifacts/rerank.json`. **Script.** `scripts/eval_protocol/rerank.py`.

---

## 5. Risk register

### ✅ Closed (verified 2026-11-26)

- **~~No eval code~~.** `score_ind_tasks.py`, `mumo_property_oracles.py` and `parallel_oracles.py`
  landed in commit `4425056`. The scorer **recomputes** source properties rather than trusting the
  rounded `source_value` in the data, uses strict improvement (`sign*(a-b) <= 1e-12`, ties fail),
  and takes best-of-N via `any(...)`. Matches GeLLM3O's definition.
- **~~Oracle mismatch~~** *(pending one calibration run)*. The oracles load GeLLM3O's **own assets**:
  `clf_py36.pkl` for the DRD2 SVM (with py36→modern sklearn shims) and their `properties.py` for
  QED/DRD2. plogP is reimplemented with the published ZINC normalizers **and** reproduces
  NetworkX 2.x `cycle_basis` root selection — a subtle detail that would silently diverge on nx3.
  BBBP/HIA/Mutag use pinned `admet-ai==1.3.1` (`BBB_Martins`, `HIA_Hou`, `AMES`), version-enforced
  at runtime. `MuMOOracles.calibrate()` requires all six properties within 0.01 of GeLLM3O's
  published `examples/bbbp+drd2+qed-props.csv` across 64 molecules and **raises** otherwise.
  That is empirical proof of oracle equivalence, not an argument for it.
- **~~n = 2,496 vs 2,500~~.** BDQ has 500; BDP/BPQ/DPQ/BDPQ have 499 each. A 0.16% denominator
  difference. Note it in the supplement and move on.
- **~~Train/test contamination~~.** Zero exact-SMILES overlap: 0 / 7,110 test sources appear as
  train sources, and 0 appear as train *targets*. Clean.
- **~~Training data provenance~~.** Per-task pair counts match GeLLM3O's Table 2 **exactly** on all
  ten evaluated tasks (BDP 2064, BDQ 4472, BPQ 4048, DPQ 2114, BDPQ 624; MPQ 3132, BDMQ 601,
  BHMQ 191, BMPQ 373, HMPQ 234). This is the official MuMOInstruct training split, used verbatim.

### 🔴 Open

1. **Unattributed gains.** We beat P(4) by 11.6 pts, but four things differ at once: modality,
   base model (Qwen3.5-4B 2026 vs Mistral-7B 2024), task coverage, and 1.68M images of OCSR
   pretraining. Nothing currently isolates the image. **This is now the main scientific gap.**
2. **Competing hypothesis.** CPT may have produced a chemistry-adapted *language* backbone, with
   the test-time image contributing little. A blank-image eval separates this in one pass.
3. **CPT-corpus contamination.** CPT used 1M PubChem molecules; MuMOInstruct test molecules come
   from ZINC, which overlaps PubChem. Not label leakage (CPT is image→SMILES transcription), but
   "has already learned to parse this structure" is a real edge the baselines lack. VLSR itself
   filtered its FEP set to ECFP4 < 0.7 against CPT molecules. **Needs the CPT molecule list from
   the partner** — the only contamination axis still unchecked.
4. **⚠️ All five OOD tasks are in our training data** (MPQ 3,132 rows, BDMQ 601, BHMQ 191,
   BMPQ 373, HMPQ 234). GeLLM3O-P(6) *deliberately excludes* these combinations. Consequences:
   - **We cannot report any OOD result**, and must never compare against their Table 4.
   - Our model is a **63-task** generalist vs. P(6)'s 58 and P(4)'s 15. State this plainly;
     it is a training-mixture difference, not a bug.
   - Our IND-seen comparison is unaffected.

### Training mixture (for the methods section)

745,260 rows = 344,632 unique (source, target) pairs × ~2.16 instruction paraphrases.
177,370 unique source molecules. Rows by number of properties:

| n properties | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rows | 492,638 | 201,107 | 44,731 | 6,288 | 476 | 20 |

Only **6.9%** of training rows are multi-property (≥3), and only **1.8%** (13,322) are on the five
IND tasks. GeLLM3O trains with 5 instruction paraphrases per task vs. our 2.16 — worth a sentence.

---

## 6. Plan

| Phase | Status |
| --- | --- |
| A — Evaluation | ✅ done (partner). Headline SR in §4; outstanding artifact requests in §7. |
| B — Modality ablation | ✅ done 11-27. Results in §4.1–§4.2. |
| C / 4b — AIMNet2 features as input | ✅ done 11-29, **null**. Results in §4.3. |
| C / 4e — Per-task failure modes | ✅ done 11-29. DRD2 is the bottleneck. Results in §4.4. |
| C / 4c — AIMNet2 at evaluation | ✅ part 1 (SR ladder) → §4.6. Part 2 (plausibility filter) → §4.8. Physics rerank → §4.10 (null). All 12-06/07. |
| C / 4d — No-image training arm | ✅ done 11-30, **null**. Results in §4.5. Now the headline result. |
| C / 4a — Region-module mini-ablation | ⚠️ dropped unless everything else lands early. |
| D — Iterative optimization | ⬜ open. |
| E — Poster (due Dec 8) | ⬜ open. |

### Remaining work

Eight days to the poster (Dec 8). **4e** ✅ 11-29 → §4.4; **4d** ✅ 11-30 → §4.5 (11.3 h, now
the headline). Remaining, by expected value per GPU-hour:

1. **Partner checkpoint provenance (§7)** — free, and load-bearing. If the baseline arm's
   hyperparameters differ, §4.3 and §4.5 both confound modality with training config.
2. **4c — AIMNet2 at evaluation** — part 1 (SR ladder) ✅ 12-06 → §4.6 (44-point
   generation-vs-selection gap); part 2 (plausibility filter) ✅ 12-07 → §4.8 (headline survives,
   −1.6 pts; embed failure 3.3× elevated); physics reranking ✅ 12-07 → §4.10 (**null** —
   −0.32/+0.28/+3.01 across arms; the residual separates successes from failures ~4× but
   selecting on it gains nothing). The prediction "expect little, the oracles are 2D" was
   correct. **4c is complete.**
3. **Second baseline seed** (~11 h) — gives the run-to-run variance the two nulls currently lack.
4. **Trained mismatch arm** (~11 h) — would turn the §4.1 mismatch observation into a result
   rather than a possible OOD artifact. Only if 2 and 3 land first.
5. **4a — region module** — dropped unless everything else lands early.

> **⚠️ All six oracles are pure 2D graph functions** — `plogp` = Crippen MolLogP − SA score −
> ring penalty; `qed` = RDKit 2D descriptors; `drd2` = SVM on ECFP; `bbbp`/`hia`/`mutagenicity` =
> ADMET-AI D-MPNN over the molecular graph. **No conformation appears anywhere in the targets.**
> This weakens the AIMNet2-as-input direction generally: 3D physics has no causal path to a
> quantity defined on the graph. Partial charges survive as an *inductive bias* argument
> (electronics correlate with the substructures the oracles key on); conformational strain does
> not. Record this honestly in the supplement rather than letting a referee find it.

**4e. Per-task failure modes** — ✅ **DONE (2026-11-29). See §4.4.** The pre-registered
hypothesis below was **refuted**: the bottleneck is DRD2, not a plogp/QED trade-off. The original
text is kept so the prediction stays on the record.

*Plan as written, before the analysis ran (the two SR figures below are the §4.3 feature arm;
§4.4 reports the baseline arm):*

DPQ (83.0) and BDPQ (69.7) are the two low scores, and we currently report them without
explaining them. BDPQ is a conjunction of four strict improvements, so a low number is expected;
what is unknown is *which* property blocks each failure. The oracle values for all 49,920
candidates exist in `oracles.json`, so for every failed molecule we can record which objectives
were satisfied and which were not, and tabulate the blocking property per task.

Hypothesis worth stating before looking: plogp and QED pull against each other (plogp rewards
lipophilicity and ring count, QED penalises both), so BDPQ failures should concentrate on one of
those two rather than spreading evenly. If that holds it is a real finding about the benchmark,
not about our model, and it is the strongest available answer to "why are these two tasks low?".
Cost: minutes of CPU. This should be done before any further training.


**4c. AIMNet2 at evaluation** — ✅ **DONE (2026-12-06/07). See §4.6, §4.8, §4.10.** Both
outputs below were produced; the reranking half returned a null. Original plan text follows.

*(P2 — cheap, no training; candidates and oracles already exist).*
Score the ~50K already-generated candidates. Two outputs neither paper has:
(i) a **chemical plausibility filter** — GeLLM3O's SR has no similarity or plausibility gate at
all; (ii) a **non-oracle SR@1** via physics-based reranking of the 20 beams, which addresses the
fact that best-of-20 oracle selection is unrealistic. Present alongside the comparable SR, never
instead of it.

**4d. No-image training arm** *(P3 — one training run, ~15–20 h unattended).*
Train the same recipe with the image removed entirely: same CPT base, same 745,260 rows, same
hyperparameters, SMILES-only prompts. Shorter sequences than the baseline, so cheaper than the
§4.3 run.

**What it adds over §4.1, which is less than it first appears.** The blank-image ablation tests
the *trained* model with the image withheld at inference. If the depiction shaped the weights
during training — scaffolding — that benefit is already in the weights, and blanking the input at
test time cannot remove it. So `blank ≈ real` is fully consistent with "images helped training a
lot," and 4d is the only experiment that separates the two.

**But the prior favours another null.** The ViT and aligner are frozen, so the image arrives as
fixed CPT-derived tokens and SFT only learns how much to use them — and §4.1 shows it learned to
use them very little. A model that leaned on image-derived features while training would usually
still lean on them at inference.

**Run it for the asymmetry, not the confirmation.** A null adds one sentence: images contribute
nothing at training *or* inference. A non-null — say 84% — is the most interesting result in the
project, because it would mean the image teaches something the model then internalises, partially
rescuing the vision claim. Cheap shot at a surprise, on GPUs that would otherwise idle.
**Cut this first** if GPU time becomes contested; it has the lowest expected information per hour
of the three.


**4a. Region-module mini-ablation** *(dropped unless everything else lands early — it is
the only remaining item that needs both an annotation pipeline and a training run).*
Subsample ~100K rows, generate RDKit box annotations, train with and without the auxiliary
losses for matched step counts, compare. Feasible only because the partner has the Stage II code.
Blockers: the renderer in `demo_single.py` discards the atom→pixel mapping needed for boxes;
GPU time.

**Conformer ensembles — feasible but declined (2026-11-26).** The measured throughput does make
an ensemble affordable (20 conformers ≈ 7.6 GPU-h + ~9 CPU-h; a proper 50–200 conformers is
20–75 GPU-h). It is declined anyway, because the oracles are 2D (see above) so strain has no path
to the metric, and because it competed with Phase B. If revisited, compute
**Boltzmann-weighted charges** over the ensemble — not strain — since that denoises a feature we
actually feed the model.

> **Scheduling:** conformer generation is CPU-only and free to background. AIMNet2 relaxation and
> feature extraction are **GPU work that competes with Phase B inference and any training run.**

> **Thanksgiving break (Nov 26–29) — spent.** It went to Phase B, the §4.3 training run and the
> AIMNet2 regeneration, as planned. Remaining GPU work shares the box with other users again, so
> default to GPUs 0,1 during working hours.

### ✅ Phase D — Iterative optimization (DONE 2026-12-07, owned by partner) → §4.7

Ran as greedy 1–4 steps plus a beam sweep to 80, both arms. The compute-matching caveat below was
the right worry and is now handled: §4.7 compares at equal **oracle-scored candidates**, and
iterative refinement loses to beam search by 11.5 points at a budget of four. Phase D therefore
does not change the Phase B/C conclusions.

Still outstanding from this phase (asked of the partner, §4.7): step-wise SR, chain-status counts,
paired-test output, and which oracle cache was used. The similarity-to-original question below is
answered in the run's `tanimoto_vs_s0_*` fields but has not been read out yet.

> Original plan: feed outputs back as inputs for 2–4 rounds. Dey et al. name this as an explicit
> limitation (*"Our evaluations are limited to single-step optimization"*), so it's
> well-positioned. **Must be compute-matched** — 2 steps × beam-20 is a 400-candidate budget
> against their 20. Compare against 1-step × beam-40, or report candidate budgets. The interesting
> result is whether similarity *to the original* survives the extra steps.


### Phase E — Poster (Days 10–13)

Figure must match what was built. State clearly that baseline numbers are quoted from Dey et al.
Disclose VLSR authorship.

---

### Completed phases (kept for the methods section)

What follows is the plan as written, retained because the poster's methods and limitations
sections are built from it. The results it produced live in §4.

> **⚠️ Decision (2026-11-26): Phase C does not start until Phase B does.** The attribution
> question is the scientific core and nobody has touched it; Phase C is elaboration on a claim
> we cannot yet support.


#### Phase A — Evaluation (DONE, owned by partner)

**Decision (2026-11-26): the evaluation is finished and we are not redoing it.** The scoring
harness is high quality and self-verifying — `MuMOOracles.calibrate()` *raises* unless all six
properties match GeLLM3O's published reference within 0.01, so an `oracles.json` containing
values cannot exist unless calibration passed.

Two **artifacts** to collect from the partner (minutes, not re-execution):

- [ ] The printed `calibration` block and `metadata.asset_sha256`. This is the supplement's proof
      that our DRD2/plogP/ADMET-AI oracles are Dey et al.'s, and the strongest comparability
      claim we have. It currently exists only on his machine.
- [ ] Confirmation that the scorer did **not** print `INCOMPLETE`. `score_ind_tasks.py` computes
      `success / covered`, not `success / n`, so an incomplete prediction shard would inflate SR
      relative to GeLLM3O's definition.

One thing worth a one-line check: the README's 88.4% is in the **initial** commit, while the
scoring code landed later (`4425056`). Confirm the published number and the committed pipeline
agree, so the poster and the repo report the same thing.

**Deferred, not dropped** (nice-to-have, not blocking):
- Add `Sim` and `Val` to the scorer. GeLLM3O reports Sim 0.52–0.57 (Morgan r=2, 2048-bit, binary)
  over successes only, choosing the candidate with highest summed relative improvement. Beating
  their SR *while* preserving scaffold better is a strong, nearly free result.
- `--raw` is inert (`action="store_true"` with `default=True` can never be `False`).
- **CPT-corpus contamination** — the last unchecked axis. Needs the CPT molecule list from the
  partner; exact-match plus ECFP4 Tanimoto against the 2,496 IND-seen sources, mirroring what
  VLSR did for its FEP set.

#### Phase B — Attribute the gain (Days 3–6). *The core scientific contribution.*

##### Why ablate at all

Our headline is 88.4% vs GeLLM3O-P(4)'s 76.8%. But **four things differ at once** between the
two systems: the image modality, the base model (Qwen3.5-4B, 2026 vs Mistral-7B, 2024), the
training-task coverage (63 tasks vs 15), and 1.68M images of OCSR continued pretraining. The
margin is real; its *cause* is unidentified. As it stands we cannot answer "is it the picture?",
which is the question the project is named after — a reader need only say "that's a two-year
newer base model with more data" and the vision claim evaporates.

Retraining to isolate each variable is impossible in the time available. But one variable can be
isolated for free: **take the finished model and change only what it sees at inference.** Same
weights, same prompt, same decoding — if the depiction carries information the model uses,
removing it must cost accuracy. If it costs nothing, the gain lives in the CPT-adapted language
backbone rather than in vision, which is a different (and still publishable) claim.

This is cheap, needs no training, and is the single experiment that determines what the poster
can honestly assert. It is also the control VLSR runs on itself (Fig. 4c: full 0.842 → random
region input 0.763), so we are applying the framework's own methodology.

**3. Modality ablation — IMPLEMENTED 2026-11-26, ready to run.**

Three beam-20 IND runs on the existing checkpoint. Prompt, SMILES, beams and decoding are
byte-identical across conditions; **only the pixels change.** No training.

| mode | image fed | question it answers |
| --- | --- | --- |
| `real` | the molecule's own depiction | control |
| `blank` | white, identical dimensions | is the image read at all? |
| `mismatch` | a *different* molecule's depiction | does a WRONG image actively mislead? |

- blank ≈ real → the image is not used at inference; the finding becomes **"OCSR pretraining
  transfers to optimization"** — genuine and posterable, just a different claim.
- blank < real → vision contributes; the original claim holds.
- mismatch < blank → the model is actively *using* the depiction, not merely tolerating it.
  This is the condition that separates "ignores the image" from "uses the image", and it is
  the analogue of VLSR's own "random region input" control (0.842 → 0.763).

**Run:** `nohup bash scripts/run_ablation.sh > .../ablation.log 2>&1 &`
(`PER_TASK=200` for a 1,000-molecule fast pass.) Modes run sequentially, each across all
3 GPUs; finished modes are skipped on re-run via a `COMPLETE` marker.

**Measured cost:** 0.27 mol/s/GPU at beam 20 → ~51 min per mode, **~2.6 h for all three**.

Three correctness details that are easy to get wrong and are handled:
- **Substitute images keep the real image's exact dimensions.** Qwen-VL emits a size-dependent
  number of patch tokens, so a differently-sized image would change sequence length and
  confound the comparison. Mismatches are resized to match.
- **The mismatch pairing is global and seeded** (shuffle, then each id points at the next in
  the cycle — a derangement, so no molecule gets its own image). Computed *before* sharding;
  deriving it per-worker would make results depend on `--world`.
- **`image_mode` is written into every output row** and into `decode_policy`, so the three
  prediction sets cannot be confused downstream.

> **⚠️ Scoring requires ONE oracle cache covering all three modes.** Each mode generates
> different molecules, and `score_ind_tasks.py` counts a candidate with no oracle value as a
> non-success — so scoring a mode against a cache built from another mode silently depresses
> its SR. Pass all three prediction dirs to `parallel_oracles.py` in a single call; the runner
> prints the exact command on completion.

**Practical:** `--batch-size 8` OOMs on a 24 GB 3090 at beam 20 even through the script's
OOM-splitting. Use 4, with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (the runner sets
both). Report confidence intervals, especially if using `PER_TASK`.

**4. Attention localization (cheap interpretability).** Extract LLM attention from generated
SMILES tokens back onto image patches; test whether it concentrates on patches covering atoms
that differ between source and target, vs. a random-patch baseline. No training. This is a weaker
but honest version of VLSR's Figure 5 and makes a good poster panel.

#### Phase C / 4b — AIMNet2 features (result: §4.3)

Charges only; the energy-residual variant below was not run and should not be.

- **Scope:** source molecules only (~193K unique, per the 192,996 PNG count) — the target doesn't
  exist at inference, so no feature may be computed on it.
- **Features:** partial charges **+ element-normalized per-atom energy residuals**. Both come
  from the same single-point. Residuals are composition-robust and localized. *Caveat for the
  supplement: AIMNet2's atomic energy partition is model-internal, not a physical observable.*
- **Not useful:** absolute energies (composition-dependent); forces on unrelaxed conformers
  (geometry artifacts); source→target ΔE (target unknown at inference).
- **Injection:** as text in the prompt, aligned to SMILES positions via
  `mol.GetProp('_smilesAtomOutputOrder')`. Requires no architecture change, so `swift sft` works
  unmodified. Will likely need `--max_length` > 1024.
- **Design:** matched-pair ablation — subsample 50–100K rows, train baseline vs. charge-augmented
  for identical steps, evaluate on 200 molecules/task. A null result is informative: it would show
  CPT already supplies the relevant chemistry.

---

## 7. To confirm with partner

**Resolved:** scoring code located (`4425056`) and it uses GeLLM3O's own `clf_py36.pkl` /
`properties.py`; training data verified as the official MuMOInstruct split (per-task pair counts
match Table 2 exactly on all ten evaluated tasks); zero train/test SMILES overlap; base model
confirmed as the VLSR post-CPT checkpoint.

Still open:

- [ ] **Calibration block + `metadata.asset_sha256`** from his oracle run → supplement.
- [ ] **Did the scorer print `INCOMPLETE`?** (`success / covered` vs `success / n`.)
- [ ] Does the README's 88.4% come from the committed scorer, or predate it (`4425056`)?
- [ ] **CPT molecule list**, for the last contamination check (PubChem vs ZINC test set).
- [ ] Is the Stage II localization code and box-generation script reusable as-is? **Task 4a's
      feasibility turns entirely on this.**
- [ ] Measure actual training step time: 50 steps on 2×3090, extrapolate. Converts Phase C
      scheduling from guesswork to a plan.

## 8. Decisions log

| Date | Decision |
| --- | --- |
| 12-06 | **Report SR as a ladder, not one number.** Best-of-20 oracle selection is the only figure comparable to the published baseline, so it stays as the headline; SR@1 is quoted beside it because it is the only figure a user could achieve. |
| 12-06 | **Use the cluster bootstrap for any significant result.** Resampling the 1,937 unique sources rather than the 2,496 instances; exact McNemar stays for nulls, where its anti-conservative bias is harmless. |
| 12-06 | **Do not attribute the AIMNet2-vs-no-image SR@1 gap.** Significant (p = 0.0042) but post-hoc, intransitive with the image-only arm, and unsupported by any seed-variance estimate. |
| 11-30 | **Headline moves to 4d (no-image training), not the blank-image ablation.** Only 4d compares two models that are both in-distribution at test; blank/mismatch are test-time perturbations and confound information content with OOD sensitivity. |
| 11-30 | **State the null as a bound, not an absence.** 95% CI [−0.42, +2.24] pts; "at most ~2 points, indistinguishable from zero" is defensible where "the image does nothing" is not. |
| 11-30 | **Seed oracle caches from the baseline table** before scoring a new arm. Gives 0 drift on 111,461 shared molecules and ~40% less GPU work; avoids the 1e-7 ADMET nondeterminism reconciliation done by hand for §4.3. |
| 11-26 | **Do not redo the evaluation.** Partner owns it; the calibration gate is self-enforcing. Collect artifacts only. |
| 11-26 | **Phase B before Phase C.** Attribution is the scientific core and is untouched; everything else elaborates a claim we cannot yet support. |
| 11-26 | **Decline conformer ensembles** despite being affordable — the oracles are 2D, so strain cannot move the metric. |
| 11-26 | **Relax all sources** (single conformer): 20–40 min across 3 GPUs, validated against ASE. |
| 11-26 | **Use batched `lbfgs`**, not FIRE; `--rebuild-every 0` (no stale-state issue here). |
| 11-26 | **Phase B modality ablation implemented** (`--image-mode real/blank/mismatch` in `infer_beam20.py` + `scripts/run_ablation.sh`). Backward compatible: defaults reproduce the original behaviour exactly. |
| 11-26 | **Zero-padding bug: filter the 323 bad rows, defer the `mol_idx` fix.** Relocating padding is NOT a valid shortcut (silent 84 eV error). See §3. |
| 11-26 | Reframe the research question to what we actually test; VLSR cited as motivation, not as an implemented component. |
| 11-27 | **Phase B result: the image does not carry the gain** (real vs blank p = 0.11; real vs mismatch p = 5.4e-08). Report it as the central finding, not as a failed experiment. §4.1. |
| 11-27 | **Attention localization (Task 4a) promoted.** Given a read-but-uninformative image, *where* attention goes is now the highest-value follow-up. |
| 11-27 | **W2 ruled out (§4.2):** a wrong depiction pulls the output toward that specific molecule (p ≈ 1e-66). The model does real OCSR; the image is redundant, not ignored. |
| 11-27 | **Zero-padding bug fixed** via flat input + `mol_idx` at the calculator boundary only, keeping the ASE-validated optimizer math. Non-finite guard added so the failure can no longer be silent. |
| 11-27 | **Features regenerated into `aimnet2_feats_fixed/`** (37 shards, 21 min): 323 corrupt rows → 0, +272 converged. `aimnet2_feats_relaxed/` is superseded; update any path that points at it. |
| 11-27 | **Decline the image-only ablation.** Out of distribution (no training example lacked SMILES), so a negative is uninterpretable; §4.2 answers the same question for free. OCSR transcription is the cheaper probe if we want more. |
| 11-29 | **Phase C / 4b answered: AIMNet2 partial charges do not help** (87.62% vs 88.18%, McNemar p = 0.37). Predicted by the 2D-oracle objection; now measured. §4.3. |
| 11-29 | **Do not run the energy-residual variant.** Charges already show no effect, and the 2D-oracle argument applies at least as strongly to an energy partition that is model-internal. |
| 11-29 | **Partner's checkpoint is a valid matched baseline** — train coverage is 100% and `--on-missing keep` preserves the row set, so the augmented data is row-for-row identical and only one training run was needed. |
| 11-29 | **Priority for the last nine days: 4e → 4c → 4d, 4a dropped.** Ordered by expected value per GPU-hour. 4a is the only remaining item needing both an annotation pipeline and a training run. |
| 11-29 | **4d (no-image training) is worth running but is not the priority.** §4.1 cannot rule out training-time scaffolding, so 4d is the only experiment that can — but with ViT and aligner frozen and the model already ignoring the image at inference, another null is the likely outcome. Run it on otherwise-idle GPUs; cut it first if they are contested. |
| 11-29 | **4e done: DRD2 is the bottleneck, not a plogp/QED trade-off.** It accounts for 37–57% of failures in every task containing it; the one task without it scores highest (98.8%). BDPQ is 62% unreachable-objective failures, DPQ is 57% combination failures — the two low tasks are low for *different* reasons. §4.4. |
| 11-29 | **The DRD2 effect is benchmark-wide, and our DRD2 gap is the smallest.** All five published models rank BPQ highest and BDPQ lowest (rank corr 0.9–1.0). With-vs-without-DRD2 gap: ours +13.3, GeLLM3O-P(4) +24.2, LlaSMol +57.8. The first positive result in the project. §4.4 table F. |

---

## 9. Key references

| | |
| --- | --- |
| `GeLLM3O.pdf` | Dey, Hu & Ning. ACL 2025. Benchmark, metric, baselines. |
| `VLSR.pdf` | Lin, Wang & Tang. arXiv:2608.13244. Architecture, CPT, ablation taxonomy. |
| `Project _ COBB2035.pdf` | Assignment: poster spec and deadlines. |
| `github.com/ninglab/GeLLMO` | **Authoritative eval code.** Port scoring from `evaluate.ipynb`. |
