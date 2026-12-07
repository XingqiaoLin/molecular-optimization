#!/usr/bin/env python3
"""Comprehensive analysis for:
  Exp 1: Greedy@1 iterative optimization (steps 1..4, SMILES-only)
  Exp 2: Single-step beam width sweep (beam = 20, 40, 60, 80, SMILES-only)

Evaluates all outputs against ONE unified, calibrated GeLLMO oracle cache.
Writes summary.json and summary.md to --out-dir.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import binomtest

RDLogger.DisableLog("rdApp.*")

IND_TASKS = [
    "bbbp+drd2+plogp",
    "bbbp+drd2+qed",
    "bbbp+plogp+qed",
    "drd2+plogp+qed",
    "bbbp+drd2+plogp+qed",
]
ABBR = dict(zip(IND_TASKS, ["BDP", "BDQ", "BPQ", "DPQ", "BDPQ"]))
GELLMO_SR = {"BDP": 81.4, "BDQ": 82.6, "BPQ": 96.2, "DPQ": 66.6, "BDPQ": 57.4}
TAG_FULL_RE = re.compile(r"<SMILES>\s*(.*?)\s*</SMILES>", re.S)
STRICT_RE = re.compile(r"^<SMILES>[^<\s]+</SMILES>$")
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

_CAN_CACHE: dict[str, str | None] = {}
_FP_CACHE: dict[str, object] = {}
_SCAFF_CACHE: dict[str, str] = {}


def canonical(smi: str | None) -> str | None:
    if not smi:
        return None
    if smi in _CAN_CACHE:
        return _CAN_CACHE[smi]
    m = Chem.MolFromSmiles(smi)
    c = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True) if m is not None else None
    _CAN_CACHE[smi] = c
    return c


def extract_can(raw: str) -> tuple[str | None, bool]:
    s = (raw or "").strip()
    strict = bool(STRICT_RE.match(s))
    m = TAG_FULL_RE.fullmatch(s)
    return canonical(m.group(1) if m else s), strict


def get_fp(can: str):
    fp = _FP_CACHE.get(can)
    if fp is None:
        m = Chem.MolFromSmiles(can)
        fp = MORGAN.GetFingerprint(m) if m is not None else None
        _FP_CACHE[can] = fp
    return fp


def get_scaff(can: str) -> str:
    sc = _SCAFF_CACHE.get(can)
    if sc is None:
        m = Chem.MolFromSmiles(can)
        if m is None:
            sc = ""
        else:
            try:
                sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
            except Exception:
                try:
                    m2 = Chem.MolFromSmiles(Chem.MolToSmiles(m, isomericSmiles=False))
                    sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m2, includeChirality=False) if m2 else ""
                except Exception:
                    sc = ""
        _SCAFF_CACHE[can] = sc
    return sc


def tanimoto(a: str | None, b: str | None) -> float | None:
    if not a or not b:
        return None
    fa, fb = get_fp(a), get_fp(b)
    if fa is None or fb is None:
        return None
    return float(DataStructs.TanimotoSimilarity(fa, fb))


def scaff_match(a: str | None, b: str | None) -> bool | None:
    if not a or not b:
        return None
    sa, sb = get_scaff(a), get_scaff(b)
    if not sb:
        return None
    return sa == sb


def obj_ok(obj: dict, cand_vals: dict, src_vals: dict, two_dec: bool = False) -> bool:
    prop = obj["property"]
    sign = 1.0 if obj["direction"] == "increase" else -1.0
    a, b = cand_vals[prop], src_vals[prop]
    if two_dec:
        a, b = round(a, 2), round(b, 2)
    return sign * (a - b) > 1e-12


def improves(row: dict, cand_can: str | None, src_can: str, values: dict, two_dec: bool = False) -> bool:
    if not cand_can or cand_can == src_can:
        return False
    cv = values.get(cand_can)
    sv = values.get(src_can)
    if cv is None or sv is None:
        return False
    return all(obj_ok(obj, cv, sv, two_dec=two_dec) for obj in row["objectives"])


def rel_improv_sum(row: dict, cand_can: str, src_can: str, values: dict) -> float:
    cv, sv = values[cand_can], values[src_can]
    tot = 0.0
    for obj in row["objectives"]:
        prop = obj["property"]
        sign = 1.0 if obj["direction"] == "increase" else -1.0
        a, b = cv[prop], sv[prop]
        tot += sign * (a - b) / max(abs(b), 1e-6)
    return tot


def paired_tests(a: np.ndarray, b: np.ndarray, cluster_idx: np.ndarray, n_clusters: int,
                 n_resamples: int = 10000, seed: int = 0) -> dict:
    a = a.astype(np.int64)
    b = b.astype(np.int64)
    only_a = int(np.sum((a == 1) & (b == 0)))
    only_b = int(np.sum((a == 0) & (b == 1)))
    n_disc = only_a + only_b
    p_mcnemar = float(binomtest(min(only_a, only_b), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    delta = float((a.mean() - b.mean()) * 100.0)

    # Cluster-level sums
    diff_c = np.bincount(cluster_idx, weights=(a - b), minlength=n_clusters)
    cnt_c = np.bincount(cluster_idx, minlength=n_clusters).astype(np.float64)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        draw = rng.integers(0, n_clusters, size=(m, n_clusters))
        boot[start : start + m] = diff_c[draw].sum(axis=1) / cnt_c[draw].sum(axis=1) * 100.0
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_boot = float(min(1.0, 2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0))))
    return {
        "rate_a": round(float(a.mean() * 100.0), 4),
        "rate_b": round(float(b.mean() * 100.0), 4),
        "delta_points": round(delta, 4),
        "only_a": only_a,
        "only_b": only_b,
        "p_exact_mcnemar": p_mcnemar,
        "p_cluster_bootstrap": round(p_boot, 5),
        "ci95_cluster_bootstrap": [round(float(lo), 4), round(float(hi), 4)],
    }


def load_beam_preds(pred_dir: Path, expected_beams: int) -> dict[str, list[dict]]:
    by_id: dict[str, list[dict]] = defaultdict(list)
    files = sorted(pred_dir.glob("predictions_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No predictions_*.jsonl in {pred_dir}")
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    by_id[item["id"]].append(item)
    for rid, items in by_id.items():
        items.sort(key=lambda x: x["beam"])
        if len(items) != expected_beams:
            raise ValueError(f"{pred_dir}: row {rid} has {len(items)} beams, expected {expected_beams}")
    return by_id


def analyze_beam_run(rows: list[dict], src_cans: list[str], pred_dir: Path, beams: int, values: dict):
    by_id = load_beam_preds(pred_dir, beams)
    ks = [k for k in [1, 2, 3, 4, 5, 10, 20, 40, 60, 80] if k <= beams]
    if beams not in ks:
        ks.append(beams)

    n = len(rows)
    covered = 0
    unscored = 0
    total_cands = 0
    valid_cands = 0
    strict_tags = 0
    exact_copies = 0
    cutoffs = 0
    row_any_valid = 0
    unique_valid_per_row = []
    unique_valid_noncopy_per_row = []

    tani_all_valid = []
    tani_top1_valid = []
    tani_succ_gellmo = []
    tani_succ_first = []
    scaff_all_valid = []
    scaff_top1_valid = []
    scaff_succ_gellmo = []

    sr_at_k_vec = {k: np.zeros(n, dtype=np.int8) for k in ks}
    sr_2dec_full = np.zeros(n, dtype=np.int8)
    rand_probs = np.zeros(n, dtype=np.float64)

    # Failure mode stats per task
    fm = {
        t: {
            "n": 0,
            "success": 0,
            "failures": 0,
            "unreachable": 0,
            "combination": 0,
            "marginal_ok": Counter(),
            "hard_block": Counter(),
            "conflict": Counter(),
            "shortfall": Counter(),
        }
        for t in IND_TASKS
    }

    per_task_idx = defaultdict(list)
    for i, (row, sc) in enumerate(zip(rows, src_cans)):
        t = row["task"]
        per_task_idx[t].append(i)
        fm[t]["n"] += 1
        items = by_id.get(row["id"])
        if items is None:
            raise ValueError(f"{pred_dir}: missing row {row['id']}")
        covered += 1

        cands_can = []
        ok_flags = []
        ok_2dec_flags = []
        row_valid_set = set()
        row_noncopy_set = set()
        has_valid = False
        first_succ_can = None
        best_succ_can = None
        best_succ_score = -1e18

        for b_idx, item in enumerate(items):
            total_cands += 1
            if item.get("hit_max_new_tokens"):
                cutoffs += 1
            cc, strict = extract_can(item["prediction"])
            if strict:
                strict_tags += 1
            if cc is not None:
                valid_cands += 1
                has_valid = True
                row_valid_set.add(cc)
                if cc == sc:
                    exact_copies += 1
                else:
                    row_noncopy_set.add(cc)
                if cc not in values:
                    unscored += 1
                tv = tanimoto(cc, sc)
                sm = scaff_match(cc, sc)
                if tv is not None:
                    tani_all_valid.append(tv)
                if sm is not None:
                    scaff_all_valid.append(1.0 if sm else 0.0)
                if b_idx == 0:
                    if tv is not None:
                        tani_top1_valid.append(tv)
                    if sm is not None:
                        scaff_top1_valid.append(1.0 if sm else 0.0)
            ok = improves(row, cc, sc, values, two_dec=False)
            ok2 = improves(row, cc, sc, values, two_dec=True)
            cands_can.append(cc)
            ok_flags.append(ok)
            ok_2dec_flags.append(ok2)
            if ok:
                if first_succ_can is None:
                    first_succ_can = cc
                sc_val = rel_improv_sum(row, cc, sc, values)
                if sc_val > best_succ_score:
                    best_succ_score = sc_val
                    best_succ_can = cc

        if has_valid:
            row_any_valid += 1
        unique_valid_per_row.append(len(row_valid_set))
        unique_valid_noncopy_per_row.append(len(row_noncopy_set))
        rand_probs[i] = sum(ok_flags) / beams

        for k in ks:
            if any(ok_flags[:k]):
                sr_at_k_vec[k][i] = 1
        if any(ok_2dec_flags):
            sr_2dec_full[i] = 1

        if best_succ_can is not None:
            tv = tanimoto(best_succ_can, sc)
            if tv is not None:
                tani_succ_gellmo.append(tv)
            sm = scaff_match(best_succ_can, sc)
            if sm is not None:
                scaff_succ_gellmo.append(1.0 if sm else 0.0)
        if first_succ_can is not None:
            tv = tanimoto(first_succ_can, sc)
            if tv is not None:
                tani_succ_first.append(tv)

        # Failure modes
        objs = row["objectives"]
        props = [o["property"] for o in objs]
        sv = values[sc]
        cand_prop_ok = []
        for cc in cands_can:
            if cc and cc != sc and cc in values:
                cv = values[cc]
                cand_prop_ok.append({o["property"]: obj_ok(o, cv, sv, two_dec=False) for o in objs})
        marg = {p: any(d[p] for d in cand_prop_ok) for p in props}
        for p, v in marg.items():
            if v:
                fm[t]["marginal_ok"][p] += 1
        if sr_at_k_vec[beams][i]:
            fm[t]["success"] += 1
        else:
            fm[t]["failures"] += 1
            if all(marg.values()):
                fm[t]["combination"] += 1
            else:
                fm[t]["unreachable"] += 1
            for p, v in marg.items():
                if not v:
                    fm[t]["hard_block"][p] += 1
            for pi in range(len(props)):
                for pj in range(pi + 1, len(props)):
                    p1, p2 = sorted([props[pi], props[pj]])
                    if marg[p1] and marg[p2] and not any(d[p1] and d[p2] for d in cand_prop_ok):
                        fm[t]["conflict"][f"{p1}|{p2}"] += 1
            best_met = max((sum(d.values()) for d in cand_prop_ok), default=0)
            fm[t]["shortfall"][str(len(props) - best_met)] += 1

    if unscored > 0:
        raise RuntimeError(f"{pred_dir}: {unscored} valid candidates missing from oracle cache!")

    per_task = {}
    for t in IND_TASKS:
        idx = per_task_idx[t]
        ab = ABBR[t]
        per_task[ab] = {
            "task": t,
            "n": len(idx),
            "ladder": {f"SR@{k}": round(float(sr_at_k_vec[k][idx].mean() * 100.0), 2) for k in ks},
            "SR_2dec": round(float(sr_2dec_full[idx].mean() * 100.0), 2),
            "SR@1_random": round(float(rand_probs[idx].mean() * 100.0), 2),
        }

    macro_ladder = {
        f"SR@{k}": round(float(np.mean([per_task[ABBR[t]]["ladder"][f"SR@{k}"] for t in IND_TASKS])), 2)
        for k in ks
    }
    micro_ladder = {f"SR@{k}": round(float(sr_at_k_vec[k].mean() * 100.0), 2) for k in ks}
    fm_out = {}
    for t in IND_TASKS:
        ab = ABBR[t]
        b = fm[t]
        nf = max(b["failures"], 1)
        fm_out[ab] = {
            "n": b["n"],
            "failures": b["failures"],
            "unreachable": b["unreachable"],
            "combination": b["combination"],
            "marginal_sr": {p: round(b["marginal_ok"][p] / b["n"] * 100.0, 2) for p in sorted(b["marginal_ok"])},
            "hard_block_pct": {p: round(b["hard_block"][p] / nf * 100.0, 2) for p in sorted(b["hard_block"])},
            "conflict_pct": {k: round(v / nf * 100.0, 2) for k, v in sorted(b["conflict"].items())},
            "shortfall_hist": dict(sorted(b["shortfall"].items())),
        }

    summary = {
        "beams": beams,
        "n": n,
        "covered": covered,
        "unscored": unscored,
        "micro_ladder": micro_ladder,
        "macro_ladder": macro_ladder,
        "micro_SR_2dec": round(float(sr_2dec_full.mean() * 100.0), 2),
        "macro_SR_2dec": round(float(np.mean([per_task[ABBR[t]]["SR_2dec"] for t in IND_TASKS])), 2),
        "SR@1_random": round(float(rand_probs.mean() * 100.0), 2),
        "hindsight_gap": round(micro_ladder[f"SR@{beams}"] - micro_ladder["SR@1"], 2),
        "quality": {
            "total_candidates": total_cands,
            "candidate_validity_pct": round(valid_cands / total_cands * 100.0, 2),
            "row_any_valid_pct": round(row_any_valid / n * 100.0, 2),
            "strict_tag_pct": round(strict_tags / total_cands * 100.0, 2),
            "exact_copy_pct": round(exact_copies / total_cands * 100.0, 2),
            "cutoff_pct": round(cutoffs / total_cands * 100.0, 2),
            "mean_unique_valid_per_row": round(float(np.mean(unique_valid_per_row)), 2),
            "mean_unique_valid_noncopy_per_row": round(float(np.mean(unique_valid_noncopy_per_row)), 2),
            "mean_tanimoto_all_valid": round(float(np.mean(tani_all_valid)), 4),
            "mean_tanimoto_top1_valid": round(float(np.mean(tani_top1_valid)), 4),
            "mean_tanimoto_succ_gellmo": round(float(np.mean(tani_succ_gellmo)), 4) if tani_succ_gellmo else None,
            "mean_tanimoto_succ_first": round(float(np.mean(tani_succ_first)), 4) if tani_succ_first else None,
            "murcko_match_all_valid_pct": round(float(np.mean(scaff_all_valid) * 100.0), 2),
            "murcko_match_top1_valid_pct": round(float(np.mean(scaff_top1_valid) * 100.0), 2),
            "murcko_match_succ_gellmo_pct": round(float(np.mean(scaff_succ_gellmo) * 100.0), 2) if scaff_succ_gellmo else None,
        },
        "per_task": per_task,
        "failure_modes": fm_out,
    }
    return summary, sr_at_k_vec


def analyze_iterative(rows: list[dict], src_cans: list[str], iter_dir: Path, steps: int, values: dict):
    trajs: dict[str, dict] = {}
    for fp in sorted(iter_dir.glob("trajectories_*.jsonl")):
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    trajs[obj["id"]] = obj

    n = len(rows)
    per_task_idx = defaultdict(list)
    step_ok = {t: np.zeros(n, dtype=np.int8) for t in range(1, steps + 1)}
    cum_ok = {t: np.zeros(n, dtype=np.int8) for t in range(1, steps + 1)}
    step_ok_2dec = {t: np.zeros(n, dtype=np.int8) for t in range(1, steps + 1)}
    cum_ok_2dec = {t: np.zeros(n, dtype=np.int8) for t in range(1, steps + 1)}

    step_stats = {}
    for t in range(1, steps + 1):
        step_stats[t] = {
            "status_counts": Counter(),
            "valid": 0,
            "strict_tag_decoded": 0,
            "decoded_count": 0,
            "hit_max": 0,
            "copy_prev": 0,
            "copy_orig": 0,
            "cycles": 0,
            "cycle_back_hist": Counter(),
            "unique_visited_excl_s0": [],
            "tani_orig_valid": [],
            "tani_prev_valid": [],
            "tani_orig_succ": [],
            "scaff_orig_valid": [],
            "scaff_prev_valid": [],
            "scaff_orig_succ": [],
            "prop_deltas": defaultdict(list),
            "prop_marg_ok": Counter(),
            "prop_marg_n": Counter(),
        }

    unscored = 0
    for i, (row, sc) in enumerate(zip(rows, src_cans)):
        per_task_idx[row["task"]].append(i)
        tr = trajs.get(row["id"])
        if tr is None:
            raise ValueError(f"Missing trajectory for {row['id']}")
        visited = set()
        sv = values[sc]
        seen_succ = False
        seen_succ_2 = False
        for t in range(1, steps + 1):
            rec = tr["steps"][t - 1]
            st = step_stats[t]
            st["status_counts"][rec["status"]] += 1
            if rec["status"] not in ("terminated_after_invalid", "fixed_point_carry"):
                st["decoded_count"] += 1
                if rec["strict_tag"]:
                    st["strict_tag_decoded"] += 1
            if rec["hit_max_new_tokens"]:
                st["hit_max"] += 1
            cc = rec["canonical_smiles"]
            in_can = rec["input_can"]
            if rec["valid"] and cc is not None:
                st["valid"] += 1
                if cc != sc:
                    visited.add(cc)
                if cc not in values:
                    unscored += 1
                if rec["is_copy_prev"]:
                    st["copy_prev"] += 1
                if rec["is_copy_orig"]:
                    st["copy_orig"] += 1
                if rec["is_cycle"]:
                    st["cycles"] += 1
                    st["cycle_back_hist"][str(rec["cycle_back_to_step"])] += 1
                tv0 = tanimoto(cc, sc)
                tvp = tanimoto(cc, in_can) if in_can else None
                sm0 = scaff_match(cc, sc)
                smp = scaff_match(cc, in_can) if in_can else None
                if tv0 is not None:
                    st["tani_orig_valid"].append(tv0)
                if tvp is not None:
                    st["tani_prev_valid"].append(tvp)
                if sm0 is not None:
                    st["scaff_orig_valid"].append(1.0 if sm0 else 0.0)
                if smp is not None:
                    st["scaff_prev_valid"].append(1.0 if smp else 0.0)
                cv = values[cc]
                for o in row["objectives"]:
                    p = o["property"]
                    st["prop_deltas"][p].append(cv[p] - sv[p])
                    if cc != sc and obj_ok(o, cv, sv, two_dec=False):
                        st["prop_marg_ok"][p] += 1
            for o in row["objectives"]:
                st["prop_marg_n"][o["property"]] += 1
            st["unique_visited_excl_s0"].append(len(visited))

            ok = improves(row, cc, sc, values, two_dec=False)
            ok2 = improves(row, cc, sc, values, two_dec=True)
            if ok:
                step_ok[t][i] = 1
                seen_succ = True
                tv0 = tanimoto(cc, sc)
                sm0 = scaff_match(cc, sc)
                if tv0 is not None:
                    st["tani_orig_succ"].append(tv0)
                if sm0 is not None:
                    st["scaff_orig_succ"].append(1.0 if sm0 else 0.0)
            if ok2:
                step_ok_2dec[t][i] = 1
                seen_succ_2 = True
            if seen_succ:
                cum_ok[t][i] = 1
            if seen_succ_2:
                cum_ok_2dec[t][i] = 1

    if unscored > 0:
        raise RuntimeError(f"Iterative: {unscored} valid molecules missing from oracle cache!")

    steps_out = {}
    for t in range(1, steps + 1):
        st = step_stats[t]
        per_task = {}
        for task in IND_TASKS:
            idx = per_task_idx[task]
            ab = ABBR[task]
            per_task[ab] = {
                "n": len(idx),
                "SR_step": round(float(step_ok[t][idx].mean() * 100.0), 2),
                "SR_cum": round(float(cum_ok[t][idx].mean() * 100.0), 2),
                "SR_step_2dec": round(float(step_ok_2dec[t][idx].mean() * 100.0), 2),
                "SR_cum_2dec": round(float(cum_ok_2dec[t][idx].mean() * 100.0), 2),
            }
        steps_out[f"step_{t}"] = {
            "step": t,
            "micro_SR_step": round(float(step_ok[t].mean() * 100.0), 2),
            "macro_SR_step": round(float(np.mean([per_task[ABBR[tk]]["SR_step"] for tk in IND_TASKS])), 2),
            "micro_SR_cum": round(float(cum_ok[t].mean() * 100.0), 2),
            "macro_SR_cum": round(float(np.mean([per_task[ABBR[tk]]["SR_cum"] for tk in IND_TASKS])), 2),
            "micro_SR_step_2dec": round(float(step_ok_2dec[t].mean() * 100.0), 2),
            "micro_SR_cum_2dec": round(float(cum_ok_2dec[t].mean() * 100.0), 2),
            "status_counts": dict(sorted(st["status_counts"].items())),
            "valid_pct": round(st["valid"] / n * 100.0, 2),
            "strict_tag_decoded_pct": round(st["strict_tag_decoded"] / max(st["decoded_count"], 1) * 100.0, 2),
            "cutoff_count": st["hit_max"],
            "copy_prev_pct": round(st["copy_prev"] / n * 100.0, 2),
            "copy_orig_pct": round(st["copy_orig"] / n * 100.0, 2),
            "cycle_count": st["cycles"],
            "cycle_pct": round(st["cycles"] / n * 100.0, 2),
            "cycle_back_hist": dict(sorted(st["cycle_back_hist"].items())),
            "mean_unique_non_s0_up_to_t": round(float(np.mean(st["unique_visited_excl_s0"])), 3),
            "tanimoto_vs_s0_valid": round(float(np.mean(st["tani_orig_valid"])), 4),
            "tanimoto_vs_prev_valid": round(float(np.mean(st["tani_prev_valid"])), 4),
            "tanimoto_vs_s0_succ": round(float(np.mean(st["tani_orig_succ"])), 4) if st["tani_orig_succ"] else None,
            "murcko_vs_s0_valid_pct": round(float(np.mean(st["scaff_orig_valid"]) * 100.0), 2),
            "murcko_vs_prev_valid_pct": round(float(np.mean(st["scaff_prev_valid"]) * 100.0), 2),
            "murcko_vs_s0_succ_pct": round(float(np.mean(st["scaff_orig_succ"]) * 100.0), 2) if st["scaff_orig_succ"] else None,
            "prop_marginal_sr_pct": {
                p: round(st["prop_marg_ok"][p] / st["prop_marg_n"][p] * 100.0, 2)
                for p in sorted(st["prop_marg_n"])
            },
            "prop_delta_vs_s0_valid": {
                p: {
                    "mean": round(float(np.mean(arr)), 4),
                    "median": round(float(np.median(arr)), 4),
                }
                for p, arr in sorted(st["prop_deltas"].items())
            },
            "per_task": per_task,
        }

    transitions = {}
    for t in range(2, steps + 1):
        prev_v, cur_v = step_ok[t - 1], step_ok[t]
        transitions[f"step_{t-1}_to_{t}"] = {
            "solved_to_solved_retained": int(np.sum((prev_v == 1) & (cur_v == 1))),
            "solved_to_failed_regressed": int(np.sum((prev_v == 1) & (cur_v == 0))),
            "failed_to_solved_rescued": int(np.sum((prev_v == 0) & (cur_v == 1))),
            "failed_to_failed_persistent": int(np.sum((prev_v == 0) & (cur_v == 0))),
            "newly_solved_cumulative": int(np.sum((cum_ok[t - 1] == 0) & (cum_ok[t] == 1))),
        }

    return {"n": n, "steps": steps_out, "transitions": transitions}, step_ok, cum_ok


def analyze_arm(rows, src_cans, cluster_idx, n_clusters, values, beam_root: Path, iter_dir: Path,
                beams: list[int], iter_steps: int, resamples: int, seed: int):
    beam_summaries = {}
    beam_vecs = {}
    for b in beams:
        d = beam_root / f"beam{b}"
        if not d.exists():
            continue
        try:
            s, vecs = analyze_beam_run(rows, src_cans, d, b, values)
        except Exception as e:
            print(f"[skip incomplete beam] {d}: {e}", flush=True)
            continue
        beam_summaries[f"beam{b}"] = s
        beam_vecs[b] = vecs

    iter_summary, step_ok, cum_ok = analyze_iterative(rows, src_cans, iter_dir, iter_steps, values)

    tests = {
        "beam_full_budget": {},
        "beam_at_k1": {},
        "beam_at_k20": {},
        "iter_step_vs_step1": {},
        "iter_cum_vs_step1": {},
        "iter_cum_vs_beam20_matched_k": {},
        "iter_step1_vs_beam_top1": {},
    }
    b_list = sorted(beam_vecs.keys())
    for i in range(len(b_list)):
        for j in range(i + 1, len(b_list)):
            b1, b2 = b_list[i], b_list[j]
            tests["beam_full_budget"][f"beam{b2}_vs_beam{b1}"] = paired_tests(
                beam_vecs[b2][b2], beam_vecs[b1][b1], cluster_idx, n_clusters, resamples, seed
            )
            tests["beam_at_k1"][f"beam{b2}_vs_beam{b1}"] = paired_tests(
                beam_vecs[b2][1], beam_vecs[b1][1], cluster_idx, n_clusters, resamples, seed
            )
            if 20 in beam_vecs[b1] and 20 in beam_vecs[b2]:
                tests["beam_at_k20"][f"beam{b2}_vs_beam{b1}"] = paired_tests(
                    beam_vecs[b2][20], beam_vecs[b1][20], cluster_idx, n_clusters, resamples, seed
                )
    for t in range(2, iter_steps + 1):
        tests["iter_step_vs_step1"][f"step{t}_vs_step1"] = paired_tests(
            step_ok[t], step_ok[1], cluster_idx, n_clusters, resamples, seed
        )
        tests["iter_cum_vs_step1"][f"cum{t}_vs_step1"] = paired_tests(
            cum_ok[t], cum_ok[1], cluster_idx, n_clusters, resamples, seed
        )
    if 20 in beam_vecs:
        for k in range(1, iter_steps + 1):
            if k in beam_vecs[20]:
                tests["iter_cum_vs_beam20_matched_k"][f"iter_cum{k}_vs_beam20_at{k}"] = paired_tests(
                    cum_ok[k], beam_vecs[20][k], cluster_idx, n_clusters, resamples, seed
                )
    for b in b_list:
        tests["iter_step1_vs_beam_top1"][f"greedy1_vs_beam{b}_at1"] = paired_tests(
            step_ok[1], beam_vecs[b][1], cluster_idx, n_clusters, resamples, seed
        )
    return {
        "exp2_beam_sweep": beam_summaries,
        "exp1_iterative_greedy": iter_summary,
        "paired_tests": tests,
    }, beam_vecs, step_ok, cum_ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--oracles", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, required=True, help="Root containing <arm>/beam{20,40,60,80} and <arm>/iter_greedy")
    ap.add_argument("--arms", nargs="+", default=["none", "real"])
    ap.add_argument("--beams", type=int, nargs="+", default=[20, 40, 60, 80])
    ap.add_argument("--iter-steps", type=int, default=4)
    ap.add_argument("--setting", default="seen")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    oracle_blob = json.loads(args.oracles.read_text())
    values = oracle_blob["values"]

    rows = []
    with args.data.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("task") in IND_TASKS and r.get("instr_setting") == args.setting:
                rows.append(r)

    src_cans = [canonical(r["source_smiles"]) for r in rows]
    unique_raw = len({r["source_smiles"] for r in rows})
    uniq_can_map: dict[str, int] = {}
    cluster_idx = np.empty(len(rows), dtype=np.int64)
    for i, sc in enumerate(src_cans):
        if sc not in uniq_can_map:
            uniq_can_map[sc] = len(uniq_can_map)
        cluster_idx[i] = uniq_can_map[sc]
    n_clusters = len(uniq_can_map)

    arms_out = {}
    arm_vecs = {}
    for arm in args.arms:
        arm_dir = args.runs_root / arm
        res, bvecs, sok, cok = analyze_arm(
            rows, src_cans, cluster_idx, n_clusters, values,
            arm_dir, arm_dir / "iter_greedy",
            args.beams, args.iter_steps, args.resamples, args.seed,
        )
        arms_out[arm] = res
        arm_vecs[arm] = (bvecs, sok, cok)

    cross = {}
    arm_names = list(arm_vecs.keys())
    for ai in range(len(arm_names)):
        for aj in range(ai + 1, len(arm_names)):
            a1, a2 = arm_names[ai], arm_names[aj]
            b1, s1, c1 = arm_vecs[a1]
            b2, s2, c2 = arm_vecs[a2]
            pair_key = f"{a1}_vs_{a2}"
            cross[pair_key] = {
                "beam_full": {f"beam{b}": paired_tests(b1[b][b], b2[b][b], cluster_idx, n_clusters, args.resamples, args.seed) for b in sorted(set(b1) & set(b2))},
                "beam_k1": {f"beam{b}": paired_tests(b1[b][1], b2[b][1], cluster_idx, n_clusters, args.resamples, args.seed) for b in sorted(set(b1) & set(b2))},
                "beam_k20": {f"beam{b}": paired_tests(b1[b][20], b2[b][20], cluster_idx, n_clusters, args.resamples, args.seed) for b in sorted(set(b1) & set(b2)) if 20 in b1[b] and 20 in b2[b]},
                "iter_step": {f"step{t}": paired_tests(s1[t], s2[t], cluster_idx, n_clusters, args.resamples, args.seed) for t in range(1, args.iter_steps + 1)},
                "iter_cum": {f"cum{t}": paired_tests(c1[t], c2[t], cluster_idx, n_clusters, args.resamples, args.seed) for t in range(1, args.iter_steps + 1)},
            }
    if False:
        rb, rs, rc = arm_vecs["real"]
        nb, ns, nc = arm_vecs["none"]
        cross["beam_real_vs_none_full"] = {}
        cross["beam_real_vs_none_k1"] = {}
        cross["beam_real_vs_none_k20"] = {}
        for b in sorted(set(rb) & set(nb)):
            cross["beam_real_vs_none_full"][f"beam{b}"] = paired_tests(
                rb[b][b], nb[b][b], cluster_idx, n_clusters, args.resamples, args.seed
            )
            cross["beam_real_vs_none_k1"][f"beam{b}"] = paired_tests(
                rb[b][1], nb[b][1], cluster_idx, n_clusters, args.resamples, args.seed
            )
            if 20 in rb[b] and 20 in nb[b]:
                cross["beam_real_vs_none_k20"][f"beam{b}"] = paired_tests(
                    rb[b][20], nb[b][20], cluster_idx, n_clusters, args.resamples, args.seed
                )
        cross["iter_step_real_vs_none"] = {}
        cross["iter_cum_real_vs_none"] = {}
        for t in range(1, args.iter_steps + 1):
            cross["iter_step_real_vs_none"][f"step{t}"] = paired_tests(
                rs[t], ns[t], cluster_idx, n_clusters, args.resamples, args.seed
            )
            cross["iter_cum_real_vs_none"][f"cum{t}"] = paired_tests(
                rc[t], nc[t], cluster_idx, n_clusters, args.resamples, args.seed
            )

    out = {
        "n_instances": len(rows),
        "unique_source_raw": unique_raw,
        "unique_source_canonical": n_clusters,
        "setting": args.setting,
        "oracle_metadata": oracle_blob.get("metadata", {}),
        "oracle_calibration": oracle_blob.get("calibration", {}),
        "oracle_total_smiles": len(values),
        "gellmo_reference": GELLMO_SR,
        "arms": arms_out,
        "cross_modality_real_vs_none": cross,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "summary.json"
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
