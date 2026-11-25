#!/usr/bin/env python3
"""Standalone RDKit sanity & structural-quality verifier for greedy or beam-N predictions."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
SMILES_RE = re.compile(r"<SMILES>\s*([^<\s]+)\s*</SMILES>")
STRICT_RE = re.compile(r"^<SMILES>[^<\s]+</SMILES>$")


def canonical(smi: str) -> str | None:
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol) if mol is not None else None


def safe_murcko(mol: Chem.Mol) -> str:
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        try:
            m2 = Chem.MolFromSmiles(Chem.MolToSmiles(mol, isomericSmiles=False))
            return MurckoScaffold.MurckoScaffoldSmiles(mol=m2, includeChirality=False) if m2 else ""
        except Exception:
            return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to test.jsonl")
    parser.add_argument("--predictions", type=Path, required=True, help="Directory with predictions_*.jsonl")
    parser.add_argument("--limit", type=int, default=0, help="Optional max rows to check")
    args = parser.parse_args()

    preds_by_id: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(args.predictions.glob("predictions_*.jsonl")):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                preds_by_id[item["id"]].append(item)
    if not preds_by_id:
        raise FileNotFoundError(f"No predictions_*.jsonl found in {args.predictions}")

    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    total_rows = covered_rows = total_cands = 0
    valid_cands = strict_tags = exact_copies = cutoffs = murcko_matches = 0
    valid_rows = 0
    sims: list[float] = []

    with args.data.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rid = row["id"]
            if rid not in preds_by_id:
                continue
            total_rows += 1
            if args.limit and total_rows > args.limit:
                total_rows -= 1
                break
            covered_rows += 1
            src_can = canonical(row["source_smiles"])
            src_mol = Chem.MolFromSmiles(src_can) if src_can else None
            src_fp = morgan.GetFingerprint(src_mol) if src_mol else None
            src_scaff = safe_murcko(src_mol) if src_mol else ""

            row_has_valid = False
            for item in preds_by_id[rid]:
                total_cands += 1
                raw = item["prediction"].strip()
                if item.get("hit_max_new_tokens"):
                    cutoffs += 1
                if STRICT_RE.match(raw):
                    strict_tags += 1
                m = SMILES_RE.search(raw)
                if not m:
                    continue
                pred_can = canonical(m.group(1))
                if pred_can is None:
                    continue
                valid_cands += 1
                row_has_valid = True
                if pred_can == src_can:
                    exact_copies += 1
                if src_fp is not None:
                    pmol = Chem.MolFromSmiles(pred_can)
                    sims.append(DataStructs.TanimotoSimilarity(src_fp, morgan.GetFingerprint(pmol)))
                    if src_scaff and safe_murcko(pmol) == src_scaff:
                        murcko_matches += 1
            if row_has_valid:
                valid_rows += 1

    summary = {
        "rows_evaluated": covered_rows,
        "total_candidates": total_cands,
        "cands_per_row": round(total_cands / max(1, covered_rows), 2),
        "candidate_validity": round(valid_cands / max(1, total_cands), 4),
        "row_any_valid_rate": round(valid_rows / max(1, covered_rows), 4),
        "strict_tag_format_rate": round(strict_tags / max(1, total_cands), 4),
        "exact_source_copy_rate": round(exact_copies / max(1, total_cands), 4),
        "generation_cutoff_rate": round(cutoffs / max(1, total_cands), 4),
        "mean_tanimoto_valid": round(sum(sims) / max(1, len(sims)), 4),
        "murcko_scaffold_match_valid": round(murcko_matches / max(1, valid_cands), 4),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
