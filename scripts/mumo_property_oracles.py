#!/usr/bin/env python3
"""Six molecular property oracles (QED, pLogP, DRD2, BBBP, HIA, Mutagenicity)
for MuMOInstruct evaluation, backed by ADMET-AI 1.3.1, Chemprop 1.6.1, RDKit,
and the official GeLLMO DRD2/pLogP reference assets."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import pickle
import re
import sys

from rdkit import Chem

PROPERTIES = ("qed", "plogp", "drd2", "bbbp", "hia", "mutagenicity")
ORACLE_VERSION = "gellmo-admet1.3.1-chemprop1.6.1-svc018-nx25-compat-v2"
REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_gellmo_dir(gellmo_dir: Path | None = None) -> Path:
    candidates: list[Path] = []
    if gellmo_dir is not None:
        candidates.append(Path(gellmo_dir))
    env_dir = os.environ.get("GELLMO_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend(
        [
            REPO_ROOT / "third_party" / "GeLLMO",
            REPO_ROOT / "third_party" / "GeLLMO-official",
            Path.cwd() / "third_party" / "GeLLMO",
            Path.cwd() / "third_party" / "GeLLMO-official",
        ]
    )
    for cand in candidates:
        if (cand / "data" / "props" / "clf_py36.pkl").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "GeLLMO oracle assets not found (expected data/props/clf_py36.pkl).\n"
        "Clone them first with:\n"
        "  git clone https://github.com/ninglab/GeLLMO.git third_party/GeLLMO\n"
        "or pass --gellmo-dir /path/to/GeLLMO."
    )


def canonical_smiles(smiles: str | None) -> str | None:
    molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True) if molecule is not None else None


def extract_smiles(text: str) -> str | None:
    text = text.strip()
    found = re.fullmatch(r"<SMILES>\s*(.*?)\s*</SMILES>", text, re.S)
    return canonical_smiles(found.group(1) if found else text)


def load_official_svc(gellmo_dir: Path):
    import sklearn.svm._classes

    sys.modules.setdefault("sklearn.svm.classes", sklearn.svm._classes)
    path = gellmo_dir / "data" / "props" / "clf_py36.pkl"
    with path.open("rb") as handle:
        model = pickle.load(handle)
    for old, new in (("n_support_", "_n_support"), ("probA_", "_probA"), ("probB_", "_probB")):
        if new not in model.__dict__:
            model.__dict__[new] = model.__dict__.pop(old)
    model.n_features_in_ = model.support_vectors_.shape[1]
    model.break_ties = False
    return model


def legacy_penalized_logp(smiles: str) -> float:
    """Published normalizers with NetworkX 2.x component-root selection."""
    import networkx as nx
    from rdkit.Chem import Descriptors
    import sascorer

    molecule = Chem.MolFromSmiles(smiles)
    graph = nx.Graph(Chem.GetAdjacencyMatrix(molecule))
    remaining, cycles = set(graph), []
    while remaining:
        root = remaining.pop()
        component = nx.node_connected_component(graph, root)
        cycles.extend(nx.cycle_basis(graph.subgraph(component), root=root))
        remaining.difference_update(component)
    cycle_score = -max(max((len(cycle) for cycle in cycles), default=0) - 6, 0)
    return (
        (Descriptors.MolLogP(molecule) - 2.4570953396190123) / 1.434324401111988
        + (-sascorer.calculateScore(molecule) + 3.0525811293166134) / 0.8335207024513095
        + (cycle_score + 0.0485696876403053) / 0.2860212110245455
    )


class MuMOOracles:
    def __init__(self, gellmo_dir: Path | None = None):
        self.gellmo_dir = resolve_gellmo_dir(gellmo_dir)
        for package, expected in (("admet-ai", "1.3.1"), ("chemprop", "1.6.1")):
            if importlib.metadata.version(package) != expected:
                raise RuntimeError(f"requires official-compatible {package}=={expected}")
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        import torch

        torch.set_num_threads(4)
        from admet_ai import ADMETModel

        self.admet = ADMETModel(
            num_workers=0,
            include_physchem=False,
            drugbank_path=None,
            fingerprint_multiprocessing_min=1000000,
        )
        props_dir = str(self.gellmo_dir / "data" / "props")
        if props_dir not in sys.path:
            sys.path.insert(0, props_dir)
        import drd2_scorer
        import properties

        drd2_scorer.clf_model = load_official_svc(self.gellmo_dir)
        self.properties = properties

    def predict(self, smiles: list[str]) -> dict[str, dict[str, float]]:
        smiles = list(dict.fromkeys(smiles))
        if not smiles:
            return {}
        for value in smiles:
            if canonical_smiles(value) is None:
                raise ValueError(f"invalid SMILES passed to oracle: {value!r}")
        admet = self.admet.predict(smiles)
        result: dict[str, dict[str, float]] = {}
        for value in smiles:
            props = {
                "qed": self.properties.qed(value),
                "plogp": legacy_penalized_logp(value),
                "drd2": self.properties.drd2(value),
                "bbbp": admet.loc[value, "BBB_Martins"],
                "hia": admet.loc[value, "HIA_Hou"],
                "mutagenicity": admet.loc[value, "AMES"],
            }
            result[value] = {k: float(v) for k, v in props.items()}
            if not all(math.isfinite(v) for v in result[value].values()):
                raise RuntimeError("nonfinite oracle result")
        return result

    def calibrate(self, count: int = 64) -> dict:
        ref_csv = self.gellmo_dir / "examples" / "bbbp+drd2+qed-props.csv"
        with ref_csv.open() as handle:
            examples = list(csv.DictReader(handle))[:count]
        predicted = self.predict([r["smiles"] for r in examples])
        details = {}
        for prop in PROPERTIES:
            differences = [abs(round(predicted[r["smiles"]][prop], 2) - float(r[prop])) for r in examples]
            details[prop] = {
                "n": len(differences),
                "max_error": max(differences),
                "within_tolerance": sum(e <= 0.01000001 for e in differences) / len(differences),
            }
        passed = all(v["within_tolerance"] == 1 for v in details.values())
        return {"pass": passed, "reference": ref_csv.name, "properties": details}


def oracle_metadata(gellmo_dir: Path | None = None) -> dict:
    import rdkit
    from admet_ai.constants import DEFAULT_MODELS_DIR

    resolved = resolve_gellmo_dir(gellmo_dir)
    assets = [
        resolved / "data" / "props" / "clf_py36.pkl",
        resolved / "data" / "props" / "fpscores.pkl.gz",
    ]
    assets += sorted(DEFAULT_MODELS_DIR.glob("**/*.pt"))
    return {
        "version": ORACLE_VERSION,
        "properties": list(PROPERTIES),
        "rdkit": rdkit.__version__,
        "packages": {
            p: importlib.metadata.version(p)
            for p in ("admet-ai", "chemprop", "numpy", "scikit-learn", "networkx")
        },
        "plogp_cycle_policy": "NetworkX 2.x set.pop component roots",
        "asset_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in assets},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gellmo-dir", type=Path, default=None, help="Path to cloned ninglab/GeLLMO repo")
    parser.add_argument("--data", type=Path, required=True, help="Prepared test.jsonl path")
    parser.add_argument("--predictions", type=Path, nargs="*", default=[], help="Prediction shard directories")
    parser.add_argument("--output", type=Path, required=True, help="Output oracle JSON cache path")
    parser.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()

    model = MuMOOracles(gellmo_dir=args.gellmo_dir)
    metadata = oracle_metadata(gellmo_dir=args.gellmo_dir)
    calibration = model.calibrate()
    if not calibration["pass"]:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"metadata": metadata, "calibration": calibration}, indent=2) + "\n")
        raise RuntimeError(f"official oracle reference mismatch: {calibration}")

    values: dict[str, dict[str, float]] = {}
    if not args.calibration_only:
        if args.output.exists():
            previous = json.loads(args.output.read_text())
            if previous.get("metadata") == metadata:
                values.update(previous.get("values", {}))
        wanted: set[str | None] = set()
        for line in args.data.open():
            row = json.loads(line)
            if row["task_family"] == "optimize":
                wanted.add(canonical_smiles(row["source_smiles"]))
        for directory in args.predictions:
            for path in directory.glob("predictions_*.jsonl"):
                for line in path.open():
                    row = json.loads(line)
                    if row["task_family"] == "optimize":
                        wanted.add(extract_smiles(row["prediction"]))
        wanted.discard(None)
        pending = sorted(s for s in wanted if s not in values)
        for start in range(0, len(pending), 128):
            values.update(model.predict(pending[start : start + 128]))
            print(f"oracle progress {min(start + 128, len(pending))}/{len(pending)}", flush=True)

    payload = {"metadata": metadata, "calibration": calibration, "values": values}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"calibration": calibration, "molecules": len(values), "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
