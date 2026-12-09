#!/usr/bin/env python3
"""Three real before/after optimizations, chosen to be an honest mix.

Every instance id, SMILES and property value below was pulled from the actual
evaluation artifacts (test.jsonl + merged_oracles.json + the `real` arm's
predictions) -- see scratchpad selection in PROJECT_PLAN section 4.11. Nothing
here is illustrative or hand-made.

  1. a clean four-property win
  2. an instance the benchmark scores as a success that no chemist would accept
  3. a failure, blocked by DRD2 -- the constraint behind ~half of all failures

Edited atoms are found by MCS diff against the starting molecule, so the
highlight is computed, not drawn by hand.

Example 2 is the exception: its edit lengthens an aliphatic chain by one
carbon, and every CH2 in that chain is equivalent, so no algorithm can say
which carbon is "new" -- both rdFMCS and rdRascalMCES answer by dropping atoms
from one end that are in fact present in the source. One mid-chain carbon is
marked by hand to show the addition; the caption says "one carbon added"
rather than naming a position.
"""
from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from rdkit import Chem, Geometry, RDLogger
from rdkit.Chem import rdFMCS, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, RED = "#257de0", "#f47230", "#c23b22"
INK, MUTED, GRID = "#191919", "#666666", "#D8DDE3"
GREEN_HL = (0.80, 0.93, 0.83)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "text.color": INK, "savefig.dpi": 200,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})

LONG = {"bbbp": "blood-brain barrier", "drd2": "DRD2 activity",
        "plogp": "penalised logP", "qed": "drug-likeness (QED)"}
SHORT = {"bbbp": "BBBP", "drd2": "DRD2", "plogp": "plogP", "qed": "QED"}

# ----------------------------------------------------------------- the three
EXAMPLES = [
    dict(
        tag="Success", colour=BLUE,
        iid="optimize:test:042118", task="bbbp+drd2+plogp+qed",
        src="N=C(N)N1CCN2CCC[C@H]2C1",
        cand="Cc1ccc(C(=N)N2CCN3CCC[C@H]3C2)cc1",
        props=[("bbbp", 0.4561, 0.9221), ("drd2", 0.0329, 0.2840),
               ("plogp", -1.4789, 0.4507), ("qed", 0.3841, 0.6046)],
        flag=None, highlight="mcs", change="7 atoms changed",
        note="The guanidine becomes an aryl amidine.\nAll four objectives move substantially.",
    ),
    dict(
        tag="Negligible improvement", colour=ORANGE,
        iid="optimize:test:005482", task="drd2+plogp+qed",
        src="OCCCC[C@@H](O)CO",
        cand="OCCCCC[C@@H](O)CO",
        props=[("drd2", 0.0121, 0.0130), ("plogp", -1.3882, -1.0442),
               ("qed", 0.4442, 0.4606)],
        # the chain is homologated: every CH2 is equivalent, so no single atom is
        # "the new one". One mid-chain carbon is marked to show the addition.
        flag="drd2", highlight=[3], change="one carbon added",
        note="One carbon added. DRD2 improves by 0.0009,\ninvisible at two decimals \u2014 still scored a success.",
    ),
    dict(
        tag="Failure", colour=RED,
        iid="optimize:test:005810", task="drd2+plogp+qed",
        src="CCC[C@H](CNC(=O)c1ccc(S(=O)(=O)NC)o1)NC(=O)c1ccc(S(=O)(=O)NC)o1",
        cand="CCC[C@H](CNC(=O)c1ccc(S(=O)(=O)NC)o1)NC(=O)c1ccc(Cl)cc1",
        props=[("drd2", 0.0130, 0.0013), ("plogp", -1.7844, 0.2677),
               ("qed", 0.3505, 0.5665)],
        flag="drd2", highlight="mcs", change="6 atoms changed",
        note="Drug-likeness and logP improve, but DRD2 drops\nten-fold. No candidate held it while improving the rest.",
    ),
]


def edited_atoms(src: str, cand: str) -> list[int]:
    ms, mt = Chem.MolFromSmiles(src), Chem.MolFromSmiles(cand)
    mcs = rdFMCS.FindMCS([ms, mt], timeout=20, ringMatchesRingOnly=True,
                         completeRingsOnly=True)
    core = Chem.MolFromSmarts(mcs.smartsString)
    match = set(mt.GetSubstructMatch(core)) if core is not None else set()
    return [a.GetIdx() for a in mt.GetAtoms() if a.GetIdx() not in match]


def coord_map(ref, cand):
    """Pin the shared core of `cand` to the coordinates it has in `ref`.

    GenerateDepictionMatching2DStructure was tried first and rotated the core,
    so the correspondence is built explicitly from the MCS atom match and fed
    to Compute2DCoords, which keeps conserved fragments exactly where the
    starting molecule drew them.
    """
    mcs = rdFMCS.FindMCS([ref, cand], timeout=20, ringMatchesRingOnly=True,
                         completeRingsOnly=True)
    core = Chem.MolFromSmarts(mcs.smartsString)
    if core is None:
        return {}
    m_ref, m_cand = ref.GetSubstructMatch(core), cand.GetSubstructMatch(core)
    if not m_ref or not m_cand:
        return {}
    conf = ref.GetConformer()
    return {ci: Geometry.Point2D(conf.GetAtomPosition(si).x,
                                 conf.GetAtomPosition(si).y)
            for si, ci in zip(m_ref, m_cand)}


def render(smi: str, w: int, h: int, hl: list[int] | None = None, ref=None):
    """Draw `smi`; with `ref`, keep the shared core in the reference's pose."""
    m = Chem.MolFromSmiles(smi)
    cmap = coord_map(ref, m) if ref is not None else {}
    if cmap:
        # Pin the shared core, then tidy: Compute2DCoords leaves the molecule
        # tilted once the un-pinned atoms are placed, and these two restore a
        # level, standard-angle layout without disturbing the shared pose.
        rdDepictor.Compute2DCoords(m, coordMap=cmap)
        rdDepictor.NormalizeDepiction(m)
        rdDepictor.StraightenDepiction(m)
    else:
        rdDepictor.Compute2DCoords(m)
    d = rdMolDraw2D.MolDraw2DCairo(w, h)
    o = d.drawOptions()
    o.bondLineWidth = 2.6
    o.minFontSize = 17
    o.maxFontSize = 26
    o.addStereoAnnotation = False
    o.padding = 0.04
    if hl:
        bonds = [b.GetIdx() for b in m.GetBonds()
                 if b.GetBeginAtomIdx() in hl and b.GetEndAtomIdx() in hl]
        rdMolDraw2D.PrepareAndDrawMolecule(
            d, m, highlightAtoms=hl,
            highlightAtomColors={i: GREEN_HL for i in hl},
            highlightBonds=bonds,
            highlightBondColors={b: GREEN_HL for b in bonds})
    else:
        rdMolDraw2D.PrepareAndDrawMolecule(d, m)
    d.FinishDrawing()
    return mpimg.imread(BytesIO(d.GetDrawingText()), format="png")


def main() -> None:
    fig = plt.figure(figsize=(19.5, 9.6))
    gs = fig.add_gridspec(4, 3, height_ratios=[0.46, 1.20, 1.20, 1.00],
                          hspace=0.11, wspace=0.045,
                          left=0.012, right=0.988, top=0.925, bottom=0.03)

    for col, ex in enumerate(EXAMPLES):
        hl = (edited_atoms(ex["src"], ex["cand"])
              if ex["highlight"] == "mcs" else list(ex["highlight"]))

        # ---- header: verdict + optimisation goal
        ax = fig.add_subplot(gs[0, col]); ax.axis("off")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.add_patch(plt.Rectangle((0.0, 0.60), 1.0, 0.40, transform=ax.transAxes,
                                   facecolor=ex["colour"], edgecolor="none"))
        ax.text(0.022, 0.80, ex["tag"], fontsize=20, fontweight="bold",
                color="white", va="center")
        goal = "     ".join("↑ " + SHORT[p] for p, _, _ in ex["props"])
        ax.text(0.022, 0.26, "goal:  " + goal, fontsize=19, color=INK, va="center")

        # ---- starting molecule
        ax = fig.add_subplot(gs[1, col]); ax.axis("off")
        ref = Chem.MolFromSmiles(ex["src"])
        rdDepictor.Compute2DCoords(ref)
        ax.imshow(render(ex["src"], 820, 340))
        ax.text(0.012, 1.0, "starting molecule", transform=ax.transAxes,
                fontsize=14.5, color=MUTED, va="bottom")

        # ---- optimised molecule
        ax = fig.add_subplot(gs[2, col]); ax.axis("off")
        ax.imshow(render(ex["cand"], 820, 340, hl=hl, ref=ref))
        ax.text(0.012, 1.0, f"model's proposal  ({ex['change']})",
                transform=ax.transAxes, fontsize=14.5, color=MUTED, va="bottom")

        # ---- property table
        ax = fig.add_subplot(gs[3, col]); ax.axis("off")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        y, rowh = 78.0, 13.0
        ax.text(2, 92, "property", fontsize=13.5, color=MUTED)
        ax.text(52, 92, "before", fontsize=13.5, color=MUTED, ha="right")
        ax.text(72, 92, "after", fontsize=13.5, color=MUTED, ha="right")
        ax.text(98, 92, "change", fontsize=13.5, color=MUTED, ha="right")
        ax.plot([2, 98], [87, 87], color=GRID, lw=1.4)
        for p, b, a in ex["props"]:
            bad = (ex["flag"] == p)
            c = ex["colour"] if bad else INK
            w = "bold" if bad else "normal"
            ax.text(2, y - 4, LONG[p], fontsize=14.5, color=c, fontweight=w)
            ax.text(52, y - 4, f"{b:.4f}", fontsize=14.5, color=c, ha="right")
            ax.text(72, y - 4, f"{a:.4f}", fontsize=14.5, color=c, ha="right")
            ax.text(98, y - 4, f"{a - b:+.4f}", fontsize=14.5, color=c,
                    ha="right", fontweight=w)
            y -= rowh
        ax.text(2, 26, ex["note"], fontsize=13.5, color=MUTED, va="top")
        ax.text(98, 1, ex["iid"], fontsize=11, color="#B9C0C8", va="bottom", ha="right")

    fig.text(0.012, 0.978, "Three optimization examples",
             fontsize=27, fontweight="bold", color=INK, va="top")

    fig.savefig(OUT / "result_examples.png")
    plt.close(fig)
    print("wrote", OUT / "result_examples.png")


if __name__ == "__main__":
    main()
