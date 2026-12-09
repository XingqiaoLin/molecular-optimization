#!/usr/bin/env python3
"""Poster panel: our three arms against the published GeLLM3O-P(4) Mistral baseline.

Our rows are read from docs/artifacts/sr_ladder.json (SR@20, the published
protocol: best of 20 candidates with oracle selection, n = 2,496 IND/seen).
The baseline row is QUOTED from Dey, Hu & Ning, ACL 2025, Table 3 -- not re-run
here -- and uses the same metric on the same task split.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "docs" / "artifacts"
OUT = ROOT / "docs" / "figures"

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#D8DDE3"
BAND = "#EAF1FA"          # tint behind our own rows
TASKS = ["BDP", "BDQ", "BPQ", "DPQ", "BDPQ"]
FULL = {"BDP": "BBBP \u00b7 DRD2\nplogP", "BDQ": "BBBP \u00b7 DRD2\nQED",
        "BPQ": "BBBP \u00b7 plogP\nQED", "DPQ": "DRD2 \u00b7 plogP\nQED",
        "BDPQ": "BBBP \u00b7 DRD2\nplogP \u00b7 QED"}

# Dey, Hu & Ning (ACL 2025), GeLLM3O-P(4) Mistral-7B. Published, not re-run.
GELLM3O = {"BDP": 81.4, "BDQ": 82.6, "BPQ": 96.2, "DPQ": 66.6, "BDPQ": 57.4, "mean": 76.8}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "figure.facecolor": "white",
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def main() -> None:
    arms = json.loads((ART / "sr_ladder.json").read_text())["arms"]
    rows = [("GeLLM3O-P(4)  Mistral-7B", "published baseline",
             [GELLM3O[t] for t in TASKS], GELLM3O["mean"], False)]
    for key, label in (("real", "image + SMILES"),
                       ("aimnet2", "+ AIMNet2 charges"),
                       ("noimage", "SMILES only")):
        pt = arms[key]["per_task"]
        rows.append((label, "ours", [pt[t]["SR@20"] for t in TASKS],
                     arms[key]["overall"]["SR@20"], True))

    fig, ax = plt.subplots(figsize=(14.6, 6.6))
    ax.set_xlim(0, 112); ax.set_ylim(0, 100); ax.axis("off")

    xlab = 2.0                       # left edge of the model-name column
    xcols = [36.5, 48.5, 60.5, 72.5, 84.5]   # task columns (centres)
    xmean = 96.0                     # mean column (centre)
    ytop, rowh = 58.0, 11.5

    ax.text(xlab, 80.0, "Success rate against published baseline",
            fontsize=22, fontweight="bold", color=INK, va="bottom")
#     ax.text(xlab, 88.0,
#             "best of 20 candidates with oracle selection — the benchmark's own protocol\n"
#             "n = 2,496 molecule×task instances, five in-distribution tasks",
#             fontsize=13.5, color=MUTED, va="top", linespacing=1.5)

    # ---- header
    for x, t in zip(xcols, TASKS):
        ax.text(x, ytop + 14.0, t, fontsize=15.5, fontweight="bold", color=INK, ha="center")
        ax.text(x, ytop + 10.0, FULL[t], fontsize=10.5, color=MUTED, ha="center", va="top",
                linespacing=1.45)
    ax.text(xmean, ytop + 14.0, "Mean", fontsize=15.5, fontweight="bold", color=INK, ha="center")
    ax.plot([xlab, 100], [ytop, ytop], color=INK, lw=2.0)

    # ---- rows
    for i, (label, kind, vals, mean, ours) in enumerate(rows):
        y = ytop - rowh * (i + 0.5)
        if ours:
            ax.add_patch(Rectangle((xlab - 1.2, y - rowh / 2 + 0.6), 101.2 - xlab, rowh - 1.2,
                                   facecolor=BAND, edgecolor="none", zorder=0))
        ax.text(xlab, y + 1.4, label, fontsize=15.5,
                fontweight="bold" if ours else "normal", color=INK, va="center")
        ax.text(xlab, y - 3.4, kind, fontsize=13, color=MUTED, va="center",
                style="italic")
        best = max(r[3] for r in rows)
        for x, v in zip(xcols, vals):
            top = v == max(r[2][xcols.index(x)] for r in rows)
            ax.text(x, y, f"{v:.1f}", fontsize=15.5, ha="center", va="center",
                    color=INK, fontweight="bold" if top else "normal")
        ax.text(xmean, y, f"{mean:.1f}", fontsize=18, ha="center", va="center",
                fontweight="bold", color=BLUE if mean == best else INK)
        if i == 0:
            ax.plot([xlab, 100], [y - rowh / 2, y - rowh / 2], color=GRID, lw=1.6)

#     # ---- brace marking the three indistinguishable arms
#     ytop_arms = ytop - rowh * 1.0
#     ybot_arms = ytop - rowh * 4.0
#     ax.plot([100.8, 100.8], [ytop_arms, ybot_arms], color=MUTED, lw=2, clip_on=False)
#     for yy in (ytop_arms, ybot_arms):
#         ax.plot([99.6, 100.8], [yy, yy], color=MUTED, lw=2, clip_on=False)
#     ax.text(102.4, (ytop_arms + ybot_arms) / 2,
#             "statistically\nindistinguishable\n(p ≥ 0.18)",
#             fontsize=12.5, color=MUTED, va="center", ha="left", linespacing=1.5)

#     ax.text(xlab, ybot_arms - 6.0,
#             "Baseline row quoted from Dey, Hu & Ning (ACL 2025), not re-run. The +11.4-point gain "
#             "comes from the backbone and\ntraining recipe, not from the molecular image — our "
#             "three input variants differ by less than the protocol's own noise.",
#             fontsize=12.5, color=MUTED, va="top", linespacing=1.6)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "result_vs_baseline.png")
    plt.close(fig)
    print("wrote", OUT / "result_vs_baseline.png")


if __name__ == "__main__":
    main()
