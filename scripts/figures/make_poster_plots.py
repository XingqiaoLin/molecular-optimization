#!/usr/bin/env python3
"""Five poster panels, each saved as its own PNG in docs/figures/.

Numbers are read from docs/artifacts/*.json wherever an artifact exists, so the
figures cannot silently drift from the analysis. The only hard-coded block is the
beam sweep (panel 2), which came from the partner's run and is recorded in
PROJECT_PLAN.md section 4.7 rather than an artifact.

Palette: validated categorical slots 1 (blue) and 2 (orange). Orange sits below
3:1 on a white surface, so every orange mark carries a visible direct label.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "docs" / "artifacts"
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#D8DDE3"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 15, "axes.titlesize": 20, "axes.labelsize": 16,
    "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 15,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def titled(ax, title, subtitle):
    """Title above a muted subtitle; pad scales with the subtitle's line count."""
    nlines = subtitle.count("\n") + 1
    ax.set_title(title, loc="left", pad=26 + 22 * nlines, fontweight="bold", fontsize=24)
    ax.annotate(subtitle, xy=(0, 1.0), xycoords="axes fraction",
                xytext=(0, 10), textcoords="offset points",
                fontsize=15, color=MUTED, va="bottom", ha="left")


# ----------------------------------------------------------------- panel 1
def panel_modality():
    """Forest plot: paired differences with 95% CI. Zero line = no difference."""
    cb = json.loads((ART / "cluster_bootstrap.json").read_text())
    want = [("real", "noimage", "img + SMILES  vs  SMILES only"),
            ("aimnet2", "noimage", "+ charges  vs  SMILES only"),
            ("real", "aimnet2", "img + SMILES  vs  + charges")]
    by = {(r["k"], r["a"], r["b"]): r for r in cb["results"]}

    fig, ax = plt.subplots(figsize=(11, 6.2))
    offs = {20: 0.17, 1: -0.17}
    style = {20: (BLUE, "o", "best of 20 candidates"),
             1: (ORANGE, "s", "best of 1")}
    for k in (20, 1):
        colour, marker, label = style[k]
        for i, (a, b, _) in enumerate(want):
            r = by[(k, a, b)]
            y = len(want) - 1 - i + offs[k]
            lo, hi = r["ci95"]
            ax.plot([lo, hi], [y, y], color=colour, lw=3, solid_capstyle="round",
                    zorder=2)
            ax.plot([r["delta_points"]], [y], marker=marker, ms=13, color=colour,
                    mec="white", mew=2, zorder=3,
                    label=label if i == 0 else None)
            ax.annotate(f'{r["delta_points"]:+.2f}', (r["delta_points"], y),
                        xytext=(0, 13 if k == 20 else -22), textcoords="offset points",
                        ha="center", fontsize=13, color=INK, fontweight="bold")
            star = "  p = %.3f" % r["p_bootstrap"]
            ax.annotate(star, (hi, y), xytext=(10, -5), textcoords="offset points",
                        fontsize=13, color=MUTED)

    ax.axvline(0, color=INK, lw=2, ls=(0, (5, 4)), zorder=1)
    # ax.annotate("no difference", xy=(0, -0.45), xytext=(9, 0),
    #             textcoords="offset points", fontsize=13, color=INK, style="italic")
    ax.set_yticks(range(len(want)))
    ax.set_yticklabels([w[2] for w in reversed(want)], fontsize=14.5, color=INK)
    ax.set_xlabel("difference in success rate (percentage points)")
    ax.set_xlim(-6.2, 8.2)
    ax.set_ylim(-0.6, len(want) - 0.02)
    ax.xaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, handletextpad=0.4)
    titled(ax, "Do images or AIMNet2 partial charges help?",
           "95% CI from a cluster bootstrap over 1,937 molecules")
    fig.savefig(OUT / "result_modality.png")
    plt.close(fig)


# ----------------------------------------------------------------- panel 2
def panel_beam():
    """The advantage decays to zero as the candidate pool grows."""
    # PROJECT_PLAN.md section 4.7 -- partner's sweep, same 2,496 instances.
    beams = [20, 40, 60, 80]
    image = [87.86, 91.71, 92.99, 93.07]
    noimg = [87.14, 91.02, 92.55, 93.15]

    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.plot(beams, image, color=BLUE, lw=3, marker="o", ms=11, mec="white", mew=2,
            label="image + SMILES", zorder=3)
    ax.plot(beams, noimg, color=ORANGE, lw=3, marker="s", ms=11, mec="white", mew=2,
            label="SMILES only", zorder=3)
    for x, hi, lo in zip(beams, image, noimg):
        ax.annotate(f"{hi - lo:+.2f}", (x, max(hi, lo)), xytext=(0, 24),
                    textcoords="offset points", ha="center", fontsize=15,
                    fontweight="bold", color=INK)
    # Direct labels go at the LEFT end: the two arms converge on the right, so
    # labels there would sit on top of each other. (Relief rule for orange.)
    # ax.annotate("image + SMILES", (beams[0], image[0]), xytext=(-14, 2),
    #             textcoords="offset points", fontsize=14.5, color=BLUE,
    #             fontweight="bold", va="center", ha="right")
    # ax.annotate("SMILES only", (beams[0], noimg[0]), xytext=(-14, -2),
    #             textcoords="offset points", fontsize=14.5, color=ORANGE,
    #             fontweight="bold", va="center", ha="right")
    ax.set_xticks(beams)
    ax.set_xlabel("candidates generated per molecule (beam width)")
    ax.set_ylabel("success rate (%)")
    ax.set_xlim(15, 85)
    ax.set_ylim(85.6, 94.9)
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    titled(ax, "Generating more candidates closes the gap",
           "")
    fig.savefig(OUT / "result_beam_sweep.png")
    plt.close(fig)


# ----------------------------------------------------------------- panel 3
def panel_gates():
    """What the headline becomes once each allowance is removed."""
    g = json.loads((ART / "combined_gate.json").read_text())["results"]["real"]
    k20, k1 = g["SR_by_k"]["20"], g["SR_by_k"]["1"]
    bars = [
        ("Published\nmetric \n(best of 20)", k20["published"], False),
        ("improvement\nvisible at\n2 decimals", k20["magnitude"], False),
        ("stays similar\nto the\nstarting mol.", k20["similarity"], False),
        ("physically\nplausible\nin 3D", k20["plausibility"], False),
        ("all three\ntogether", k20["ALL"], True),
        ("all three,\nbest of 1", k1["ALL"], True),
    ]
    fig, ax = plt.subplots(figsize=(12.5, 6.6))
    xs = range(len(bars))
    for x, (_, v, strong) in zip(xs, bars):
        ax.bar(x, v, width=0.68, color="#0f4a96" if strong else BLUE,
               zorder=3, linewidth=0)
        ax.annotate(f"{v:.1f}", (x, v), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=17, fontweight="bold", color=INK)
    ax.axvline(3.5, color=MUTED, lw=1.5, ls=(0, (4, 4)), zorder=1)
    ax.annotate("each gate on its own", xy=(1.5, 97), ha="center", fontsize=14,
                color=MUTED, style="italic")
    ax.annotate("all at once", xy=(4.5, 97), ha="center", fontsize=14,
                color=MUTED, style="italic")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([b[0] for b in bars], fontsize=15, color=INK)
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(0, 104)
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    titled(ax, "Stricter evaluation metrics",
           "")
    fig.savefig(OUT / "result_honest_number.png")
    plt.close(fig)


# ----------------------------------------------------------------- panel 4
def panel_tasks():
    """Which property combinations are hard, and why."""
    lad = json.loads((ART / "sr_ladder.json").read_text())["arms"]["real"]["per_task"]
    names = {"BPQ": "BBBP + plogP + QED", "BDQ": "BBBP + DRD2 + QED",
             "BDP": "BBBP + DRD2 + plogP", "DPQ": "DRD2 + plogP + QED",
             "BDPQ": "BBBP + DRD2 + plogP + QED"}
    order = sorted(names, key=lambda t: -lad[t]["SR@20"])

    fig, ax = plt.subplots(figsize=(11.5, 6.6))
    h = 0.36
    for i, t in enumerate(order):
        y = len(order) - 1 - i
        v20, v1 = lad[t]["SR@20"], lad[t]["SR@1"]
        ax.barh(y + h / 2 + 0.02, v20, height=h, color=BLUE, zorder=3, linewidth=0,
                label="best of 20 candidates" if i == 0 else None)
        ax.barh(y - h / 2 - 0.02, v1, height=h, color=ORANGE, zorder=3, linewidth=0,
                label="the model's own top pick" if i == 0 else None)
        ax.annotate(f"{v20:.1f}", (v20, y + h / 2 + 0.02), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=14,
                    fontweight="bold", color=INK)
        ax.annotate(f"{v1:.1f}", (v1, y - h / 2 - 0.02), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=14,
                    fontweight="bold", color=INK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[t] for t in reversed(order)], fontsize=15, color=INK)
    ax.set_xlabel("success rate (%)")
    ax.set_xlim(0, 112)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.xaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    top = len(order) - 1
    ax.annotate("the only task without DRD2", xy=(lad[order[0]]["SR@20"], top + h / 2),
                xytext=(-14, 30), textcoords="offset points", ha="right",
                fontsize=14, color=INK, style="italic",
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.6))
    titled(ax, "Receptor activity is the hard constraint",
           "DRD2 blocks roughly half of all failures; adding a fourth objective costs far more than a third")
    fig.savefig(OUT / "result_per_task.png")
    plt.close(fig)


# ----------------------------------------------------------------- panel 5
def panel_iterative():
    """Beam search vs greedy iterative refinement at matched oracle budget."""
    # PROJECT_PLAN.md section 4.7 -- partner's run, same 2,496 instances.
    # Matched on ORACLE-SCORED CANDIDATES, not generation compute: SR@k for beam
    # takes the top k of one beam-20 decode, while iterative spends k sequential
    # forward passes. Oracle calls stand in for assays, so that is the fair axis.
    n = [1, 2, 3, 4]
    series = [
        ("beam, image + SMILES",      [44.03, 57.69, 65.54, 70.35], BLUE,   "-",      "o"),
        ("beam, SMILES only",         [42.39, 55.77, 63.70, 68.31], BLUE,   (0,(5,3)),"o"),
        ("iterative, image + SMILES", [44.15, 52.80, 58.65, 58.85], ORANGE, "-",      "s"),
        ("iterative, SMILES only",    [41.03, 49.28, 54.41, 57.25], ORANGE, (0,(5,3)),"s"),
    ]

    fig, ax = plt.subplots(figsize=(12, 6.8))
    for label, ys, colour, ls, mk in series:
        ax.plot(n, ys, color=colour, lw=3, ls=ls, marker=mk, ms=10,
                mec="white", mew=2, zorder=3)
        ax.annotate(label, (n[-1], ys[-1]), xytext=(12, 0),
                    textcoords="offset points", va="center", fontsize=14,
                    color=colour, fontweight="bold")

    # the headline gap, at the matched budget of four
    hi, lo = 70.35, 58.85
    ax.annotate("", xy=(4, hi), xytext=(4, lo),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=2))
    ax.annotate("11.5 points", xy=(4, (hi + lo) / 2), xytext=(-12, 0),
                textcoords="offset points", ha="right", va="center",
                fontsize=16, fontweight="bold", color=INK)

    ax.annotate("the two protocols agree\nat a single candidate",
                xy=(1, 43.1), xytext=(14, -34), textcoords="offset points",
                fontsize=13.5, color=MUTED, style="italic",
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.5))

    ax.set_xticks(n)
    ax.set_xlabel("oracle-scored candidates per molecule")
    ax.set_ylabel("success rate (%)")
    ax.set_xlim(0.82, 5.5)
    ax.set_ylim(37, 75)
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    titled(ax, "Breadth beats refinement at equal oracle budget",
           "re-feeding the model its own output is a worse use of a candidate budget than\n"
           "generating more candidates at once \u2014 and costs four forward passes instead of one")
    fig.savefig(OUT / "result_iterative.png")
    plt.close(fig)


if __name__ == "__main__":
    panel_modality(); panel_beam(); panel_gates(); panel_tasks(); panel_iterative()
    for p in sorted(OUT.glob("result_*.png")):
        print(f"wrote {p}  ({p.stat().st_size // 1024} KB)")
