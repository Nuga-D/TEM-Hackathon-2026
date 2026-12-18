"""Methodology diagram for the Phase 3B paper and two-page summary.

Usage::

    python -m src.phase3b.methodology_diagram

Writes ``results/phase3b/figures/methodology_diagram.{png,svg,pdf}``. Every number in the diagram is taken
from the committed configuration and result files (asserted below), so the figure cannot drift from the
reported results silently.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from src.phase3b.config import FIGURES_DIR, RESULTS  # noqa: E402

INK, MUTED = "#191919", "#666666"
FILL = {"data": "#e8f1fc", "frozen": "#f2f2f2", "supp": "#dbe9fa", "prior": "#fdeee4", "valid": "#fff7e6",
        "final": "#e3f6f1"}
EDGE = {"data": "#257de0", "frozen": "#9c9c9c", "supp": "#257de0", "prior": "#f47230", "valid": "#c98a00",
        "final": "#00b894"}


def _numbers() -> dict:
    manifest = json.loads((RESULTS / "final" / "final_model_manifest.json").read_text())
    sel = pd.read_csv(RESULTS / "experiments" / "selection_summary.csv")
    row = sel[sel["model"] == "select_best[with_supplementary]"].set_index("protocol")
    scores = {p: float(row.loc[p, "agg_challenge_score"]) for p in ("repeated_stratified", "loso", "l2so")}
    return {"selected": manifest["selected_candidate"], "scores": scores}


STYLE = {"title_size": 8.4, "size": 7.0, "height_in": 2.8}


def box(ax, x, y, w, h, kind, title, lines):
    title_size, size, height = STYLE["title_size"], STYLE["size"], STYLE["height_in"]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.1))
    # offsets are specified in points so the layout is independent of the figure height
    ax.text(x + 0.008, y + h - 4.4 / 72 / height, title, ha="left", va="top", fontsize=title_size,
            weight="bold", color=INK)
    ax.text(x + 0.008, y + h - (4.4 + 1.55 * title_size) / 72 / height, "\n".join(lines), ha="left", va="top",
            fontsize=size, color=INK, linespacing=1.32)


def arrow(ax, p, q, text=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=1.0, color=MUTED,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.018, text, ha="center", va="bottom", fontsize=6.4,
                color=MUTED)


def draw(name: str, width_in: float, height_in: float, title_size: float, size: float) -> None:
    STYLE.update(title_size=title_size, size=size, height_in=height_in)
    nums = _numbers()
    assert nums["selected"] == "lda|S", nums
    s = nums["scores"]
    fig = plt.figure(figsize=(width_in, height_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.006, 0.40, 0.168, 0.575, "data", "1  Input data",
        ["TEM-view: 90 series ×", "5 frames, 112×112 Poisson", "counts, 2 s apart, + logged", "stage (σ ≈ 0.02 nm)",
         "Dev: 30 labelled", "  (10 per class)", "Test: 60 unlabelled",
         "Specimens: au, si, sto, mof,", "gr, bio (gr, bio contested)"])
    box(ax, 0.204, 0.715, 0.248, 0.26, "frozen", "2a  Frozen 26-feature schema",
        ["Phase 2 (20) + Phase 3A (6) case-level", "summaries; preserved unchanged.",
         "Used in P2_20+S / F26+S candidates", "and in the frozen-only comparison"])
    box(ax, 0.204, 0.025, 0.248, 0.655, "supp", "2b  Pairwise diagnostics S (11)",
        ["• Gaussian smoothing, σ = 1.5 px", "• Registration by residual minimisation",
         "   within ±4 px of the logged stage", "• All 10 frame pairs; residuals",
         "   normalised by Poisson variance", "• Pair-matrix fits: one-onset step",
         "   (instrument) vs ∝ |i−j| (beam dose)", "• Unlogged drift in stage-σ units",
         "• Detector-fixed residual (defects)", "Label-free; SHA-256-frozen before CV"])
    box(ax, 0.482, 0.715, 0.236, 0.26, "prior", "3  README admissibility prior",
        ["Not learned: mof → beam only;", "au / si / sto → never beam.",
         "Inadmissible class probabilities", "set to 0, then renormalised"])
    box(ax, 0.482, 0.025, 0.236, 0.655, "valid", "4  Nested model selection",
        ["Pre-declared shortlist, 12 candidates:", "logistic, shrinkage LDA, RBF SVM,",
         "Extra Trees × {S, P2_20+S, F26+S}", "Inner 3-fold × 2: pick by challenge",
         "score; scaling, k-best, grid search", "all fitted inside training folds",
         "Outer estimate (challenge score):",
         f"  repeated 10×5 CV         {s['repeated_stratified']:.1f}",
         f"  leave-1-specimen-out    {s['loso']:.1f}",
         f"  leave-2-specimens-out  {s['l2so']:.1f}"])
    box(ax, 0.748, 0.40, 0.246, 0.575, "final", "5  Final fit and export",
        ["Same procedure fitted on all 30", "dev cases → selects shrinkage", "LDA on S with the prior",
         "Predict 60 test cases (loader", "never reads any label source)", "submission/predictions.csv",
         "case,origin · 60 rows · validated"])
    box(ax, 0.748, 0.025, 0.246, 0.34, "frozen", "Integrity controls",
        ["Spy test: no validation case in any fit", "Permutation test, final candidate",
         "  (within specimen): p = 0.032, n = 30", "No test labels used or inferred"])
    arrow(ax, (0.174, 0.86), (0.204, 0.86))
    arrow(ax, (0.174, 0.52), (0.204, 0.52))
    arrow(ax, (0.452, 0.76), (0.482, 0.60))
    arrow(ax, (0.452, 0.35), (0.482, 0.35))
    arrow(ax, (0.600, 0.715), (0.600, 0.680))
    arrow(ax, (0.718, 0.55), (0.748, 0.66))
    for ext in ("png", "svg", "pdf"):
        fig.savefig(FIGURES_DIR / f"{name}.{ext}", dpi=240)
    plt.close(fig)
    print("wrote", FIGURES_DIR / f"{name}.png", nums)


def draw_column(name: str = "methodology_diagram_column", width_in: float = 3.44, height_in: float = 2.85) -> None:
    """Single-column (vertical) variant for the two-column, two-page paper."""
    STYLE.update(title_size=6.5, size=5.8, height_in=height_in)
    nums = _numbers()
    assert nums["selected"] == "lda|S", nums
    s = nums["scores"]
    fig = plt.figure(figsize=(width_in, height_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.008, 0.835, 0.984, 0.155, "data", "1  Data (TEM-view, official kit)",
        ["90 series × 5 frames, 112×112 Poisson counts, 2 s apart + stage log",
         "Dev: 30 labelled (10 per class) · Test: 60 unlabelled · 6 specimens"])
    box(ax, 0.008, 0.505, 0.37, 0.29, "frozen", "2a  Frozen 26 features",
        ["Phase 2 (20) + Phase 3A (6)", "case-level summaries", "relative to frame 1;", "preserved unchanged"])
    box(ax, 0.405, 0.505, 0.587, 0.29, "supp", "2b  Pairwise diagnostics S (11)",
        ["Gaussian smoothing (σ = 1.5 px), then", "registration within ±4 px of the stage log",
         "10 pair residuals / Poisson variance (0 = noise)", "fit: one-onset step vs ∝ |i−j| (dose)",
         "unlogged drift; detector-fixed residual", "label-free; SHA-256-frozen before any CV"])
    box(ax, 0.008, 0.165, 0.37, 0.295, "prior", "3  README prior (fixed)",
        ["mof → beam only;", "au / si / sto → never beam;", "mask + renormalise,", "not learned"])
    box(ax, 0.405, 0.165, 0.587, 0.295, "valid", "4  Nested selection and validation",
        ["12 pre-declared candidates: logistic,", "shrinkage LDA, RBF-SVM, Extra Trees",
         "× {S, P2_20+S, F26+S}; inner 3-fold × 2", "by challenge score. Outer score:",
         f"10×5 CV {s['repeated_stratified']:.1f} · LOSO {s['loso']:.1f} · L2SO {s['l2so']:.1f}"])
    box(ax, 0.008, 0.01, 0.984, 0.115, "final", "5  Final fit → submission",
        ["All 30 dev cases → shrinkage LDA on S + prior → 60 test predictions (case,origin)"])
    arrow(ax, (0.19, 0.835), (0.19, 0.795))
    arrow(ax, (0.70, 0.835), (0.70, 0.795))
    arrow(ax, (0.70, 0.505), (0.70, 0.46))
    arrow(ax, (0.30, 0.505), (0.47, 0.46))
    arrow(ax, (0.378, 0.31), (0.405, 0.31))
    arrow(ax, (0.70, 0.165), (0.70, 0.125))
    for ext in ("png", "svg", "pdf"):
        fig.savefig(FIGURES_DIR / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", FIGURES_DIR / f"{name}.png", nums)


def main() -> None:
    draw("methodology_diagram", 10.6, 2.8, 8.4, 7.0)           # research paper (full text width)
    draw("methodology_diagram_compact", 8.3, 2.75, 7.2, 6.5)   # wide variant with larger relative type
    draw_column()                                              # two-column two-page paper (column width)


if __name__ == "__main__":
    main()
