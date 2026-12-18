"""Physics figure: pairwise change matrices and the supplementary diagnostic space (development cases only).

Usage::

    python -m src.phase3b.physics_figure

Reads the committed ``results/phase3b/features/dev_features_supplementary.csv`` (label-free diagnostics,
including the 5x5 Poisson-normalised pair-residual matrix of every case) and the public development labels.
Writes ``results/phase3b/figures/pair_matrix_physics.{png,svg,pdf}``.

Panel a: excess pair residual R_ij (0 = shot noise) for the three representative development cases shown in
``figures/representative_labeled_sequences.png`` (sample case-031 / bio, instrument case-020 / si, beam
case-034 / mof). Panel b: every development case in the plane of two S diagnostics.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.phase3b.config import DEV_LABELS_CSV, FEATURES_DIR, FIGURES_DIR  # noqa: E402

CLASS_COLOR = {"sample": "#257de0", "instrument": "#f47230", "beam": "#00b894"}
CLASS_MARKER = {"sample": "o", "instrument": "s", "beam": "^"}
EXAMPLES = [("case-031", "sample"), ("case-020", "instrument"), ("case-034", "beam")]
INK, MUTED = "#191919", "#666666"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#9cc3f0", "#257de0", "#0d3f7a"])


def main() -> None:
    feats = pd.read_csv(FEATURES_DIR / "dev_features_supplementary.csv")
    data = feats.merge(pd.read_csv(DEV_LABELS_CSV), on="case")
    assert len(data) == 30
    plt.rcParams.update({"font.size": 6.8, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(3.45, 3.35))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.55], width_ratios=[1, 1, 1, 0.07], hspace=0.50,
                          wspace=0.28, left=0.13, right=0.88, top=0.90, bottom=0.12)
    mats = {c: np.log10(1 + np.clip(np.array(json.loads(
        data.loc[data.case == c, "pair_matrix_json"].iloc[0])), 0, None)) for c, _ in EXAMPLES}
    vmax = max(m.max() for m in mats.values())
    for k, (case, origin) in enumerate(EXAMPLES):
        ax = fig.add_subplot(gs[0, k])
        im = ax.imshow(mats[case], cmap=BLUES, vmin=0, vmax=vmax)
        spec = data.loc[data.case == case, "specimen"].iloc[0]
        ax.set_title(f"{origin}\n{case} ({spec})", fontsize=6.6, color=CLASS_COLOR[origin], pad=2.5)
        ax.set_xticks(range(5), [str(i) for i in range(1, 6)], fontsize=5.6)
        ax.set_yticks(range(5), [str(i) for i in range(1, 6)] if k == 0 else [], fontsize=5.6)
        ax.tick_params(length=1.5, pad=1)
        ax.set_xlabel("frame j", fontsize=5.8, labelpad=1)
        if k == 0:
            ax.set_ylabel("frame i", fontsize=5.8, labelpad=1)
    cax = fig.add_subplot(gs[0, 3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("log₁₀(1 + Rᵢⱼ)", fontsize=5.8, labelpad=2)
    cb.ax.tick_params(labelsize=5.4, length=1.5)
    cb.outline.set_edgecolor(MUTED)
    fig.text(0.01, 0.965, "a", fontsize=8, weight="bold", color=INK)

    ax = fig.add_subplot(gs[1, :3])
    for origin in ("sample", "instrument", "beam"):
        sub = data[data.origin == origin]
        ax.scatter(sub.step_minus_progressive, sub.max_pair_excess_log, s=16, marker=CLASS_MARKER[origin],
                   facecolor=CLASS_COLOR[origin], edgecolor="white", linewidth=0.6, label=f"{origin} (n={len(sub)})",
                   zorder=3)
    for case, origin in EXAMPLES:
        r = data[data.case == case].iloc[0]
        ax.annotate(case[-3:], (r.step_minus_progressive, r.max_pair_excess_log), xytext=(3, 3),
                    textcoords="offset points", fontsize=5.6, color=INK)
    ax.axvline(0, color="#9c9c9c", lw=0.6, ls=":", zorder=1)
    ax.set_xlabel("step_minus_progressive  (← dose-progressive   |   abrupt step →)", fontsize=6.0)
    ax.set_ylabel("max_pair_excess_log", fontsize=6.0)
    ax.grid(color="#e8e8e8", lw=0.5, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=5.8, frameon=False,
              handletextpad=0.1, columnspacing=0.9, borderaxespad=0.3)
    fig.text(0.01, 0.585, "b", fontsize=8, weight="bold", color=INK)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(FIGURES_DIR / f"pair_matrix_physics.{ext}", dpi=300)
    print("wrote", FIGURES_DIR / "pair_matrix_physics.png")


if __name__ == "__main__":
    main()
