"""Publication-quality static figures for Phase 3B contingency results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .workflow import FIGURES, ORIGINS, RESULTS, load_development_data


COLORS = {"sample": "#0072B2", "instrument": "#D55E00", "beam": "#009E73"}
LABELS = {"sample": "Sample", "instrument": "Instrument", "beam": "Beam"}


def style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "lines.linestyle": "-",
        }
    )


def save_all(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(FIGURES / f"{stem}.{suffix}", bbox_inches="tight")
    plt.close(fig)


def feature_distributions(data: pd.DataFrame) -> None:
    features = [
        "ctf_radial_step_score",
        "fourier_quadrupole_step",
        "unlogged_drift_velocity_evidence",
        "step_vs_dose_trajectory_evidence",
        "detector_coordinate_log_likelihood_ratio",
        "robust_global_gain_step",
    ]
    titles = [
        "Radial optical step",
        "Fourier quadrupole step",
        "Residual drift velocity",
        "Step vs dose trajectory",
        "Detector-coordinate evidence",
        "Global gain step",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.8))
    order = list(ORIGINS)
    for axis, feature, title in zip(axes.flat, features, titles):
        sns.boxplot(
            data=data,
            x="origin",
            y=feature,
            order=order,
            hue="origin",
            palette=COLORS,
            dodge=False,
            width=0.58,
            showfliers=False,
            ax=axis,
        )
        sns.stripplot(
            data=data,
            x="origin",
            y=feature,
            order=order,
            color="#333333",
            size=3.5,
            jitter=0.16,
            ax=axis,
        )
        axis.set_title(title)
        axis.set_xlabel("")
        axis.set_ylabel(feature.replace("_", " "))
        axis.set_xticks(range(len(order)), [LABELS[label] for label in order])
        legend = axis.get_legend()
        if legend:
            legend.remove()
    fig.suptitle("Frozen Phase 3A feature distributions by development origin", fontweight="bold")
    fig.tight_layout()
    save_all(fig, "new_feature_distributions")


def performance_comparison() -> None:
    model = pd.read_csv(RESULTS / "model_comparison.csv")
    ablation = pd.read_csv(RESULTS / "feature_ablation.csv")
    chosen = model.loc[
        ((model["model"] == "rbf_svm") & (model["feature_config"].isin(["A_20_no_metadata", "C_26_no_metadata"])))
        | ((model["model"] == "shrinkage_lda") & (model["feature_config"] == "C_26_no_metadata"))
        | ((model["model"] == "extra_trees") & (model["feature_config"] == "C_26_no_metadata"))
        | ((model["model"] == "ensemble_logistic_extra_trees") & (model["feature_config"] == "C_26_no_metadata"))
    ].copy()
    chosen["label"] = chosen["model"].replace(
        {
            "rbf_svm": "RBF SVM",
            "shrinkage_lda": "Shrinkage LDA",
            "extra_trees": "Extra Trees",
            "ensemble_logistic_extra_trees": "Logistic + Extra Trees",
        }
    ) + chosen["feature_config"].map(lambda x: " (20)" if x.startswith("A_") else " (26)")
    primary = ablation.loc[ablation["ablation"].eq("optical_temporal")].copy()
    primary["label"] = "Primary logistic (23)"
    plot = pd.concat(
        [chosen[["label", "protocol", "challenge_style_score"]], primary[["label", "protocol", "challenge_style_score"]]],
        ignore_index=True,
    )
    order = (
        plot.groupby("label")["challenge_style_score"].mean().sort_values(ascending=True).index.tolist()
    )
    fig, axis = plt.subplots(figsize=(8.5, 5.2))
    markers = {"repeated_stratified": "o", "leave_one_specimen_out": "s"}
    colors = {"repeated_stratified": "#4C78A8", "leave_one_specimen_out": "#F58518"}
    y_positions = {label: i for i, label in enumerate(order)}
    for label in order:
        block = plot.loc[plot["label"].eq(label)].set_index("protocol")
        if set(markers).issubset(block.index):
            xs = [block.loc[p, "challenge_style_score"] for p in markers]
            axis.plot(xs, [y_positions[label]] * 2, color="#A0A0A0", linewidth=1.2, zorder=1)
    for protocol, marker in markers.items():
        block = plot.loc[plot["protocol"].eq(protocol)]
        axis.scatter(
            block["challenge_style_score"],
            block["label"].map(y_positions),
            marker=marker,
            s=58,
            color=colors[protocol],
            label="Repeated stratified" if protocol.startswith("repeated") else "Leave one specimen out",
            zorder=2,
        )
    axis.set_yticks(range(len(order)), order)
    axis.set_xlabel("Challenge-style score (%)")
    axis.set_title("Validation performance and specimen-held-out robustness", fontweight="bold")
    axis.legend(loc="lower right")
    axis.grid(axis="y", visible=False)
    fig.tight_layout()
    save_all(fig, "model_performance_comparison")


def confusion_figure() -> None:
    aggregate = pd.read_csv(RESULTS / "feature_ablation_oof_aggregated.csv")
    backup = pd.read_csv(RESULTS / "oof_predictions_aggregated.csv")
    panels = []
    for protocol in ("repeated_stratified", "leave_one_specimen_out"):
        panels.append(
            (
                f"Primary — {'repeated CV' if protocol.startswith('repeated') else 'LOSO'}",
                aggregate.loc[aggregate["feature_config"].eq("optical_temporal") & aggregate["protocol"].eq(protocol)],
            )
        )
        panels.append(
            (
                f"Backup — {'repeated CV' if protocol.startswith('repeated') else 'LOSO'}",
                backup.loc[
                    backup["model"].eq("rbf_svm")
                    & backup["feature_config"].eq("C_26_no_metadata")
                    & backup["protocol"].eq(protocol)
                ],
            )
        )
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 7.3))
    for axis, (title, block) in zip(axes.flat, panels):
        matrix = pd.crosstab(block["origin"], block["prediction"]).reindex(
            index=ORIGINS, columns=ORIGINS, fill_value=0
        )
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            vmin=0,
            vmax=10,
            cbar=False,
            square=True,
            linewidths=0.6,
            linecolor="white",
            ax=axis,
        )
        axis.set_title(title)
        axis.set_xlabel("Predicted origin")
        axis.set_ylabel("True origin")
        axis.set_xticklabels([LABELS[x] for x in ORIGINS], rotation=25, ha="right")
        axis.set_yticklabels([LABELS[x] for x in ORIGINS], rotation=0)
    fig.suptitle("Primary and backup out-of-fold confusion matrices", fontweight="bold")
    fig.tight_layout()
    save_all(fig, "selected_model_confusion_matrices")


def ablation_figure() -> None:
    table = pd.read_csv(RESULTS / "feature_ablation.csv")
    display = {
        "baseline_20": "Baseline 20",
        "only_ctf_radial_step_score": "+ radial step",
        "only_fourier_quadrupole_step": "+ quadrupole",
        "only_step_vs_dose_trajectory_evidence": "+ trajectory",
        "optical_temporal": "+ optical/temporal group",
        "all_six": "+ all six",
    }
    table = table.loc[table["ablation"].isin(display)].copy()
    table["label"] = table["ablation"].map(display)
    table["protocol_label"] = table["protocol"].map(
        {"repeated_stratified": "Repeated stratified", "leave_one_specimen_out": "Leave one specimen out"}
    )
    order = list(display.values())
    fig, axis = plt.subplots(figsize=(9.0, 4.8))
    sns.barplot(
        data=table,
        x="label",
        y="challenge_style_score",
        hue="protocol_label",
        order=order,
        palette=["#4C78A8", "#F58518"],
        ax=axis,
    )
    axis.set_xlabel("")
    axis.set_ylabel("Challenge-style score (%)")
    axis.set_title("Logistic-regression feature ablation", fontweight="bold")
    axis.tick_params(axis="x", rotation=22)
    axis.legend(title="")
    fig.tight_layout()
    save_all(fig, "feature_ablation_performance")


def correlation_figure(data: pd.DataFrame, features: list[str]) -> None:
    correlation = data[features].corr(method="spearman")
    labels = [name.replace("_", " ") for name in features]
    fig, axis = plt.subplots(figsize=(10.8, 9.5))
    sns.heatmap(
        correlation,
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Spearman correlation", "shrink": 0.75},
        ax=axis,
    )
    axis.set_title("Frozen feature redundancy audit", fontweight="bold")
    axis.tick_params(axis="x", rotation=55, labelsize=7.5)
    axis.tick_params(axis="y", labelsize=7.5)
    fig.tight_layout()
    save_all(fig, "feature_correlation_heatmap")


def main() -> None:
    style()
    data, schema = load_development_data()
    feature_distributions(data)
    performance_comparison()
    confusion_figure()
    ablation_figure()
    correlation_figure(data, list(schema["numeric_feature_order"]))


if __name__ == "__main__":
    main()
