"""Freeze the Phase 3B contingency recommendation from completed validation tables."""

from __future__ import annotations

import json

import pandas as pd

from .workflow import RESULTS, SCHEMA_PATH, feature_configurations, load_development_data, sha256


def metric_record(frame: pd.DataFrame, **filters) -> dict:
    selected = frame.copy()
    for column, value in filters.items():
        selected = selected.loc[selected[column].eq(value)]
    if len(selected) != 1:
        raise ValueError(f"Expected one metric row for {filters}, found {len(selected)}")
    return selected.iloc[0].to_dict()


def main() -> None:
    data, schema = load_development_data()
    configs = feature_configurations(schema)
    comparison = pd.read_csv(RESULTS / "model_comparison.csv")
    ablation = pd.read_csv(RESULTS / "feature_ablation.csv")
    new = [item["name"] for item in schema["retained_phase3a_numeric_features"]]
    original = [item["name"] for item in schema["original_phase2_numeric_features"]]
    optical_temporal = [
        "ctf_radial_step_score",
        "fourier_quadrupole_step",
        "step_vs_dose_trajectory_evidence",
    ]
    primary_metrics = {
        protocol: metric_record(ablation, ablation="optical_temporal", protocol=protocol)
        for protocol in ("repeated_stratified", "leave_one_specimen_out")
    }
    backup_metrics = {
        protocol: metric_record(
            comparison,
            model="rbf_svm",
            feature_config="C_26_no_metadata",
            protocol=protocol,
        )
        for protocol in ("repeated_stratified", "leave_one_specimen_out")
    }
    recommendation = {
        "status": "development validation complete; final test inference not run",
        "selection_basis": (
            "Primary balances repeated-CV challenge score, contested performance, specimen-held-out robustness, "
            "interpretability, and no specimen metadata. Backup maximizes repeated-CV score but is less robust under LOSO."
        ),
        "primary": {
            "model": "logistic_l2",
            "feature_config": "E_23_optical_temporal_no_metadata",
            "features": original + optical_temporal,
            "with_specimen": False,
            "final_fit_params_from_modal_repeated_cv_selection": {
                "model__C": 1.0,
                "select__k": "all",
            },
            "metrics": primary_metrics,
        },
        "backup": {
            "model": "rbf_svm",
            "feature_config": "C_26_no_metadata",
            "features": configs["C_26_no_metadata"]["features"],
            "with_specimen": False,
            "final_fit_params_from_modal_repeated_cv_selection": {
                "model__C": 2.0,
                "model__gamma": "scale",
                "select__k": "all",
            },
            "metrics": backup_metrics,
        },
        "ensemble": {
            "recommended": False,
            "members_evaluated": ["logistic_l2", "extra_trees"],
            "reason": "The fixed soft-vote ensemble did not improve the primary model across both protocols.",
        },
        "new_features_not_in_primary": [name for name in new if name not in optical_temporal],
        "schema_sha256": sha256(SCHEMA_PATH),
        "development_cases": len(data),
        "hidden_test_score": None,
        "test_inference_executed": False,
        "development_cv_is_exploratory": True,
    }
    (RESULTS / "selected_model_config.json").write_text(
        json.dumps(recommendation, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
