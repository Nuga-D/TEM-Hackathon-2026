"""Verify Phase 3B deliverables, frozen inputs, and no-test-prediction safeguards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .workflow import (
    CASE_PATH,
    FEATURE_PATH,
    FIGURES,
    RESULTS,
    ROOT,
    SCHEMA_PATH,
    challenge_metrics,
    load_development_data,
    official_macro_f1,
    sha256,
)


def main() -> None:
    checks: dict[str, object] = {}
    data, schema = load_development_data()
    checks["development_integrity"] = len(data) == 30 and data["case"].nunique() == 30
    checks["schema_feature_count"] = len(schema["numeric_feature_order"]) == 26
    checks["exchange_checksum_matches_frozen_schema"] = (
        sha256(FEATURE_PATH) == schema["frozen_file_sha256"]["results/phase3a2/development_features_phase3a2.csv"]
    )
    frozen_files = {
        relative: sha256(ROOT / relative) == expected
        for relative, expected in schema["frozen_file_sha256"].items()
        if (ROOT / relative).exists()
    }
    checks["frozen_file_checks"] = frozen_files
    checks["all_frozen_files_match"] = all(frozen_files.values())

    required = [
        "dataset_integrity.json",
        "feature_distributions_by_class.csv",
        "feature_correlation_spearman.csv",
        "individual_feature_discrimination.csv",
        "model_comparison.csv",
        "per_class_metrics.csv",
        "confusion_matrices.csv",
        "repeated_cv_variability.csv",
        "feature_ablation.csv",
        "feature_ablation_variability.csv",
        "oof_predictions_fold_level.csv",
        "oof_predictions_aggregated.csv",
        "case_error_analysis.csv",
        "instrument_case_analysis.csv",
        "selected_model_config.json",
        "reproducibility_manifest.json",
        "PHASE3B_CONTINGENCY_REPORT.md",
        "FINAL_MODEL_RECOMMENDATION.md",
    ]
    missing = [name for name in required if not (RESULTS / name).exists()]
    checks["missing_required_outputs"] = missing
    checks["required_outputs_complete"] = not missing

    official_cases = pd.read_csv(CASE_PATH, keep_default_na=False)
    test_cases = set(official_cases.loc[official_cases["split"].eq("test"), "case"])
    prediction_files = [
        RESULTS / "oof_predictions_fold_level.csv",
        RESULTS / "oof_predictions_aggregated.csv",
        RESULTS / "feature_ablation_oof_fold_level.csv",
        RESULTS / "feature_ablation_oof_aggregated.csv",
    ]
    leaked = {}
    for path in prediction_files:
        frame = pd.read_csv(path, keep_default_na=False)
        leaked[path.name] = sorted(set(frame["case"]) & test_cases)
    checks["test_case_ids_in_prediction_tables"] = leaked
    checks["no_test_case_predictions"] = not any(leaked.values())

    fold = pd.read_csv(RESULTS / "oof_predictions_fold_level.csv", keep_default_na=False)
    base_models = fold.loc[~fold["model"].str.startswith("ensemble")]
    repeated_counts = base_models.loc[base_models["protocol"].eq("repeated_stratified")].groupby(
        ["model", "feature_config", "case"]
    ).size()
    logo_counts = base_models.loc[base_models["protocol"].eq("leave_one_specimen_out")].groupby(
        ["model", "feature_config", "case"]
    ).size()
    checks["repeated_oof_count_is_five"] = bool(repeated_counts.eq(5).all())
    checks["loso_oof_count_is_one"] = bool(logo_counts.eq(1).all())

    sample = data["origin"].to_numpy()
    checks["official_macro_f1_perfect_is_100"] = official_macro_f1(sample, sample) == 100.0
    metrics = challenge_metrics(data["origin"], data["origin"], data["specimen"])
    checks["challenge_score_perfect_is_100"] = metrics["challenge_style_score"] == 100.0

    figure_stems = [
        "new_feature_distributions",
        "model_performance_comparison",
        "selected_model_confusion_matrices",
        "feature_ablation_performance",
        "feature_correlation_heatmap",
    ]
    absent_figures = [
        f"{stem}.{suffix}"
        for stem in figure_stems
        for suffix in ("png", "svg", "pdf")
        if not (FIGURES / f"{stem}.{suffix}").exists()
    ]
    checks["missing_figure_exports"] = absent_figures
    checks["figure_exports_complete"] = not absent_figures

    selected = json.loads((RESULTS / "selected_model_config.json").read_text(encoding="utf-8"))
    checks["selected_schema_checksum_matches"] = selected["schema_sha256"] == sha256(SCHEMA_PATH)
    checks["selected_model_has_no_hidden_score"] = selected["hidden_test_score"] is None
    checks["selected_model_says_inference_not_run"] = selected["test_inference_executed"] is False
    checks["final_inference_script_exists"] = (ROOT / "src" / "phase3b_contingency" / "final_inference.py").exists()

    boolean_checks = [value for value in checks.values() if isinstance(value, bool)]
    checks["passed"] = bool(all(boolean_checks))
    (RESULTS / "verification.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    if not checks["passed"]:
        raise SystemExit(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
