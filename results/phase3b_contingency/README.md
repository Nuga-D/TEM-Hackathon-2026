# Phase 3B contingency analysis

This directory contains development-only statistical analysis, nested classical-ML validation, feature ablation,
error analysis, publication figures, and a reviewed model recommendation. The frozen Phase 3A physics pipeline was
not modified. No hidden labels were accessed and no official test predictions were generated.

## Reproduce

From the repository root in the pinned project environment:

```powershell
.\.venv\Scripts\python.exe -m src.phase3b_contingency.workflow
.\.venv\Scripts\python.exe -m src.phase3b_contingency.select_models
.\.venv\Scripts\python.exe -m src.phase3b_contingency.visualize
.\.venv\Scripts\python.exe -m src.phase3b_contingency.verify
```

The full evaluation uses fixed seed `20261217`, five repeats of five-fold stratified CV, leave-one-specimen-out CV,
and nested training-fold hyperparameter selection. The recorded run took approximately ten minutes on the documented
environment.

`final_inference.py` is prepared but guarded. Do not run it until the team reviews the model selection and explicitly
authorizes final inference.

## Key files

- `PHASE3B_CONTINGENCY_REPORT.md`: methods, results, limitations, and error analysis.
- `FINAL_MODEL_RECOMMENDATION.md`: primary/backup decision and inference gate.
- `selected_model_config.json`: machine-readable reviewed configuration.
- `model_comparison.csv`, `per_class_metrics.csv`, `confusion_matrices.csv`: aggregate validation metrics.
- `oof_predictions_fold_level.csv`, `oof_predictions_aggregated.csv`: auditable predictions.
- `feature_ablation*.csv`: contribution of frozen Phase 3A feature groups and individual features.
- `case_error_analysis.csv`, `model_disagreement.csv`, `instrument_case_analysis.csv`: case-level analysis.
- `dataset_integrity.json`, `outer_splits.json`, `reproducibility_manifest.json`, `verification.json`: provenance.
- `figures/`: PNG, SVG, and PDF exports.
