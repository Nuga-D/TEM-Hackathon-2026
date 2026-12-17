"""Regenerate only the predeclared Phase 3B feature-ablation outputs."""

from .workflow import RESULTS, load_development_data, make_outer_splits, run_ablation


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    data, schema = load_development_data()
    splits = make_outer_splits(data)
    summary, folds, aggregate, selections, variability = run_ablation(data, schema, splits)
    summary.to_csv(RESULTS / "feature_ablation.csv", index=False)
    folds.to_csv(RESULTS / "feature_ablation_oof_fold_level.csv", index=False)
    aggregate.to_csv(RESULTS / "feature_ablation_oof_aggregated.csv", index=False)
    selections.to_csv(RESULTS / "feature_ablation_hyperparameter_selections.csv", index=False)
    variability.to_csv(RESULTS / "feature_ablation_variability.csv", index=False)


if __name__ == "__main__":
    main()
