"""Fold-contained classical ML evaluation for the frozen Phase 3A feature table.

This module never reads hidden labels and never extracts or predicts official test cases.
All model selection, imputation, scaling, encoding, and optional feature selection are
performed inside each training fold.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import kruskal, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    LeaveOneGroupOut,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase3b_contingency"
FIGURES = RESULTS / "figures"
SCHEMA_PATH = ROOT / "results" / "phase3a3" / "frozen_feature_schema.json"
FEATURE_PATH = ROOT / "results" / "phase3a2" / "development_features_phase3a2.csv"
LABEL_PATH = ROOT / "official" / "challenges" / "05-sample-instrument-beam" / "data" / "dev_labels.csv"
CASE_PATH = ROOT / "official" / "challenges" / "05-sample-instrument-beam" / "data" / "cases.csv"
PHASE2_OOF_PATH = ROOT / "results" / "phase2" / "oof_predictions.csv"

ORIGINS = np.array(["sample", "instrument", "beam"], dtype=object)
CONTESTED = {"gr", "bio"}
RANDOM_STATE = 20261217
N_SPLITS = 5
N_REPEATS = 5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_development_data() -> tuple[pd.DataFrame, dict[str, Any]]:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    features = pd.read_csv(FEATURE_PATH, keep_default_na=False)
    labels = pd.read_csv(LABEL_PATH, keep_default_na=False)
    cases = pd.read_csv(CASE_PATH, keep_default_na=False)
    cases = cases.loc[cases["split"].eq("dev"), ["case", "specimen"]]

    if features["case"].duplicated().any() or labels["case"].duplicated().any():
        raise ValueError("Duplicate case identifier in frozen features or development labels")
    if set(features["case"]) != set(labels["case"]) or set(features["case"]) != set(cases["case"]):
        raise ValueError("Case-ID mismatch among frozen features, official labels, and development metadata")
    if len(features) != 30:
        raise ValueError(f"Expected 30 development rows, found {len(features)}")
    if "origin" in features.columns or any(c.startswith("prediction") for c in features.columns):
        raise ValueError("Frozen feature exchange unexpectedly contains a label or prediction")
    if not features["phase3a_valid"].astype(bool).all():
        raise ValueError("At least one Phase 3A feature row is invalid")

    numeric = list(schema["numeric_feature_order"])
    if len(numeric) != 26 or len(set(numeric)) != 26:
        raise ValueError("Frozen schema must define 26 unique numeric features")
    missing = [name for name in numeric if name not in features.columns]
    if missing:
        raise ValueError(f"Frozen feature columns are missing: {missing}")
    matrix = features[numeric].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise ValueError("Frozen numeric feature matrix contains non-finite values")

    merged = features.merge(labels, on="case", how="inner", validate="one_to_one")
    merged = merged.drop(columns=["specimen"]).merge(cases, on="case", how="inner", validate="one_to_one")
    if set(merged["origin"]) != set(ORIGINS):
        raise ValueError("Unexpected development class label")
    counts = merged["origin"].value_counts().to_dict()
    if any(counts.get(label, 0) != 10 for label in ORIGINS):
        raise ValueError(f"Expected balanced 10/10/10 labels, found {counts}")
    merged = merged.sort_values("case").reset_index(drop=True)
    return merged, schema


def official_macro_f1(y_true: Iterable[str], y_pred: Iterable[str]) -> float:
    pairs = list(zip(y_true, y_pred))
    values = []
    for origin in ORIGINS:
        tp = sum(t == origin and p == origin for t, p in pairs)
        fp = sum(t != origin and p == origin for t, p in pairs)
        fn = sum(t == origin and p != origin for t, p in pairs)
        values.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return 100.0 * float(np.mean(values))


def challenge_metrics(y_true: Iterable[str], y_pred: Iterable[str], specimen: Iterable[str]) -> dict[str, Any]:
    truth = np.asarray(list(y_true), dtype=object)
    pred = np.asarray(list(y_pred), dtype=object)
    specimen_values = np.asarray(list(specimen), dtype=object)
    contested = np.isin(specimen_values, list(CONTESTED))
    all_score = official_macro_f1(truth, pred)
    contested_score = official_macro_f1(truth[contested], pred[contested])
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, pred, labels=ORIGINS, zero_division=0
    )
    return {
        "accuracy_percent": 100.0 * accuracy_score(truth, pred),
        "macro_f1_percent": all_score,
        "contested_macro_f1_percent": contested_score,
        "challenge_style_score": (all_score + contested_score) / 2.0,
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(ORIGINS)
        },
        "confusion_matrix": confusion_matrix(truth, pred, labels=ORIGINS).tolist(),
    }


def run_descriptive_analysis(data: pd.DataFrame, features: list[str]) -> None:
    distribution_rows: list[dict[str, Any]] = []
    for origin in ORIGINS:
        block = data.loc[data["origin"].eq(origin)]
        for feature in features:
            values = block[feature].astype(float)
            distribution_rows.append(
                {
                    "origin": origin,
                    "feature": feature,
                    "n": len(values),
                    "mean": values.mean(),
                    "std": values.std(ddof=1),
                    "q1": values.quantile(0.25),
                    "median": values.median(),
                    "q3": values.quantile(0.75),
                }
            )
    pd.DataFrame(distribution_rows).to_csv(RESULTS / "feature_distributions_by_class.csv", index=False)

    specimen_summary = (
        data.groupby("specimen", observed=True)[features]
        .agg(["median", "mean", "std"])
        .stack(level=0, future_stack=True)
        .reset_index()
        .rename(columns={"level_1": "feature"})
    )
    specimen_summary.to_csv(RESULTS / "feature_distributions_by_specimen.csv", index=False)

    correlation = data[features].corr(method="spearman")
    correlation.to_csv(RESULTS / "feature_correlation_spearman.csv")
    redundancy = []
    for i, left in enumerate(features):
        for right in features[i + 1 :]:
            rho = correlation.loc[left, right]
            if abs(rho) >= 0.80:
                redundancy.append({"feature_a": left, "feature_b": right, "spearman_rho": rho})
    pd.DataFrame(redundancy, columns=["feature_a", "feature_b", "spearman_rho"]).sort_values(
        "spearman_rho", key=lambda x: x.abs(), ascending=False
    ).to_csv(RESULTS / "feature_redundancy_pairs.csv", index=False)

    discrimination = []
    for feature in features:
        values = data[feature].to_numpy(dtype=float)
        groups = [data.loc[data["origin"].eq(label), feature].to_numpy(dtype=float) for label in ORIGINS]
        statistic, pvalue = kruskal(*groups)
        row: dict[str, Any] = {
            "feature": feature,
            "kruskal_h": statistic,
            "kruskal_p_unadjusted_descriptive": pvalue,
        }
        for label in ORIGINS:
            target = data["origin"].eq(label).astype(int).to_numpy()
            auc = roc_auc_score(target, values)
            row[f"auc_{label}_signed"] = auc
            row[f"auc_{label}_discrimination"] = max(auc, 1.0 - auc)
        row["mean_one_vs_rest_discrimination"] = np.mean(
            [row[f"auc_{label}_discrimination"] for label in ORIGINS]
        )
        discrimination.append(row)
    pd.DataFrame(discrimination).sort_values(
        "mean_one_vs_rest_discrimination", ascending=False
    ).to_csv(RESULTS / "individual_feature_discrimination.csv", index=False)

    outliers = []
    for feature in features:
        values = data[feature].to_numpy(dtype=float)
        median = np.median(values)
        mad = np.median(np.abs(values - median))
        if mad <= np.finfo(float).eps:
            continue
        robust_z = 0.67448975 * (values - median) / mad
        for index in np.flatnonzero(np.abs(robust_z) > 3.5):
            outliers.append(
                {
                    "case": data.loc[index, "case"],
                    "origin": data.loc[index, "origin"],
                    "specimen": data.loc[index, "specimen"],
                    "feature": feature,
                    "value": values[index],
                    "robust_z": robust_z[index],
                }
            )
    pd.DataFrame(
        outliers, columns=["case", "origin", "specimen", "feature", "value", "robust_z"]
    ).sort_values("robust_z", key=lambda x: x.abs(), ascending=False).to_csv(
        RESULTS / "potential_outliers.csv", index=False
    )


def feature_configurations(schema: dict[str, Any]) -> dict[str, dict[str, Any]]:
    all_features = list(schema["numeric_feature_order"])
    original = [item["name"] for item in schema["original_phase2_numeric_features"]]
    return {
        "A_20_no_metadata": {"features": original, "with_specimen": False},
        "B_20_with_metadata": {"features": original, "with_specimen": True},
        "C_26_no_metadata": {"features": all_features, "with_specimen": False},
        "D_26_with_metadata": {"features": all_features, "with_specimen": True},
    }


def build_estimator(model_name: str, feature_names: list[str], with_specimen: bool) -> tuple[Pipeline, dict[str, list[Any]]]:
    if model_name == "shrinkage_lda":
        model = LinearDiscriminantAnalysis(solver="lsqr")
        grid = {"select__k": [12, "all"], "model__shrinkage": ["auto", 0.2, 0.5]}
    elif model_name == "logistic_l2":
        model = LogisticRegression(
            penalty="l2", solver="lbfgs", max_iter=4000, class_weight="balanced", random_state=RANDOM_STATE
        )
        grid = {"select__k": [12, "all"], "model__C": [0.1, 1.0, 10.0]}
    elif model_name == "linear_svm":
        model = SVC(kernel="linear", probability=False, class_weight="balanced", random_state=RANDOM_STATE)
        grid = {"select__k": [12, "all"], "model__C": [0.1, 1.0, 10.0]}
    elif model_name == "rbf_svm":
        model = SVC(kernel="rbf", probability=False, class_weight="balanced", random_state=RANDOM_STATE)
        grid = {"select__k": ["all"], "model__C": [0.5, 2.0, 8.0], "model__gamma": ["scale", 0.05]}
    elif model_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=80, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        )
        grid = {
            "select__k": ["all"],
            "model__max_depth": [2, 4, None],
            "model__min_samples_leaf": [1, 2],
        }
    elif model_name == "extra_trees":
        model = ExtraTreesClassifier(
            n_estimators=80, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        )
        grid = {
            "select__k": ["all"],
            "model__max_depth": [2, 4, None],
            "model__min_samples_leaf": [1, 2],
        }
    else:
        raise ValueError(f"Unknown model: {model_name}")

    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    if with_specimen:
        preprocess = ColumnTransformer(
            [
                ("numeric", numeric, feature_names),
                ("specimen", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["specimen"]),
            ],
            remainder="drop",
        )
        selector_k = grid["select__k"]
    else:
        preprocess = ColumnTransformer([("numeric", numeric, feature_names)], remainder="drop")
        selector_k = [min(k, len(feature_names)) if isinstance(k, int) else k for k in grid["select__k"]]
    grid["select__k"] = list(dict.fromkeys(selector_k))
    pipeline = Pipeline(
        [
            ("preprocess", preprocess),
            ("select", SelectKBest(score_func=f_classif, k="all")),
            ("model", model),
        ]
    )
    return pipeline, grid


def aligned_scores(estimator: Pipeline, X: pd.DataFrame) -> np.ndarray:
    model = estimator.named_steps["model"]
    if hasattr(estimator, "predict_proba"):
        raw = estimator.predict_proba(X)
    else:
        decision = np.asarray(estimator.decision_function(X), dtype=float)
        if decision.ndim == 1:
            decision = np.column_stack([-decision, decision])
        decision -= decision.max(axis=1, keepdims=True)
        exp = np.exp(decision)
        raw = exp / exp.sum(axis=1, keepdims=True)
    aligned = np.zeros((len(X), len(ORIGINS)), dtype=float)
    for source, label in enumerate(model.classes_):
        aligned[:, np.where(ORIGINS == label)[0][0]] = raw[:, source]
    return aligned


def make_outer_splits(data: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    y = data["origin"].to_numpy()
    groups = data["specimen"].to_numpy()
    repeated = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE
    )
    repeated_records = []
    for fold, (train, valid) in enumerate(repeated.split(data, y)):
        repeated_records.append(
            {
                "fold": fold,
                "repeat": fold // N_SPLITS,
                "fold_in_repeat": fold % N_SPLITS,
                "train": train,
                "valid": valid,
            }
        )
    logo_records = []
    for fold, (train, valid) in enumerate(LeaveOneGroupOut().split(data, y, groups)):
        logo_records.append(
            {
                "fold": fold,
                "repeat": 0,
                "fold_in_repeat": fold,
                "held_out_specimen": str(groups[valid][0]),
                "train": train,
                "valid": valid,
            }
        )
    serializable = {}
    for name, records in {"repeated_stratified": repeated_records, "leave_one_specimen_out": logo_records}.items():
        serializable[name] = [
            {
                **{k: v for k, v in record.items() if k not in {"train", "valid"}},
                "train_cases": data.loc[record["train"], "case"].tolist(),
                "valid_cases": data.loc[record["valid"], "case"].tolist(),
            }
            for record in records
        ]
    (RESULTS / "outer_splits.json").write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return {"repeated_stratified": repeated_records, "leave_one_specimen_out": logo_records}


def evaluate_one(
    data: pd.DataFrame,
    model_name: str,
    config_name: str,
    config: dict[str, Any],
    protocol: str,
    split_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    features = config["features"]
    columns = features + (["specimen"] if config["with_specimen"] else [])
    X = data[columns]
    y = data["origin"].to_numpy()
    groups = data["specimen"].to_numpy()
    estimator, grid = build_estimator(model_name, features, config["with_specimen"])
    prediction_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    for record in split_records:
        fold = int(record["fold"])
        train = record["train"]
        valid = record["valid"]
        if protocol == "repeated_stratified":
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE + fold)
            fit_groups = None
        else:
            train_groups = groups[train]
            inner = GroupKFold(n_splits=min(4, len(np.unique(train_groups))))
            fit_groups = train_groups
        search = GridSearchCV(
            estimator,
            grid,
            scoring="f1_macro",
            cv=inner,
            refit=True,
            n_jobs=1,
            error_score="raise",
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Features .* are constant")
            warnings.filterwarnings("ignore", message="invalid value encountered")
            if fit_groups is None:
                search.fit(X.iloc[train], y[train])
            else:
                search.fit(X.iloc[train], y[train], groups=fit_groups)
        scores = aligned_scores(search.best_estimator_, X.iloc[valid])
        predictions = ORIGINS[np.argmax(scores, axis=1)]
        for local_index, row_index in enumerate(valid):
            prediction_rows.append(
                {
                    "case": data.loc[row_index, "case"],
                    "origin": data.loc[row_index, "origin"],
                    "specimen": data.loc[row_index, "specimen"],
                    "model": model_name,
                    "feature_config": config_name,
                    "protocol": protocol,
                    "outer_fold": fold,
                    "repeat": int(record["repeat"]),
                    "held_out_specimen": record.get("held_out_specimen", ""),
                    "prediction": predictions[local_index],
                    "confidence": float(scores[local_index].max()),
                    **{f"p_{label}": float(scores[local_index, i]) for i, label in enumerate(ORIGINS)},
                }
            )
        selection_rows.append(
            {
                "model": model_name,
                "feature_config": config_name,
                "protocol": protocol,
                "outer_fold": fold,
                "repeat": int(record["repeat"]),
                "held_out_specimen": record.get("held_out_specimen", ""),
                "inner_macro_f1": float(search.best_score_),
                "best_params": json.dumps(search.best_params_, sort_keys=True),
            }
        )
    return prediction_rows, selection_rows


def aggregate_predictions(fold_predictions: pd.DataFrame) -> pd.DataFrame:
    keys = ["case", "origin", "specimen", "model", "feature_config", "protocol"]
    probability_columns = [f"p_{label}" for label in ORIGINS]
    aggregate = fold_predictions.groupby(keys, as_index=False)[probability_columns].mean()
    probability = aggregate[probability_columns].to_numpy()
    aggregate["prediction"] = ORIGINS[np.argmax(probability, axis=1)]
    aggregate["confidence"] = probability.max(axis=1)
    return aggregate


def add_ensemble_predictions(fold_predictions: pd.DataFrame) -> pd.DataFrame:
    members = ["logistic_l2", "extra_trees"]
    selected = fold_predictions.loc[fold_predictions["model"].isin(members)].copy()
    keys = [
        "case", "origin", "specimen", "feature_config", "protocol", "outer_fold", "repeat", "held_out_specimen"
    ]
    probabilities = [f"p_{label}" for label in ORIGINS]
    counts = selected.groupby(keys)["model"].nunique()
    valid_keys = counts[counts.eq(len(members))].index
    indexed = selected.set_index(keys)
    selected = indexed.loc[indexed.index.isin(valid_keys)].reset_index()
    ensemble = selected.groupby(keys, as_index=False)[probabilities].mean()
    scores = ensemble[probabilities].to_numpy()
    ensemble["model"] = "ensemble_logistic_extra_trees"
    ensemble["prediction"] = ORIGINS[np.argmax(scores, axis=1)]
    ensemble["confidence"] = scores.max(axis=1)
    return ensemble[fold_predictions.columns]


def metric_tables(aggregated: pd.DataFrame, fold_predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summaries = []
    per_class = []
    confusions = []
    group_keys = ["model", "feature_config", "protocol"]
    for keys, block in aggregated.groupby(group_keys, sort=True):
        model, config, protocol = keys
        metrics = challenge_metrics(block["origin"], block["prediction"], block["specimen"])
        summaries.append({"model": model, "feature_config": config, "protocol": protocol, **{
            key: value for key, value in metrics.items() if key not in {"per_class", "confusion_matrix"}
        }})
        for label in ORIGINS:
            per_class.append(
                {"model": model, "feature_config": config, "protocol": protocol, "class": label, **metrics["per_class"][label]}
            )
        for i, truth in enumerate(ORIGINS):
            for j, prediction in enumerate(ORIGINS):
                confusions.append(
                    {
                        "model": model,
                        "feature_config": config,
                        "protocol": protocol,
                        "true_origin": truth,
                        "predicted_origin": prediction,
                        "count": metrics["confusion_matrix"][i][j],
                    }
                )

    repeat_rows = []
    repeated = fold_predictions.loc[fold_predictions["protocol"].eq("repeated_stratified")]
    for keys, block in repeated.groupby(["model", "feature_config", "repeat"], sort=True):
        model, config, repeat = keys
        metrics = challenge_metrics(block["origin"], block["prediction"], block["specimen"])
        repeat_rows.append(
            {
                "model": model,
                "feature_config": config,
                "repeat": repeat,
                "accuracy_percent": metrics["accuracy_percent"],
                "macro_f1_percent": metrics["macro_f1_percent"],
                "contested_macro_f1_percent": metrics["contested_macro_f1_percent"],
                "challenge_style_score": metrics["challenge_style_score"],
                "instrument_recall": metrics["per_class"]["instrument"]["recall"],
            }
        )
    return pd.DataFrame(summaries), pd.DataFrame(per_class), pd.DataFrame(confusions), pd.DataFrame(repeat_rows)


def run_ablation(
    data: pd.DataFrame,
    schema: dict[str, Any],
    split_records: dict[str, list[dict[str, Any]]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    original = [item["name"] for item in schema["original_phase2_numeric_features"]]
    new = [item["name"] for item in schema["retained_phase3a_numeric_features"]]
    groups = {
        "baseline_20": [],
        "optical_temporal": ["ctf_radial_step_score", "fourier_quadrupole_step", "step_vs_dose_trajectory_evidence"],
        "motion": ["unlogged_drift_velocity_evidence"],
        "detector_gain": ["detector_coordinate_log_likelihood_ratio", "robust_global_gain_step"],
        "all_six": new,
        **{f"only_{feature}": [feature] for feature in new},
    }
    rows = []
    all_fold_predictions: list[dict[str, Any]] = []
    all_selections: list[dict[str, Any]] = []
    variability_rows: list[dict[str, Any]] = []
    for name, additions in groups.items():
        config = {"features": original + additions, "with_specimen": False}
        for protocol in ("repeated_stratified", "leave_one_specimen_out"):
            predictions, selections = evaluate_one(
                data,
                "logistic_l2",
                name,
                config,
                protocol,
                split_records[protocol],
            )
            prediction_frame = pd.DataFrame(predictions)
            all_fold_predictions.extend(predictions)
            all_selections.extend(selections)
            frame = aggregate_predictions(prediction_frame)
            metrics = challenge_metrics(frame["origin"], frame["prediction"], frame["specimen"])
            rows.append(
                {
                    "ablation": name,
                    "added_features": ";".join(additions),
                    "protocol": protocol,
                    "accuracy_percent": metrics["accuracy_percent"],
                    "macro_f1_percent": metrics["macro_f1_percent"],
                    "contested_macro_f1_percent": metrics["contested_macro_f1_percent"],
                    "challenge_style_score": metrics["challenge_style_score"],
                    "instrument_recall": metrics["per_class"]["instrument"]["recall"],
                }
            )
            if protocol == "repeated_stratified":
                for repeat, repeat_block in prediction_frame.groupby("repeat"):
                    repeat_metrics = challenge_metrics(
                        repeat_block["origin"], repeat_block["prediction"], repeat_block["specimen"]
                    )
                    variability_rows.append(
                        {
                            "ablation": name,
                            "repeat": repeat,
                            "accuracy_percent": repeat_metrics["accuracy_percent"],
                            "macro_f1_percent": repeat_metrics["macro_f1_percent"],
                            "contested_macro_f1_percent": repeat_metrics["contested_macro_f1_percent"],
                            "challenge_style_score": repeat_metrics["challenge_style_score"],
                            "instrument_recall": repeat_metrics["per_class"]["instrument"]["recall"],
                        }
                    )
    fold_frame = pd.DataFrame(all_fold_predictions)
    return (
        pd.DataFrame(rows),
        fold_frame,
        aggregate_predictions(fold_frame),
        pd.DataFrame(all_selections),
        pd.DataFrame(variability_rows),
    )


def error_analysis(aggregated: pd.DataFrame, data: pd.DataFrame, schema: dict[str, Any]) -> None:
    repeated = aggregated.loc[aggregated["protocol"].eq("repeated_stratified")].copy()
    repeated["correct"] = repeated["origin"].eq(repeated["prediction"])
    case_summary = (
        repeated.groupby(["case", "origin", "specimen"], as_index=False)
        .agg(
            model_configurations=("correct", "size"),
            correct_fraction=("correct", "mean"),
            mean_confidence=("confidence", "mean"),
            min_confidence=("confidence", "min"),
            distinct_predictions=("prediction", "nunique"),
        )
        .sort_values(["correct_fraction", "mean_confidence"])
    )
    case_summary.to_csv(RESULTS / "case_error_analysis.csv", index=False)

    disagreement = (
        repeated.groupby(["case", "origin", "specimen"], as_index=False)
        .agg(
            models_predicting_sample=("prediction", lambda x: int(np.sum(np.asarray(x) == "sample"))),
            models_predicting_instrument=("prediction", lambda x: int(np.sum(np.asarray(x) == "instrument"))),
            models_predicting_beam=("prediction", lambda x: int(np.sum(np.asarray(x) == "beam"))),
            prediction_disagreement=("prediction", "nunique"),
            confidence_mean=("confidence", "mean"),
        )
        .sort_values(["prediction_disagreement", "confidence_mean"], ascending=[False, True])
    )
    disagreement.to_csv(RESULTS / "model_disagreement.csv", index=False)

    phase2 = pd.read_csv(PHASE2_OOF_PATH, keep_default_na=False)
    phase2 = phase2.loc[
        phase2["model"].eq("lda_with_specimen")
        & phase2["protocol"].eq("repeated_stratified"),
        ["case", "prediction"],
    ].rename(columns={"prediction": "phase2_prediction"})
    new_features = [item["name"] for item in schema["retained_phase3a_numeric_features"]]
    instrument = data.loc[data["origin"].eq("instrument"), ["case", "specimen", *new_features]].merge(
        phase2, on="case", how="left", validate="one_to_one"
    )
    primary_view = repeated.loc[repeated["feature_config"].eq("C_26_no_metadata")].copy()
    instrument_predictions = primary_view.loc[primary_view["origin"].eq("instrument")].pivot(
        index="case", columns="model", values="prediction"
    ).add_prefix("prediction_").reset_index()
    instrument.merge(instrument_predictions, on="case", how="left").to_csv(
        RESULTS / "instrument_case_analysis.csv", index=False
    )


def most_common_params(selections: pd.DataFrame, model: str, config: str, protocol: str) -> dict[str, Any]:
    values = selections.loc[
        selections["model"].eq(model)
        & selections["feature_config"].eq(config)
        & selections["protocol"].eq(protocol),
        "best_params",
    ]
    if values.empty:
        raise ValueError("No nested selections available for final configuration")
    return json.loads(Counter(values).most_common(1)[0][0])


def run() -> None:
    start = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    data, schema = load_development_data()
    features = list(schema["numeric_feature_order"])
    configs = feature_configurations(schema)
    (RESULTS / "feature_configurations.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")

    integrity = {
        "rows": len(data),
        "unique_cases": int(data["case"].nunique()),
        "class_counts": data["origin"].value_counts().sort_index().to_dict(),
        "specimen_counts": data["specimen"].value_counts().sort_index().to_dict(),
        "numeric_feature_count": len(features),
        "finite_numeric_values": bool(np.isfinite(data[features].to_numpy(dtype=float)).all()),
        "feature_exchange_sha256": sha256(FEATURE_PATH),
        "schema_sha256": sha256(SCHEMA_PATH),
        "label_sha256": sha256(LABEL_PATH),
        "hidden_test_labels_accessed": False,
    }
    (RESULTS / "dataset_integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    run_descriptive_analysis(data, features)
    split_records = make_outer_splits(data)

    models = ["shrinkage_lda", "logistic_l2", "linear_svm", "rbf_svm", "random_forest", "extra_trees"]
    all_predictions: list[dict[str, Any]] = []
    all_selections: list[dict[str, Any]] = []
    for config_name, config in configs.items():
        for model_name in models:
            for protocol in ("repeated_stratified", "leave_one_specimen_out"):
                print(f"Evaluating {model_name} / {config_name} / {protocol}", flush=True)
                predictions, selections = evaluate_one(
                    data, model_name, config_name, config, protocol, split_records[protocol]
                )
                all_predictions.extend(predictions)
                all_selections.extend(selections)

    fold_predictions = pd.DataFrame(all_predictions)
    ensemble = add_ensemble_predictions(fold_predictions)
    fold_predictions = pd.concat([fold_predictions, ensemble], ignore_index=True)
    fold_predictions.to_csv(RESULTS / "oof_predictions_fold_level.csv", index=False)
    aggregated = aggregate_predictions(fold_predictions)
    aggregated.to_csv(RESULTS / "oof_predictions_aggregated.csv", index=False)
    selections = pd.DataFrame(all_selections)
    selections.to_csv(RESULTS / "nested_hyperparameter_selections.csv", index=False)

    summary, per_class, confusions, variability = metric_tables(aggregated, fold_predictions)
    summary.to_csv(RESULTS / "model_comparison.csv", index=False)
    per_class.to_csv(RESULTS / "per_class_metrics.csv", index=False)
    confusions.to_csv(RESULTS / "confusion_matrices.csv", index=False)
    variability.to_csv(RESULTS / "repeated_cv_variability.csv", index=False)

    print("Running predeclared logistic feature ablations", flush=True)
    ablation, ablation_folds, ablation_aggregated, ablation_selections, ablation_variability = run_ablation(
        data, schema, split_records
    )
    ablation.to_csv(RESULTS / "feature_ablation.csv", index=False)
    ablation_folds.to_csv(RESULTS / "feature_ablation_oof_fold_level.csv", index=False)
    ablation_aggregated.to_csv(RESULTS / "feature_ablation_oof_aggregated.csv", index=False)
    ablation_selections.to_csv(RESULTS / "feature_ablation_hyperparameter_selections.csv", index=False)
    ablation_variability.to_csv(RESULTS / "feature_ablation_variability.csv", index=False)
    error_analysis(aggregated, data, schema)

    manifest = {
        "random_state": RANDOM_STATE,
        "repeated_stratified": {"n_splits": N_SPLITS, "n_repeats": N_REPEATS},
        "leave_one_specimen_out_groups": sorted(data["specimen"].unique().tolist()),
        "inner_cv": "3-fold stratified for repeated CV; up to 4-fold GroupKFold for LOSO",
        "models": models,
        "ensemble": ["logistic_l2", "extra_trees"],
        "feature_configs": configs,
        "official_score": "mean of all-case and contested(gr,bio) 3-class macro-F1, multiplied by 100",
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "elapsed_seconds": time.time() - start,
        "test_inference_executed": False,
        "development_cv_is_exploratory": True,
    }
    (RESULTS / "reproducibility_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Phase 3B evaluation complete in {(time.time() - start) / 60:.1f} minutes", flush=True)


if __name__ == "__main__":
    run()
