"""Final inference entry point for use only after explicit team authorization.

The script extracts all selected features from each official test NPZ using the
frozen Phase 2 and Phase 3A implementations, fits the selected classifier on the
30 labeled development cases, and writes official-format predictions. It is
deliberately guarded and was not executed during Phase 3B contingency analysis.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase2.features import MODEL_FEATURES, extract_case
from src.phase3a2.physics_features import extract_phase3a_features

from .workflow import (
    CASE_PATH,
    ORIGINS,
    RESULTS,
    ROOT,
    SCHEMA_PATH,
    aligned_scores,
    build_estimator,
    load_development_data,
    sha256,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination official-format predictions.csv")
    parser.add_argument("--model", choices=("primary", "backup"), default="primary")
    parser.add_argument(
        "--confirm-final-inference",
        action="store_true",
        help="Required acknowledgement that model selection is complete and test inference is authorized.",
    )
    return parser.parse_args()


def extract_test_matrix(feature_names: list[str]) -> pd.DataFrame:
    with CASE_PATH.open(encoding="utf-8") as handle:
        cases = [row for row in csv.DictReader(handle) if row["split"] == "test"]
    rows = []
    data_dir = CASE_PATH.parent
    for index, case in enumerate(cases, start=1):
        phase2, _ = extract_case(case, label=None)
        loaded = np.load(data_dir / case["file"])
        phase3, _ = extract_phase3a_features(
            frames=loaded["frames"].astype(float),
            stage_nm=loaded["stage_nm"].astype(float),
            pixel_a=float(case["pixel_A"]),
            frame_interval_s=float(case["frame_interval_s"]),
            dose_rate_e_per_a2_per_s=float(case["dose_e_per_A2_per_s"]),
        )
        combined = {**phase2, **phase3}
        rows.append({"case": case["case"], **{name: combined[name] for name in feature_names}})
        print(f"Extracted {index:02d}/{len(cases)} {case['case']}", flush=True)
    frame = pd.DataFrame(rows).sort_values("case").reset_index(drop=True)
    if len(frame) != 60 or frame["case"].duplicated().any():
        raise RuntimeError("Expected exactly 60 unique official test cases")
    if not np.isfinite(frame[feature_names].to_numpy(dtype=float)).all():
        raise RuntimeError("Non-finite test feature value")
    return frame


def main() -> None:
    args = parse_args()
    if not args.confirm_final_inference:
        raise SystemExit(
            "Refusing to run test inference without --confirm-final-inference. "
            "Obtain team review and authorization first."
        )
    recommendation = json.loads((RESULTS / "selected_model_config.json").read_text(encoding="utf-8"))
    if sha256(SCHEMA_PATH) != recommendation["schema_sha256"]:
        raise RuntimeError("Frozen schema checksum differs from the reviewed model configuration")
    selected = recommendation[args.model]
    feature_names = list(selected["features"])
    if not set(MODEL_FEATURES).issuperset(set(feature_names[: len(MODEL_FEATURES)])):
        raise RuntimeError("Selected Phase 2 feature interface is inconsistent")

    development, _ = load_development_data()
    estimator, _ = build_estimator(selected["model"], feature_names, selected["with_specimen"])
    estimator.set_params(**selected["final_fit_params_from_modal_repeated_cv_selection"])
    estimator.fit(development[feature_names], development["origin"].to_numpy())

    test = extract_test_matrix(feature_names)
    probabilities = aligned_scores(estimator, test[feature_names])
    prediction = ORIGINS[np.argmax(probabilities, axis=1)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"case": test["case"], "origin": prediction}).to_csv(args.output, index=False)
    probability_output = args.output.with_name(f"{args.output.stem}_probabilities.csv")
    pd.DataFrame(
        {
            "case": test["case"],
            **{f"score_{label}": probabilities[:, i] for i, label in enumerate(ORIGINS)},
        }
    ).to_csv(probability_output, index=False)
    manifest = {
        "model": args.model,
        "selected_model_config": str(RESULTS / "selected_model_config.json"),
        "schema_sha256": sha256(SCHEMA_PATH),
        "case_count": len(test),
        "predictions": str(args.output),
        "scores": str(probability_output),
        "note": "SVM scores are softmax-transformed decision values, not calibrated probabilities.",
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
