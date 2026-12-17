# Final model recommendation — review gate

## Primary

Use L2 multinomial logistic regression with no specimen metadata and 23 physical features:

- all 20 frozen Phase 2 features;
- `ctf_radial_step_score`;
- `fourier_quadrupole_step`;
- `step_vs_dose_trajectory_evidence`.

For a future full-development fit, use the modal repeated-CV selection: `C=1.0`, all 23 features, median imputation and
standardization inside the pipeline. This configuration was selected because it combines a 58.6 aggregated repeated-CV
challenge score with the strongest balanced LOSO result among defensible metadata-free candidates (50.8), retains
interpretability, and avoids material identity.

Primary class recalls are sample/instrument/beam = 0.80/0.40/0.80 in aggregated repeated CV and 0.80/0.30/0.60 in
LOSO. Instrument recognition remains weak and must be stated plainly.

## Backup

Use the metadata-free RBF SVM with all 26 frozen features, `C=2.0`, `gamma=scale`, and all features. It provides the
best aggregated repeated-CV challenge score (60.6), contested macro-F1 (56.3), and 50% repeated-CV instrument recall.
It is not the primary because LOSO challenge score falls to 35.9 and its 90% LOSO instrument recall comes from severe
overcalling of instrument (sample recall 40%, beam recall 20%).

## Ensemble decision

Do not use the evaluated logistic/Extra-Trees soft-vote ensemble. With all 26 no-metadata features it scores 46.3 under
repeated CV and 42.7 under LOSO, below the primary model's balanced result.

## Inference gate

`src/phase3b_contingency/final_inference.py` is ready but requires the explicit
`--confirm-final-inference` flag. It re-extracts Phase 2 and frozen Phase 3A features from the official test NPZ files,
fits the reviewed classifier on development data, verifies the frozen schema checksum, and writes official-format
predictions plus a separate score table.

The script has not been executed. Before doing so, the team should:

1. review `selected_model_config.json`, OOF predictions, and the error analysis;
2. agree that model selection is frozen;
3. confirm the intended primary or backup model;
4. authorize final test feature extraction and prediction in a separate reviewed step.

No hidden-test score exists at this stage.
