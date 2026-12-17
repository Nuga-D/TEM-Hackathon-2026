# Phase 3B contingency analysis and machine learning

## Executive finding

A metadata-free L2 multinomial logistic model using the original 20 features plus the three predeclared
optical/temporal Phase 3A measurements is the recommended primary model. Aggregated repeated-stratified out-of-fold
(OOF) predictions reach 66.7% accuracy, 65.3 macro-F1, 51.8 contested macro-F1, and a 58.6 challenge-style score.
Leave-one-specimen-out (LOSO) validation reaches 56.7% accuracy, 54.7 macro-F1, 46.8 contested macro-F1, and a 50.8
challenge score. Instrument recall is 40% and 30%, respectively. This is a modest improvement over Phase 2 instrument
recall under repeated CV, not a resolution of instrument classification.

The strongest repeated-CV model is a metadata-free RBF SVM using all 26 features: challenge score 60.6 and instrument
recall 50%. Its LOSO challenge score collapses to 35.9 despite 90% instrument recall because it overcalls instrument,
reducing sample recall to 40% and beam recall to 20%. It is retained only as a backup. A fixed logistic/Extra-Trees
soft-vote ensemble is not recommended because it did not improve both protocols.

All numbers are exploratory development validation. Phase 3A feature design was informed by development errors, the
dataset contains only 30 simulated cases, and no result is an official hidden-test score or evidence of experimental
TEM generalization. No test predictions were generated.

## Frozen input and integrity

The analysis joins `development_features_phase3a2.csv` to official development labels strictly by the string case ID.
The authoritative `frozen_feature_schema.json` selects 26 numeric columns: 20 unchanged Phase 2 features and six frozen
Phase 3A measurements. `specimen` is used only in explicitly metadata-aware configurations; extraction status and
diagnostic columns are excluded.

Integrity checks found 30 unique rows, exactly 10 cases per class, all finite numeric values, and exact case-ID
correspondence among the exchange table, official metadata, and development labels. The feature exchange contains no
label or prediction column. Input checksums are recorded in `dataset_integrity.json`.

## Statistical audit

The descriptive analysis is diagnostic only and was not used to select features outside validation folds. Among the
26 features, the highest mean one-vs-rest discrimination values were observed for the radial optical-step score (0.70),
structural-change monotonicity (0.695), residual-drift velocity evidence (0.693), and step-versus-dose trajectory
evidence (0.687). These are univariate development-set summaries, not independent validation or causal mechanism
identification.

Class distributions overlap strongly. Instrument cases tend to have larger radial optical steps and global gain steps,
but individual sample and beam cases occupy the same ranges. The residual-drift feature is larger in sample controls
than instrument cases in this small set, consistent with the Phase 3A warning that registration aliases and
damage-biased alignment confound physical drift. Detector-coordinate evidence contains large case-specific extremes
rather than clean class separation. Correlation and redundancy pairs, specimen summaries, robust-z outliers, and
unadjusted descriptive Kruskal-Wallis results are saved as CSV tables.

## Validation design

Two independent protocols use identical outer splits for all compared models and configurations:

1. Five repeats of five-fold stratified CV (`random_state=20261217`). Each case receives five held-out predictions;
   class scores are averaged per case before calculating the primary aggregate metrics. Per-repeat metrics quantify
   split sensitivity.
2. Leave-one-specimen-out CV over `au`, `bio`, `gr`, `mof`, `si`, and `sto`. Each case is predicted once while its
   specimen type is absent from training.

Within every outer training fold, numeric columns are median-imputed and standardized, specimen metadata is one-hot
encoded when enabled, optional univariate feature count and modest hyperparameters are selected using inner CV, and
the selected pipeline is refit before validation. The inner loop is three-fold stratified CV for repeated CV and up to
four-fold GroupKFold for LOSO. The six models are shrinkage LDA, L2 logistic regression, linear SVM, RBF SVM, random
forest, and Extra Trees. The fixed ensemble averages fold-level logistic and Extra-Trees class scores.

The scorer reproduces the official definition: three-class macro-F1 over all cases and over contested graphene/
apoferritin cases, multiplied by 100, then averaged. SVM decision scores are softmax-transformed only to aggregate
repeated predictions and assess relative confidence; they are not calibrated probabilities.

## Model comparison

Selected aggregate metrics are:

| Model / features | Protocol | Accuracy | Macro-F1 | Contested macro-F1 | Challenge score | Instrument recall |
|---|---|---:|---:|---:|---:|---:|
| Logistic, 20 + optical/temporal 3 | Repeated stratified | 66.7 | 65.3 | 51.8 | 58.6 | 0.40 |
| Logistic, 20 + optical/temporal 3 | LOSO | 56.7 | 54.7 | 46.8 | 50.8 | 0.30 |
| RBF SVM, all 26 | Repeated stratified | 66.7 | 64.8 | 56.3 | 60.6 | 0.50 |
| RBF SVM, all 26 | LOSO | 50.0 | 46.7 | 25.2 | 35.9 | 0.90 |
| Shrinkage LDA, all 26 | Repeated stratified | 60.0 | 58.2 | 31.7 | 45.0 | 0.40 |
| Shrinkage LDA, all 26 | LOSO | 46.7 | 44.2 | 42.1 | 43.1 | 0.30 |
| Logistic + Extra Trees, all 26 | Repeated stratified | 60.0 | 58.4 | 34.2 | 46.3 | 0.40 |
| Logistic + Extra Trees, all 26 | LOSO | 46.7 | 44.1 | 41.3 | 42.7 | 0.30 |

The primary model's repeated-run challenge score is 49.6 ± 7.3 (sample SD; range 39.7–58.6). Its score from
probability-averaged per-case OOF predictions is 58.6, as required by the predeclared aggregation rule. The backup
RBF SVM has a repeated-run mean of 59.6 ± 7.6 (range 51.0–67.6). The difference between repeat-wise and aggregated
metrics is reported explicitly because F1 is nonlinear and aggregation can stabilize individual case decisions.

Specimen metadata does not give a stable benefit. For example, with 20 features it changes logistic challenge score
from 52.9 to 52.3 in repeated CV and from 40.7 to 32.4 in LOSO. With 26 features it lowers repeated logistic score from
42.6 to 40.1 but raises LOSO from 37.8 to 45.6. Model-dependent sign changes and unknown-category encoding in LOSO
make metadata unsuitable for the primary model.

## Feature ablation

The no-metadata logistic ablation uses the same outer splits and nested training procedure. The original 20-feature
model scores 52.9 repeated / 40.7 LOSO. Adding the optical/temporal group—radial step, quadrupole step, and
step-versus-dose evidence—raises these to 58.6 / 50.8. The step-versus-dose feature alone also reaches 50.8 under
LOSO, while the complete six-feature addition falls to 42.6 / 37.8. Detector/gain features increase LOSO instrument
recall from 0.30 to 0.50 but do not improve the primary repeated score. Residual-drift evidence reduces both protocols.

These results support selective use of the new physics channels; they do not support automatically retaining all six.
Because the same small development set informed feature design and evaluation, the ablation remains exploratory.

## Error analysis and physical interpretation

For the primary repeated-CV aggregate, the confusion matrix in true rows/predicted columns (`sample`, `instrument`,
`beam`) is `[[8,1,1],[4,4,2],[0,2,8]]`. LOSO gives `[[8,0,2],[4,3,3],[1,3,6]]`. The central failure remains
instrument-to-sample confusion.

- Cases 011, 017, and 021 remain sample-like across the compared models. Case 011 has coherent residual displacement
  plus a global step, case 017 has a subtle detector-fixed pixel, and case 021 combines periodic-registration ambiguity
  with an early spectral change. Their mechanisms are too weak or confounded for the frozen case-level summaries.
- Cases 045 and 055 remain beam-like for the primary model. Their progressive/global trajectories and spectral change
  still overlap dose-response summaries despite Phase 3A optical descriptors.
- Cases 048, 067, and 073 are consistently recoverable instruments, matching their strong detector column,
  coherent-motion, or detector-fixed signatures.
- Case 079 remains sample-like in repeated CV and beam-like under LOSO, indicating instability rather than a reliable
  recovered optical switch.
- Sample case 076 and sample case 085, plus beam case 050, are frequent cross-model failures. Model disagreement and
  confidence tables should be reviewed before any claim of mechanistic certainty.

OOF confidence is only a relative diagnostic. Several confidently wrong LOSO predictions show that the 30-case
development set cannot support reliable probability calibration. No abstention threshold was selected.

## Limitations and safeguards

- Feature development used prior development-set error analysis, so nested CV prevents processing leakage but cannot
  create an independent scientific validation set.
- LOSO folds are small and class/material support differs; UiO-66 is beam-only by challenge design.
- Five-frame summaries cannot uniquely identify defocus, astigmatism, drift, detector response, or damage mechanism.
- Nyquist-relative Fourier bands, registration uncertainty, count level, and specimen texture remain confounders.
- Confidence values are uncalibrated; no manual case correction or leaderboard tuning was performed.
- The simulator omits several real detector and specimen processes. These results do not establish experimental TEM
  generalization.

## Recommendation

Use the 23-feature no-metadata L2 logistic model as the primary contingency model and retain the all-26 no-metadata RBF
SVM only as a backup. Do not use the evaluated ensemble. Review the selected configuration and inference script before
authorizing any extraction or prediction of the 60 official test cases.
