# Sample, Instrument or Beam? Physics-Guided Attribution of Change in TEM Image Series

**TEM-view Hackathon 2026 · Challenge 1.10 (TEM-view Challenge 5)** · Team repository `Nuga-D/TEM-Hackathon-2026`<br>
David Adenuga (Phases 1–3A: audit, physics features, freeze) and Umar Farooq (Phase 3B: machine learning,
validation, final predictions)

| Deliverable | Location |
|---|---|
| **Final predictions** (60 test cases) | [`submission/predictions.csv`](submission/predictions.csv) |
| Two-page research paper (two-column; editable Word source + PDF) | [`docs/TWO_PAGE_RESEARCH_SUMMARY.docx`](docs/TWO_PAGE_RESEARCH_SUMMARY.docx) · [`.pdf`](docs/TWO_PAGE_RESEARCH_SUMMARY.pdf) |
| Full research paper | [`docs/FINAL_RESEARCH_PAPER.pdf`](docs/FINAL_RESEARCH_PAPER.pdf) · [`.docx`](docs/FINAL_RESEARCH_PAPER.docx) · [`.md`](docs/FINAL_RESEARCH_PAPER.md) |
| Literature review (2022–2026, 22/22 references verified) | [`docs/VALENCY_LITERATURE_REVIEW.md`](docs/VALENCY_LITERATURE_REVIEW.md) · [`docs/references/`](docs/references/) |
| Final technical report | [`docs/FINAL_TECHNICAL_REPORT.md`](docs/FINAL_TECHNICAL_REPORT.md) |
| Reproducibility guide | [`docs/REPRODUCIBILITY_GUIDE.md`](docs/REPRODUCIBILITY_GUIDE.md) |
| Project and integrity audit | [`docs/FINAL_PROJECT_AUDIT.md`](docs/FINAL_PROJECT_AUDIT.md) |
| Earlier-phase reports | [Phase 1](docs/PHASE1_TECHNICAL_REPORT.md) · [Phase 2](docs/phase2/PHASE2_TECHNICAL_REPORT.md) · [Phase 3A.1](results/phase3a1/PHASE3A1_PHYSICAL_AUDIT_REPORT.md) · [Phase 3A.2](results/phase3a2/PHASE3A2_FEATURE_DEVELOPMENT_REPORT.md) · [Phase 3A.3](results/phase3a3/PHASE3A3_FINAL_PHYSICS_REPORT.md) · [ML handover](results/phase3a3/PHYSICS_HANDOVER_TO_ML.md) |

> **Headline.** The submitted model is shrinkage LDA on six pairwise residual diagnostics, combined with the
> class-admissibility prior stated in the challenge README. It was chosen by a pre-declared, nested-validated
> selection procedure. Evaluated as a whole on the 30 labelled development cases, the procedure reaches
> **70.0 % accuracy / macro-F1 69.3 / challenge score 72.3** under repeated 10×5 CV and **80.0 % / 79.4 / 81.0**
> under leave-one-specimen-out. Beam damage is never missed (recall 1.0 in every protocol). Almost all errors are
> **sample ↔ instrument** confusions; the only other error is one sample case predicted as beam. These are
> cross-validated development estimates on 30 simulated cases, **not hidden-test scores**. The 95 % accuracy
> aspiration was **not** reached.

---

## Contents

1. [Problem statement and objectives](#1-problem-statement-and-objectives)
2. [Research motivation](#2-research-motivation)
3. [Dataset and provenance](#3-dataset-and-provenance)
4. [Methodology, Phase 1 → Phase 3B](#4-methodology-phase-1--phase-3b)
5. [Final results](#5-final-results)
6. [Final predictions](#6-final-predictions)
7. [Findings](#7-findings)
8. [Limitations](#8-limitations)
9. [Repository structure](#9-repository-structure)
10. [Installation and reproducibility](#10-installation-and-reproducibility)
11. [Documents and references](#11-documents-and-references)

---

## 1. Problem statement and objectives

Each case is a short TEM image series: five 112 × 112 Poisson-count frames recorded 2 s apart, plus the logged
stage position (readout error ≈ 0.02 nm). Something in each series changes. The task is to attribute that change
to one of three physical origins:

| Class | Physical origin | Expected signature after stage-aware registration |
|---|---|---|
| `sample` | Only the stage moves | Frames differ only by shot noise |
| `instrument` | Abrupt optical change (defocus or astigmatism step), drift absent from the stage log, or a detector defect | A *step* in time, or residual motion, or structure fixed in detector coordinates |
| `beam` | Electron-dose damage (radiolysis, knock-on) | Change that *accumulates* with dose, i.e. with frame separation |

The official score is `100 × ½ (macro-F1 over all cases + macro-F1 over the contested specimens)`, where the
contested specimens are graphene (`gr`) and apoferritin (`bio`), in which all three classes occur.

**Objectives.**

1. Reproduce and audit the official baseline.
2. Build interpretable, physics-guided measurements of image change.
3. Train classifiers only on the development labels, with protocols that test generalisation to unseen
   specimens.
4. Report uncertainty honestly.
5. Produce a validated submission without any access to test labels.

## 2. Research motivation

Automated and autonomous microscopes must decide, during acquisition, whether a change is real specimen dynamics,
an instrument artefact to correct, or beam damage to stop. Learned classifiers trained on a few simulated series
can latch onto specimen identity or texture rather than on the physics of change. This project asks a narrower
question: **can a small set of physically meaningful, label-free measurements of *how* an image series changes
over time separate the three origins, and how far does that generalise to specimens never seen in training?**
The literature that motivates the design (2022–2026 only) is reviewed in
[`docs/VALENCY_LITERATURE_REVIEW.md`](docs/VALENCY_LITERATURE_REVIEW.md).

## 3. Dataset and provenance

- **Source.** Official challenge data from the TEM-view hackathon repository. It is included as the Git
  submodule [`official/`](official), pinned at commit `8cc3755640e0c2b881a4c56113390a2a989ed2cc` and kept
  unmodified. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for its licence.
- **Size.** 90 cases: 30 labelled development cases (10 per class) and 60 unlabelled test cases.
- **Specimens.** Six: gold (`au`), silicon (`si`), SrTiO₃ (`sto`), UiO-66 metal–organic framework (`mof`),
  graphene (`gr`) and apoferritin in ice (`bio`). The challenge README states that `mof` is always `beam` and
  that `au`, `si` and `sto` are never `beam`. These statements are used only as a fixed admissibility prior.

| Specimen | Dev sample / instrument / beam | Test cases |
|---|---|---:|
| au | 2 / 2 / 0 | 8 |
| bio (contested) | 2 / 2 / 3 | 14 |
| gr (contested) | 2 / 2 / 3 | 15 |
| mof | 0 / 0 / 4 | 7 |
| si | 2 / 2 / 0 | 8 |
| sto | 2 / 2 / 0 | 8 |

**Integrity rules followed throughout:**

- dev labels were never modified;
- test labels were never accessed or inferred;
- the test data played no role in any supervised choice;
- every preprocessing and selection step runs inside the training folds;
- the official data is unchanged.

![Representative labelled TEM sequences for the three classes](figures/representative_labeled_sequences.png)

*Figure 1. Representative development series, five frames each, with per-series contrast scaling:*
- *sample (case-031, apoferritin): only noise and stage motion;*
- *instrument (case-020, Si): an abrupt optical change between frames 2 and 3, visible as the change in the
  lattice fringes;*
- *beam (case-034, UiO-66): progressive loss of the framework lattice with accumulated dose.*

## 4. Methodology, Phase 1 → Phase 3B

![Methodology pipeline from data to submission](results/phase3b/figures/methodology_diagram.png)

*Figure 2. End-to-end pipeline. The frozen 26-feature Phase 2/3A schema and the 11 Phase 3B pairwise
diagnostics (S) are extracted without labels. The README admissibility prior is applied as a fixed probability
mask. A nested selection procedure picks one of 12 candidate models inside every training fold. The outer
challenge scores shown are read from `results/phase3b/experiments/selection_summary.csv`.*

### Phase 1: baseline audit ([report](docs/PHASE1_TECHNICAL_REPORT.md))

- Re-ran the unchanged official baseline.
- Audited the dataset, stage logs and class balance.
- Found that the baseline almost never predicts `sample` (sample recall 1/10 on dev).

### Phase 2: registration and physics-guided features ([report](docs/phase2/PHASE2_TECHNICAL_REPORT.md), [feature dictionary](docs/phase2/FEATURE_DICTIONARY.md))

- **Registration.** Noise-aware, stage-constrained subpixel registration, which estimates how far the image
  motion departs from the stage log. Detector-persistence maps in detector coordinates.
- **Twenty case-level features:** registration and unlogged drift, noise-corrected structural change and its
  monotonicity, abruptness and localisation, detector hot-pixel and column evidence, Fourier power
  redistribution and anisotropy, intensity and contrast trends, and dose-normalised damage rate.
- **Results.** Transparent rules and classical ML with fold-internal preprocessing. The best repeated-CV model
  raised sample recall to 8/10 (challenge-style score 53.7), but instrument recall fell and leave-one-specimen-out
  performance stayed weak.

![Phase 2 registration validation](figures/phase2/registration/registration_validation.png)

*Figure 3. Phase 2 registration validation:*
- *left: on controlled subpixel displacements, the refined registration error stays well below the error of
  the stage prior;*
- *centre: shift error on textured and lattice specimens (largest for graphene);*
- *right: on development frames, the correction beyond the stage log and the gain in overlap correlation.*

### Phase 3A: physical audit, feature validation and freeze ([3A.1](results/phase3a1/PHASE3A1_PHYSICAL_AUDIT_REPORT.md) · [3A.2](results/phase3a2/PHASE3A2_FEATURE_DEVELOPMENT_REPORT.md) · [3A.3](results/phase3a3/PHASE3A3_FINAL_PHYSICS_REPORT.md))

- **3A.1** audited why instrument failures were missed.
- **3A.2** added six label-free optical and temporal measurements, validated on synthetic TEM-view series:
  - CTF radial step;
  - Fourier quadrupole step;
  - unlogged drift-velocity evidence;
  - step-versus-dose trajectory;
  - detector-coordinate likelihood ratio;
  - robust global gain step.
- **3A.3** froze the resulting **26-feature schema** ([`frozen_feature_schema.json`](results/phase3a3/frozen_feature_schema.json))
  and handed it to the ML phase.

### Phase 3B: machine learning, diagnostics and validation ([technical report](docs/FINAL_TECHNICAL_REPORT.md))

**B1: audit.** Reproduced the 26 frozen features exactly. Inspecting the registered frames showed that the
frozen case-level summaries lose two pieces of information:

1. *Interpolation-limited residuals.* After cubic subpixel shifts, residuals on crystalline specimens are 10²–10⁴
   × the Poisson level, even for `sample` cases.
2. *Collapsed temporal structure.* Change is summarised only relative to frame 1.

**B2: pairwise diagnostics S (11 features, label-free, frozen by SHA-256 before any cross-validation).**
[`src/phase3b/supplementary.py`](src/phase3b/supplementary.py) works as follows:

- smooths each frame (Gaussian σ = 1.5 px) *before* shifting;
- registers within ±4 px of the stage prediction;
- refines all 10 frame pairs;
- normalises each pair residual by its propagated Poisson variance (R_ij; 0 means pure noise).

These steps turn the pattern of change across all 10 pairs into physics:

| Process | Pattern in the 10 pairs | Features |
|---|---|---|
| Optical step | Block pattern: pairs that straddle the onset differ | `step_model_gain`, `adjacent_step_ratio_log`, `step_minus_progressive` |
| Dose damage | Change grows with \|i − j\| | `progressive_model_gain`, `end_to_adjacent_ratio_log` |
| Sample | Neither pattern | Low `max_pair_excess_log` |
| Other evidence | — | Unlogged drift (`drift_velocity_sigma`, `drift_linearity`) and detector-fixed residuals (`detector_fixed_pixel_z`, `detector_fixed_column_z`) |

![Pair-residual matrices and diagnostic scatter by class](results/phase3b/figures/pair_matrix_physics.png)

*Figure 4. Physics-guided feature analysis.*
- *(a) Noise-normalised pair-residual matrices log₁₀(1 + R_ij) for the three cases of Fig. 1: near-zero for
  sample; a block step for instrument; growth with frame separation for beam.*
- *(b) All 30 development cases on two S diagnostics. Beam separates cleanly; sample and instrument overlap,
  and that overlap is where the remaining errors are.*

**B3: models and validation.**

*Model space.* The sweep covers 216 configurations:
- 12 model families: logistic regression (L1, L2, elastic net), shrinkage LDA, regularised QDA, Gaussian NB,
  kNN, linear and RBF SVM, random forest, extra trees, gradient boosting;
- six feature sets;
- three treatments of specimen metadata;
- each configuration evaluated under three protocols.

*Protocols.* All splits are identical across configurations:
- repeated stratified 10×5 CV (seed 20261218);
- leave-one-specimen-out (LOSO);
- all 15 leave-two-specimens-out pairs (L2SO).

*Choosing the submitted model without optimism.* The **selection procedure itself** is validated by nested CV:
inside every outer training fold, `SelectBestCandidate` picks one of 12 pre-declared candidates (logistic, LDA,
RBF SVM and extra trees × {S, Phase-2-20 + S, F26 + S}, all with the prior).

*Uncertainty:*
- case-bootstrap 95 % CIs;
- Wilson intervals;
- a within-specimen label-permutation test.

**B4: final fit and export.** The procedure was fitted once on all 30 development cases and selected `lda|S`
(shrinkage LDA, k = 6 of the 11 S features). Configuration: [`configs/final_model.yaml`](configs/final_model.yaml).
The test set is used only for prediction.

## 5. Final results

All numbers are cross-validated development estimates on 30 simulated cases. They come from
[`selection_summary.csv`](results/phase3b/experiments/selection_summary.csv),
[`intervals.csv`](results/phase3b/uncertainty/intervals.csv) and
[`permutation_test.json`](results/phase3b/uncertainty/permutation_test.json).

### 5.1 Nested estimates of the full selection procedure (the honest headline)

| Features | Protocol | Accuracy | Macro-F1 | Contested F1 | **Challenge score** | Score 95 % CI (bootstrap) |
|---|---|---:|---:|---:|---:|---|
| **S (submitted)** | Repeated stratified 10×5 | **70.0 %** | 69.3 | 75.2 | **72.3** | 49.5–88.8 |
| **S (submitted)** | Leave-one-specimen-out | **80.0 %** | 79.4 | 82.6 | **81.0** | 59.7–94.5 |
| **S (submitted)** | Leave-two-specimens-out | **73.3 %** | 72.5 | 55.0 | **63.7** | 48.1–74.1 |
| Frozen 26 only | Repeated stratified 10×5 | 63.3 % | 62.4 | 42.9 | 52.6 | 33.1–71.3 |
| Frozen 26 only | Leave-one-specimen-out | 60.0 % | 60.0 | 27.5 | 43.8 | 27.3–58.7 |
| Frozen 26 only | Leave-two-specimens-out | 63.3 % | 61.9 | 29.6 | 45.8 | 27.7–61.7 |

For reference, the public baseline scores 50.2 on the test set.

- **Wilson interval.** With n = 30, the 95 % Wilson interval for 70 % accuracy is 52–83 %.
- **Permutation test** (selected candidate, repeated 5×5 CV, labels permuted within specimen, 30
  permutations): observed score 80.3; null mean 36.4 ± 11.9; p = 0.032.

### 5.2 Class-wise performance and confusion matrices (submitted procedure, nested)

| Class | Precision / Recall / F1, repeated | Precision / Recall / F1, LOSO | Precision / Recall / F1, L2SO |
|---|---|---|---|
| sample | 0.55 / 0.60 / 0.57 | 0.75 / 0.60 / 0.67 | 0.62 / 0.50 / 0.56 |
| instrument | 0.62 / 0.50 / 0.56 | 0.73 / 0.80 / 0.76 | 0.64 / 0.70 / 0.67 |
| beam | 0.91 / 1.00 / 0.95 | 0.91 / 1.00 / 0.95 | 0.91 / 1.00 / 0.95 |

Confusion matrices: rows = true (sample, instrument, beam); columns = predicted, same order.

| Repeated stratified 10×5 | Leave-one-specimen-out | Leave-two-specimens-out |
|---|---|---|
| `[6 3 1]`<br>`[5 5 0]`<br>`[0 0 10]` | `[6 3 1]`<br>`[2 8 0]`<br>`[0 0 10]` | `[5 4 1]`<br>`[3 7 0]`<br>`[0 0 10]` |

![Confusion matrices for baseline, Phase 2, frozen and final models](results/phase3b/figures/confusion_matrices.png)

*Figure 5. Confusion matrices on the 30 development cases. Panels:*
- *official baseline (rules fitted on dev);*
- *Phase 2 LDA with specimen;*
- *frozen F26 logistic with the prior;*
- *the final selected candidate (`lda|S`) under repeated CV and under LOSO;*
- *the **nested selection procedure** (repeated CV).*

*The "Final model" panels evaluate the single selected candidate. The nested panel is the unbiased estimate of
the procedure, and its numbers match Section 5.1.*

### 5.3 Model and feature-set comparison

![Model comparison on frozen versus supplementary features](results/phase3b/figures/model_comparison.png)

*Figure 6. The 12 model families from the sweep (README prior, metadata-free numeric inputs) on the frozen 26
features (left) and the S diagnostics (right). Bars show the repeated-CV per-repeat mean ± SD; diamonds show
LOSO; the dotted line is the public baseline on test (50.2). These are sweep results, not nested estimates.*

Mean challenge score across the 12 model families in the sweep (prior):

| Protocol | Frozen 26 | Phase-2-20 + S | F26 + S | **S** |
|---|---:|---:|---:|---:|
| Repeated 10×5 | 41.8 | 77.1 | 73.1 | **77.7** |
| LOSO | 41.0 | 58.3 | 62.1 | **79.6** |
| L2SO | 42.9 | 65.1 | 64.0 | **82.0** |

The feature representation, not the classifier, limits performance. Adding the frozen features to S *lowers*
specimen-held-out performance.

![Feature-set and metadata ablation for L2 logistic regression](results/phase3b/figures/ablation_feature_sets_metadata.png)

*Figure 7. Feature-set and metadata ablation for one model family only (L2 logistic regression), under all three
protocols.*

### 5.4 Validation stability and generalisation across specimens

![Score per repeat of stratified CV](results/phase3b/figures/validation_stability.png)

*Figure 8. Challenge score for each of the 10 repeats of 5-fold stratified CV. "Final model" is the selected
candidate `lda|S` evaluated directly, not the nested procedure.*

![Leave-one-specimen-out accuracy per held-out specimen](results/phase3b/figures/loso_per_specimen.png)

*Figure 9. Leave-one-specimen-out accuracy for each held-out specimen: frozen F26 logistic with prior (grey)
versus the selected candidate `lda|S` (blue).*
- *The S features help most on the contested specimens (`gr`, `bio`).*
- *`si` and `sto` remain hard: periodic lattices make sample and instrument look alike.*

![Standardised coefficients of the final LDA](results/phase3b/figures/final_model_coefficients.png)

*Figure 10. Standardised coefficients of the final LDA ([CSV](results/phase3b/final_model_coefficients.csv)).*
- *Progressive-model gain and end-to-adjacent ratio point to beam.*
- *Step-minus-progressive, adjacent-step ratio and step-model gain point to instrument.*
- *Low maximum pair excess points to sample.*

*This matches the physical expectations of Section 1.*

## 6. Final predictions

[`submission/predictions.csv`](submission/predictions.csv): header `case,origin`, 60 rows, one per official test
case.

- **Label counts:** 25 `sample`, 12 `instrument`, 23 `beam`.
- **SHA-256:** `6160ff6239e4476419e7441db2d65fc4cd2b8b899b7cbcf01df42a367a4dcc9f`.
- **Regeneration.** Byte-identical from [`configs/final_model.yaml`](configs/final_model.yaml) with
  `python -m src.phase3b.predict`.
- **Validation.** Format and case IDs are checked against the official split. The file is accepted by the
  unmodified official scorer ([acceptance record](results/phase3b/final/official_scorer_acceptance.json)).
- **Details.** Per-case probabilities and low-confidence flags are in
  [`test_predictions_detailed.csv`](results/phase3b/final/test_predictions_detailed.csv). Provenance and input
  checksums are in [`final_model_manifest.json`](results/phase3b/final/final_model_manifest.json).

The test-label distribution is unknown to the team. The predicted counts are not evidence of test accuracy.

## 7. Findings

1. **Temporal pattern beats case-level summaries.** Modelling the full 10-pair residual matrix (step versus
   progressive change) lifts the nested challenge score from 43.8–52.6 (frozen 26) to 63.7–81.0 (S),
   consistently across protocols.
2. **Beam damage is solved on this data.** Recall is 1.0 under every protocol, because dose damage has a
   distinctive progressive signature.
3. **Sample versus instrument is the open problem.** Sample ↔ instrument confusions account for 5–8 of the
   30 cases per protocol. The only other error is one sample case predicted as beam. The confusions concentrate
   in periodic crystals (SrTiO₃, Si) and low-dose apoferritin, where a small optical step resembles noise.
4. **Specimen shift matters.** Contested-specimen F1 falls from 82.6 (LOSO) to 55.0 (L2SO) when two specimens are
   held out together, so the estimates depend on which specimens appear in training.
5. **Specimen knowledge helps only as a fixed physical prior.** The README admissibility statements are applied
   as a fixed mask. Averaged over all sweep configurations, the prior gives a small gain over metadata-free inputs
   (LOSO 53.6 vs 49.5; L2SO 56.4 vs 52.3). Learned specimen one-hot encodings give no gain under
   specimen-held-out protocols (LOSO 50.3, L2SO 51.2).

## 8. Limitations

- **Small sample.** There are only 30 labelled cases. Confidence intervals are wide (Section 5.1), and small
  differences between models are not significant.
- **Development estimates only.** All performance numbers are cross-validated estimates on simulated development
  data. Hidden-test performance is unknown, and no claim of 95 % accuracy is made.
- **Simulated data.** The series come from the TEM-view simulator. Transfer to experimental microscopes
  (different noise, drift and damage models) is untested.
- **Supplementary features were designed after seeing development frames.** The S diagnostics were designed
  after B1 inspection of the (label-free) development frames. They were frozen by SHA-256 before any
  cross-validation, but this step is exploratory by construction.
- **Unfinished refinement stage.** The B2 refinement stage (scaling, hierarchy, ensembles) is implemented and
  tested but was not run for time, and no result is claimed from it.

## 9. Repository structure

```text
.
├── official/                  # Official challenge repository (Git submodule, pinned, unmodified)
├── src/
│   ├── phase1_analysis.py     # Phase 1 baseline audit
│   ├── phase2/                # Registration, detector maps, 20 features, models, ablations, figures
│   ├── phase3a1/ phase3a2/ phase3a3/   # Physical audit, 6 physics features, 26-feature freeze
│   └── phase3b/               # B1 audit, S diagnostics, experiments, selection, uncertainty, prediction,
│                              # figures, literature verification, document builders
├── configs/                   # phase3b.yaml (experiments), final_model.yaml (submitted model)
├── tests/                     # pytest suite: integrity, schema, leakage, scoring, format, documents
├── submission/predictions.csv # Final predictions
├── results/                   # Versioned outputs per phase (results/phase3b/: features, experiments, figures, final)
├── figures/                   # Phase 1/2 audit and publication figures
├── docs/                      # Papers, two-page paper, literature review, reports, references
├── notebooks/                 # Notebook index (official starter notebook stays in the submodule)
├── requirements-phase{1,2,3b}.txt, requirements-docs.txt, environment.yml
└── THIRD_PARTY_NOTICES.md
```

## 10. Installation and reproducibility

```bash
git clone --recurse-submodules https://github.com/Nuga-D/TEM-Hackathon-2026.git
cd TEM-Hackathon-2026
git -C official rev-parse HEAD        # must print 8cc3755640e0c2b881a4c56113390a2a989ed2cc

python3.13 -m venv .venv && source .venv/bin/activate   # Python 3.13.3 was used; environment.yml for Conda
python -m pip install -r requirements-phase3b.txt        # pinned scientific stack (CPU only, no GPU)
python -m pip install -r requirements-docs.txt           # only to rebuild the papers

export OMP_NUM_THREADS=1
python -m pytest tests -q                       # integrity, schema, leakage, scoring, format, documents
python -m src.phase3b.predict                   # fit on 30 dev cases → submission/predictions.csv (byte-identical)
python -m src.phase3b.predict --validate-only   # structural validation of the submission
```

**Full Phase 3B pipeline** (feature extraction, 216-configuration sweep, nested selection, uncertainty,
figures):

```bash
python -m src.phase3b.extract_frozen_features --split dev   # and --split test
python -m src.phase3b.supplementary --split dev             # and --split test
sha256sum -c results/phase3b/features/supplementary_v1_freeze.sha256
python -m src.phase3b.experiments --stage sweep
python -m src.phase3b.experiments --stage selection
python -m src.phase3b.uncertainty --permutations 30
python -m src.phase3b.report_figures
python -m src.phase3b.methodology_diagram
python -m src.phase3b.physics_figure
```

**Documents.** These need LibreOffice; the full paper also needs Chromium.

```bash
python -m src.phase3b.build_two_page_paper   # two-column DOCX → LibreOffice PDF; fails unless exactly 2 pages
python -m src.phase3b.build_documents        # full paper + two-page paper, citation and 2022–2026 date audit
python -m src.phase3b.verify_references      # Crossref/DOI verification of the bibliography (network)
```

**Earlier phases.** These use the same environment; [`requirements-phase2.txt`](requirements-phase2.txt)
suffices.

```bash
python official/challenges/05-sample-instrument-beam/baseline.py \
       official/challenges/05-sample-instrument-beam/data results/official_baseline_predictions.csv
python src/phase1_analysis.py
for m in validate_registration validate_detector features modeling ablation visualize_phase2 verify_phase2; do
  python -m src.phase2.$m; done
python -m src.phase3a1.audit_instrument_failures && python -m src.phase3a1.verify_audit
python -m src.phase3a3.validation && python -m src.phase3a3.freeze_and_verify && python -m src.phase3a3.verify_phase3a3
```

Phase 3A.2 synthetic validation additionally needs Node.js and a local, git-ignored checkout of TEM-view at
commit `54f8bba11a448ea0872020695580ede2923d27b8` in `_external/TEM-view`. See
[`results/phase3a2/README.md`](results/phase3a2/README.md).

Every command, expected output, runtime and checksum is listed in
[`docs/REPRODUCIBILITY_GUIDE.md`](docs/REPRODUCIBILITY_GUIDE.md) (Phase 3B) and
[`docs/phase2/REPRODUCIBILITY.md`](docs/phase2/REPRODUCIBILITY.md) (Phase 2).

## 11. Documents and references

| Document | Contents |
|---|---|
| [Two-page research paper (PDF)](docs/TWO_PAGE_RESEARCH_SUMMARY.pdf) · [DOCX](docs/TWO_PAGE_RESEARCH_SUMMARY.docx) | IEEE-style two-column paper: problem, data, methodology, physics analysis, validation tables, discussion, limitations, 13 references |
| [Full research paper (PDF)](docs/FINAL_RESEARCH_PAPER.pdf) · [DOCX](docs/FINAL_RESEARCH_PAPER.docx) · [Markdown](docs/FINAL_RESEARCH_PAPER.md) | Complete paper with all experiments |
| [Literature review](docs/VALENCY_LITERATURE_REVIEW.md) | Search log, reference-to-claim map, 22 references from 2022–2026 |
| [Verified bibliography](docs/references/verified_references.json) | DOI, publication date and status of every reference, verified via Crossref |
| [Final technical report](docs/FINAL_TECHNICAL_REPORT.md) | Phase 3B design decisions, error analysis, all results |
| [Reproducibility guide](docs/REPRODUCIBILITY_GUIDE.md) | Commands, determinism, checksums, prediction provenance |
| [Project audit](docs/FINAL_PROJECT_AUDIT.md) | Integrity, leakage and deliverable audit |

All literature cited in the papers was published between 1 January 2022 and 18 December 2026. Official challenge
material keeps its original licence; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
