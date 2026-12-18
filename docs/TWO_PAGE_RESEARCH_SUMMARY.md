---
title: "Sample, instrument or beam? Physics-informed pairwise change diagnostics for five-frame TEM series"
subtitle: "TEM-view Hackathon 2026 · Challenge 1.10 · Two-page research summary"
author: "David Adenuga (Phases 1–3A) · Umar Farooq (Phase 3B, final model and submission) · 18 December 2026"
---

# Problem

Each case is a simulated five-frame TEM series: 112×112 Poisson counts, 2 s apart, with a logged stage position
[1]. The task is to say why the frames differ:

- **sample**: only drift or stage motion;
- **instrument**: an abrupt focus or astigmatism step [4], unlogged drift, or a detector defect fixed in detector
  coordinates;
- **beam**: damage that accumulates with dose, dominated by radiolysis in beam-sensitive frameworks and organic
  matter [2, 3].

There are six specimens: Au, Si, SrTiO₃, UiO-66 (`mof`), graphene and apoferritin. Graphene and apoferritin are
*contested*: all three origins occur. Only **30 labelled cases** (10 per class) are available; the 60 test cases
are unlabelled. The score is the mean of macro-F1 over all cases and over contested cases (×100).

# Approach

1. **Reproduce and audit.** The team's frozen 26-feature pipeline (Phases 2 and 3A) was reproduced exactly. Error
   analysis showed two losses:
   - residuals after cubic sub-pixel shifts sit 10²–10⁴× above shot noise, even for *sample* cases;
   - comparing every frame with frame 1 discards the temporal *pattern* of change.
2. **Supplementary diagnostics S (11, label-free).**
   - Gaussian smoothing (σ = 1.5 px) before shifting.
   - Registration by residual minimisation within ±4 px of the logged stage.
   - Residuals of all 10 frame pairs, normalised by the propagated Poisson variance [5], so pure noise gives 0.
   - Fits of the 10-pair matrix to a *one-onset step* (instrument) versus *change ∝ |i−j|* (cumulative dose,
     beam).
   - Unlogged drift in stage-σ units, and residuals persistent in detector coordinates.

   Multi-frame alignment of beam-induced motion follows the same logic [6]. S was frozen by SHA-256 *before*
   any cross-validation.
3. **Small, regularised models with a fixed physical prior.** The README rule (mof → beam only; Au/Si/SrTiO₃ →
   never beam) is applied as a non-learned probability mask. With small data, informative features matter more
   than model capacity [7].
4. **Honest validation.**
   - A pre-declared shortlist of 12 candidates is selected by inner CV *inside every outer fold* (nested).
   - It is evaluated by repeated stratified 10×5 CV, leave-one-specimen-out (LOSO) and leave-two-specimens-out
     (L2SO), because random splits overstate generalisation [8].
   - The estimate is for the procedure, not for a single fitted model [9].
   - Spy-estimator tests prove that no held-out case reaches any `fit`, guarding against leakage [10].

![**Methodology.** Frozen features (2a) are preserved as a comparison arm; the supplementary diagnostics (2b) carry the temporal physics; the README prior (3) is a fixed mask; the nested procedure (4) is evaluated out-of-fold and then fitted once on all development cases (5).](../results/phase3b/figures/methodology_diagram_compact.png){width=100%}

```{=html}
<div class="pagebreak"></div>
```
```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Key results

**Nested, out-of-fold estimates of the submitted procedure.** Every number includes model selection; brackets
give the case-bootstrap 95 % CI.

| Procedure | Protocol | Accuracy | Macro-F1 | Contested F1 | Challenge score | Recall s / i / b |
|---|---|---:|---:|---:|---:|---|
| Frozen only | Repeated 10×5 | 63.3 % | 62.4 | 42.9 | 52.6 [33.1–71.3] | 0.5 / 0.5 / 0.9 |
| Frozen only | LOSO | 60.0 % | 60.0 | 27.5 | 43.8 [27.3–58.7] | 0.5 / 0.6 / 0.7 |
| **With S (submitted)** | Repeated 10×5 | **70.0 %** | **69.3** | **75.2** | **72.3** [49.5–88.8] | 0.6 / 0.5 / 1.0 |
| **With S (submitted)** | LOSO | **80.0 %** | **79.4** | **82.6** | **81.0** [59.7–94.5] | 0.6 / 0.8 / 1.0 |
| **With S (submitted)** | L2SO | **73.3 %** | **72.5** | **55.0** | **63.7** [48.1–74.1] | 0.5 / 0.7 / 1.0 |

References: public baseline 50.2 on the test set (challenge README); always-`sample` 15.5. The official scorer
run on the out-of-fold predictions gives the same values.

**Findings**

- **The representation limits performance, not the classifier.** Averaged over 12 model families and 3
  protocols, frozen feature sets score about 42 and S scores 78–82. Adding the frozen features to S *lowers*
  specimen-held-out scores (LOSO 79.6 → 58–62).
- **Final model.** Fitted on all 30 cases, the procedure selected **shrinkage LDA on six S diagnostics + prior**.
  Its coefficients are physical: progressive-change gain → beam; step gain and adjacent-step ratio →
  instrument; low pair excess → sample.
- **Significance.** Label permutation within specimen gave 80.3 vs a null of 36.4 ± 11.9 (p = 0.032, 30
  permutations; final candidate, repeated 5×5).
- **Beam is solved; sample ↔ instrument is not.** Beam recall is 1.0 in every protocol, in line with
  dose-driven damage [2, 3]. Remaining errors involve periodic SrTiO₃ lattices (drift and step aliasing), Si
  drift and weak late steps in low-dose apoferritin.
- **Submission.** `submission/predictions.csv`: 60 rows, header `case,origin`, IDs equal to the official test
  split, accepted by the official scorer, regenerated bit-identically from `configs/final_model.yaml`.
  Predicted counts are 25 sample, 12 instrument and 23 beam. Instrument is likely under-predicted; the
  predictions were not adjusted.

# Integrity and limitations

- No test labels were accessed or inferred, and no selection used test data. The dataset and the team's earlier
  results are unchanged.
- The Phase 2 headline (best of 14) and the contingency branch (best of 56) were chosen after seeing outer-fold
  results, so they are optimistic.
- **Feature-design bias.** S was designed on the same 30 development cases. Nested CV cannot remove this, so
  true test performance may be lower.
- **Small n.** The 95 % Wilson interval for 70 % accuracy is 52–83 %. **The 95 % accuracy target is not
  reached and not supported.**
- Scores are uncalibrated. The data are simulated by a single simulator, so these results are not evidence of
  performance on experimental data [11].
- The refinement stage (hierarchical models, offsets, ensembles) is implemented but was not run.

# Selected references (all 2022–2026, verified via Crossref/DOI)

::: refs
1. R. dos Reis. TEM-view at the Machine Learning for Microscopy Hackathon 3, kit and scorer, commit 8cc3755 (2026). https://github.com/Advanced-EM/TEM-view-hackathon-2026
2. Y. Liang, Y. Zhou. Low-dose electron microscopy imaging for beam-sensitive metal–organic frameworks. *J. Appl. Cryst.* 57, 1270–1281 (2024). https://doi.org/10.1107/S1600576724007192
3. R. F. Egerton, C. Nave. Damage-limited resolution for X-ray and electron microscopy of organic specimens. *Acta Cryst. D* 82, 471–483 (2026). https://doi.org/10.1107/S2059798326002445
4. P. J. Schubert, R. Saxena, J. Kornfeld. DeepFocus: fast focus and astigmatism correction for electron microscopy. *Nat. Commun.* 15, 948 (2024). https://doi.org/10.1038/s41467-024-45042-3
5. T. Kusumi *et al.* New Poisson denoising method for pulse-count STEM imaging. *Ultramicroscopy* 264, 113996 (2024). https://doi.org/10.1016/j.ultramic.2024.113996
6. L. Kong, X. Zottig, J. Elferich, N. Grigorieff. Unbend, correction of local beam-induced sample motion in cryo-EM images using a 3D spline model. *eLife* 14, RP109119 (2026). https://doi.org/10.7554/eLife.109119
7. P. Xu, X. Ji, M. Li, W. Lu. Small data machine learning in materials science. *npj Comput. Mater.* 9, 42 (2023). https://doi.org/10.1038/s41524-023-01000-z
8. K. Li *et al.* A critical examination of robustness and generalizability of machine learning prediction of materials properties. *npj Comput. Mater.* 9, 55 (2023). https://doi.org/10.1038/s41524-023-01012-9
9. S. Bates, T. Hastie, R. Tibshirani. Cross-validation: what does it estimate and how well does it do it? *JASA* 119, 1434–1445 (2024). https://doi.org/10.1080/01621459.2023.2197686
10. S. Kapoor, A. Narayanan. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4, 100804 (2023). https://doi.org/10.1016/j.patter.2023.100804
11. L. Rangel DaCosta *et al.* A robust synthetic data generation framework for machine learning in HRTEM. *npj Comput. Mater.* 10, 165 (2024). https://doi.org/10.1038/s41524-024-01336-0
:::
