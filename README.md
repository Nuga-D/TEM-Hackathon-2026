# TEM-view Hackathon 2026: Sample, Instrument or Beam?

This private collaboration repository contains the completed Phase 1 audit, Phase 2 physics-guided modeling work,
the Phase 3A.1 physical audit, Phase 3A.2 physics-feature validation, and the final Phase 3A.3 physics freeze
for TEM-view Hackathon Challenge 5, “Distinguishing Real Features from Artifacts — Sample, Instrument or Beam?”

The protected checkpoint remains **Phase 2 complete**. The independent `phase3a-physics` branch adds a
development-only physical audit of instrument failures. The repository includes the unchanged official baseline audit, noise-aware
registration and detector persistence, 20 interpretable physical features, transparent rules, classical machine
learning validation, ablations, publication figures, and technical reports. Phase 3A.2 adds six validated,
label-free physical measurements without retraining a classifier or generating competition predictions. Phase 3A.3
adds end-to-end audit corrections, freezes the 26-feature exchange schema, and hands it over for joint integration.

## Current result and scientific caution

The best repeated-stratified Phase 2 model increased sample recall from 1/10 for the official baseline to 8/10 and
reached a 53.7 challenge-style score. Instrument recall fell from 8/10 to 3/10, and leave-one-specimen-out
performance remained weak. These simulated development results do not demonstrate generalization to experimental
TEM data. See `docs/phase2/PHASE2_TECHNICAL_REPORT.md` for the complete interpretation.

## Repository structure

```text
.
├── official/                    # Pinned official repository Git submodule
├── src/
│   ├── phase1_analysis.py       # Phase 1 baseline audit and dataset analysis
│   ├── phase2/                  # Registration, detector, features, models, validation
│   ├── phase3a1/                # Development-only physical audit scripts and checks
│   ├── phase3a2/                # Physics features, synthetic validation, exchange tooling
│   └── phase3a3/                # End-to-end audit, feature freeze, final handover
├── notebooks/                   # Project notebook index; official starter stays in submodule
├── results/                     # Versioned Phase 1/2 outputs and Phase 3A deliverables
├── figures/                     # Versioned audit and publication figures
├── docs/
│   ├── PHASE1_TECHNICAL_REPORT.md
│   ├── ENVIRONMENT.md
│   └── phase2/                  # Phase 2 report, feature dictionary, reproduction guide
├── requirements-phase1.txt
├── requirements-phase2.txt
└── environment.yml
```

The official repository is pinned at commit `8cc3755640e0c2b881a4c56113390a2a989ed2cc`. It remains a separate Git
history and retains its original license. See `THIRD_PARTY_NOTICES.md` before redistributing any official material.

## Clone the project

Clone the private repository and initialize the official submodule in one command:

```bash
git clone --recurse-submodules https://github.com/Nuga-D/TEM-Hackathon-2026.git
cd TEM-Hackathon-2026
```

If the project was cloned without submodules:

```bash
git submodule update --init --recursive
```

Confirm the pinned official revision:

```bash
git -C official rev-parse HEAD
```

The command should print `8cc3755640e0c2b881a4c56113390a2a989ed2cc`.

## Install the environment

Python 3.13.3 was used for the completed analyses. On Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-phase2.txt
```

On macOS or Linux, replace the activation command with `source .venv/bin/activate`. An equivalent Conda
specification is available in `environment.yml`. Phase 2 requires only the pinned scientific Python stack and does
not use a deep-learning framework or GPU.

## Reproduce Phase 1

Run the unchanged official baseline:

```powershell
.\.venv\Scripts\python.exe official\challenges\05-sample-instrument-beam\baseline.py `
  official\challenges\05-sample-instrument-beam\data results\official_baseline_predictions.csv
```

Recreate the Phase 1 audit, extracted tables, and figures:

```powershell
.\.venv\Scripts\python.exe src\phase1_analysis.py
```

The Phase 1 report is `docs/PHASE1_TECHNICAL_REPORT.md`.

## Reproduce Phase 2

Run the modules from the project root in this order:

```powershell
.\.venv\Scripts\python.exe -m src.phase2.validate_registration
.\.venv\Scripts\python.exe -m src.phase2.validate_detector
.\.venv\Scripts\python.exe -m src.phase2.features
.\.venv\Scripts\python.exe -m src.phase2.modeling
.\.venv\Scripts\python.exe -m src.phase2.ablation
.\.venv\Scripts\python.exe -m src.phase2.visualize_phase2
.\.venv\Scripts\python.exe -m src.phase2.verify_phase2
```

Feature extraction is the longest step because it performs stage-constrained subpixel registration for all 90
five-frame cases. Model preprocessing, selection, and tuning remain inside their training folds. Detailed protocol
and output descriptions are in `docs/phase2/REPRODUCIBILITY.md`.

## Verify the completed milestone

The integrity check confirms the case counts, feature schema, development-only out-of-fold predictions,
publication figure formats, clean official submodule, and output checksums:

```powershell
.\.venv\Scripts\python.exe -m src.phase2.verify_phase2
```

Expected boundaries:

- 30 labeled development cases and 60 test cases with blank labels in Phase 2 feature tables.
- Exactly 20 documented case-level physical features.
- No Phase 2 test predictions or inferred test labels.
- Seven publication figure sets exported as PNG, SVG, and PDF.
- Official submodule clean and pinned to the recorded commit.

## Collaboration workflow

Create focused branches from `main`, keep generated scientific changes separate from documentation or tooling
changes, and open a pull request for review. Do not commit credentials, virtual environments, raw microscopy data,
model binaries, local submissions, or final test predictions. Before committing, run:

```bash
git status --short
git diff --check
```

Phase 3 work should begin only after the team agrees on its scope and validation protocol.

## Reproduce the Phase 3A.1 physical audit

On the `phase3a-physics` branch, use the existing Phase 2 environment:

```powershell
.\.venv\Scripts\python.exe -m src.phase3a1.audit_instrument_failures
.\.venv\Scripts\python.exe -m src.phase3a1.write_audit_report
.\.venv\Scripts\python.exe -m src.phase3a1.verify_audit
```

See `results/phase3a1/README.md` and `results/phase3a1/PHASE3A1_PHYSICAL_AUDIT_REPORT.md`.

## Reproduce Phase 3A.2 feature validation

The frozen synthetic optical validation requires Node.js and a local, ignored checkout of TEM-view. It is not added
as a nested repository or redistributed dataset:

```powershell
git clone https://github.com/Advanced-EM/TEM-view.git _external/TEM-view
git -C _external/TEM-view checkout 54f8bba11a448ea0872020695580ede2923d27b8
```

Then run:

```powershell
.\.venv\Scripts\python.exe -m src.phase3a2.synthetic_validation
.\.venv\Scripts\python.exe -m src.phase3a2.document_features
.\.venv\Scripts\python.exe -m src.phase3a2.extract_development
.\.venv\Scripts\python.exe -m src.phase3a2.visualize_phase3a2
.\.venv\Scripts\python.exe -m src.phase3a2.write_report
.\.venv\Scripts\python.exe -m src.phase3a2.validate_features
.\.venv\Scripts\python.exe -m src.phase3a2.verify_phase3a2
```

On first connection, `official/kit/temview_kit` automatically applies its versioned compatibility patches to this
ignored checkout. The already-versioned Phase 3A.2 tables record the exact simulator commit and seeds. See
`results/phase3a2/README.md` and `results/phase3a2/PHASE3A2_FEATURE_DEVELOPMENT_REPORT.md` for the exchange contract,
accepted/rejected features, and scientific limitations. Phase 3A.3 audits and freezes this unchanged interface.

## Verify the frozen Phase 3A physics pipeline

Phase 3A.3 preserves Phase 3A.2 numerical outputs and adds independent end-to-end validation:

```powershell
.\.venv\Scripts\python.exe -m src.phase3a3.validation
.\.venv\Scripts\python.exe -m src.phase3a3.freeze_and_verify
.\.venv\Scripts\python.exe -m src.phase3a3.visualize_phase3a3
.\.venv\Scripts\python.exe -m src.phase3a3.write_reports
.\.venv\Scripts\python.exe -m src.phase3a3.verify_phase3a3
```

The authoritative interface is `results/phase3a3/frozen_feature_schema.json`. Integration instructions are in
`results/phase3a3/PHYSICS_HANDOVER_TO_ML.md`. No official test extraction or prediction is part of this milestone.
