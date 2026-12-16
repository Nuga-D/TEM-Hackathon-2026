# TEM-view Hackathon 2026: Sample, Instrument or Beam?

This private collaboration repository contains the completed Phase 1 audit and Phase 2 physics-guided modeling work
for TEM-view Hackathon Challenge 5, “Distinguishing Real Features from Artifacts — Sample, Instrument or Beam?”

The current milestone is **Phase 2 complete**. It includes the unchanged official baseline audit, noise-aware
registration and detector persistence, 20 interpretable physical features, transparent rules, classical machine
learning validation, ablations, publication figures, and technical reports. It does not contain Phase 3 methods or
final competition predictions.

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
│   └── phase2/                  # Registration, detector, features, models, validation
├── notebooks/                   # Project notebook index; official starter stays in submodule
├── results/                     # Versioned Phase 1 and Phase 2 tables and metrics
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
