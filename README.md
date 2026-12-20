# Online Cue-Reliability Learning for Context-Ranked Motor-Imagery Displays

Reproducible codebase and IEEE-style conference manuscript studying online per-cue reliability learning for smart-home motor-imagery (MI) displays, evaluated using empirical out-of-fold EEGMMIDB decoder confusion matrices and simulated household environments.

## Authors & Affiliation
Anand K, Charukesh S, Surya Prakash B, Dr. N. S. Gowri Ganesh, Dr. P. Muthuvel  
Saveetha Engineering College, Chennai, India

## Dataset License & Attribution (PhysioNet EEGMMIDB)
This repository does **not** redistribute raw EDF EEG files or `.npz` trial caches. Raw EEG recordings are fetched locally via MNE from the **PhysioNet EEG Motor Movement/Imagery Database (`eegmmidb` v1.0.0)** (<https://physionet.org/content/eegmmidb/1.0.0/>), distributed under the **Open Data Commons Attribution License v1.0 (ODC-By 1.0)** (<https://opendatacommons.org/licenses/by/1.0/>). Derived tables, splits, and decoder summary metrics under [`results/`](results/README.md) carry the same ODC-By 1.0 attribution notice. Users reproducing this study must attribute the dataset creators and host platform by citing Schalk et al. (2004, *IEEE Trans. Biomed. Eng.* `51(6):1034-1043`, <https://www.bci2000.org>) and Goldberger et al. (2000, *Circulation* `101(23):e215-e220`).

Code in this repository is released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for software citation metadata and [STATUS.md](STATUS.md) for what was measured empirically versus simulated.

## What Is Excluded From Version Control (`.gitignore`)
- Raw EEG recordings and MNE downloads (`data/`, `mne_data/`).
- Intermediate `.npz` arrays and subject-level decoder caches (`*.npz`, `results/step_c_dev_cache/`, `results/step_c_dev_cross_cache/`, `results/step_e_test_cache/`).
- Downloaded `Tectonic` binaries (`tools/*.exe`, `tools/*.zip`, `tools/*.tar.gz`; only `tools/tectonic-version.txt` is tracked).
- Third-party downloaded article PDFs/full texts, verification JSONs containing publisher abstracts, and overlap-check folders (`earlier_docs/`, `research_workspace/`, `research_gaps/`, `results/literature_sources/`). The public repository retains only the metadata-only ledger [`results/literature_verification.csv`](results/literature_verification.csv).
- Note on manuscript files: Manuscript `.tex` and `.pdf` files are not included in this repository.

## About `PLAN.md`
[`PLAN.md`](PLAN.md) was written at project start as the study plan and experimental protocol (hypotheses, metrics, splits, exclusion rules, simulator scenarios, and statistical tests; stored in this repository rather than an external registry) and is retained unmodified for provenance:
- It refers to files and folders that are not included in this repository (`CLAUDE.md`, `tools/`, `research_workspace/`, and `earlier_docs/`).
- It contains notes and approval-stop markers from the AI-assisted development workflow (e.g., `TODO` title note and `Step A`–`Step H` checkpoints).
- The statement at line 123 regarding full 32-fold × 3-task cross-subject `EEGNet` LOSO runtime (`exceeds 3 h on CPU`) was an unmeasured expectation rather than a logged timing measurement; see [STATUS.md](STATUS.md) and [results/STEP_C_BENCHMARK.md](results/STEP_C_BENCHMARK.md) for the updated qualitative wording.

## Implementation & Run-Provenance Notes
- **Fixed Menu Order:** `get_commands(12)` in `src/bci_study/household_sim.py` sorts items alphabetically: `AC/Fan Off`, `AC/Fan On`, `Away`, `Comfort`, `Dim Lights`, `Lights Off`, `Lights On`, `Lock Doors`, `Media Toggle`, `Sleep`, `Temp Down`, `Temp Up` (`Sleep` is row 9 / item 10).
- **Held-Out Script Behavior:** `scripts/05_step_e_extract_test_decoder.py` stops if `results/step_e_test_decoder_oof.npz` already exists (and asserts all `73` held-out subjects with no filtering); `scripts/06_step_e_run_test_eval.py` overwrites summary CSV/JSON files if re-run.
- **Like-for-Like ECE Output:** `scripts/05b_compute_pooled_ece.py` writes `results/step_e_ece_comparison.json` with both pooled (`0.044` dev, `0.042` test) and per-subject mean (`0.134` dev, `0.117` test) 4-class ECE.

## Setup & Pinned Tools

### 1. Python Environment (Pinned Dependencies)
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements-lock.txt
```
> **Dependency License Note:** Code authored in this repository is MIT-licensed ([LICENSE](LICENSE)). Installing `requirements-lock.txt` fetches third-party Python dependencies from PyPI rather than bundling them here; among the locked packages, `pycountry==26.2.16` (pulled in transitively via `moabb==1.7.2`) is distributed under `LGPL-2.1` (`LGPL-2.1-only`) and `certifi==2026.11.20` is distributed under `MPL-2.0`. (`scripts/03b_extract_oa_fulltexts.py` also imports `pypdf`, an optional extraction dependency not pinned in `requirements-lock.txt`.)

### 2. Pinned LaTeX Compiler (`Tectonic 0.17.0` in `tools/`)
Check `tools/tectonic-version.txt`, then download and extract the pinned Windows binary into `tools/`:
```powershell
New-Item -ItemType Directory -Force -Path tools | Out-Null
Invoke-WebRequest -Uri "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.17.0/tectonic-0.17.0-x86_64-pc-windows-msvc.zip" -OutFile "tools\tectonic-0.17.0-x86_64-pc-windows-msvc.zip"
.\.venv\Scripts\python.exe -c "import zipfile; zipfile.ZipFile('tools/tectonic-0.17.0-x86_64-pc-windows-msvc.zip').extractall('tools')"
.\tools\tectonic.exe --version
```

## Full Reproduction Pipeline

```powershell
# 0. Unit tests (data audit, splits, decoders, cross-subject smoke, context engine & display)
.\.venv\Scripts\pytest.exe tests\

# 1. Step B: Download PhysioNet EEGMMIDB (runs 4,6,8,10,12,14) & audit N=109 -> N=105
.\.venv\Scripts\python.exe scripts\00_download_eegmmidb.py
.\.venv\Scripts\python.exe scripts\01_audit_dataset.py

# 2. Step C: Benchmark candidate decoders on Dev set ONLY (N_dev=32) & lock winner
.\.venv\Scripts\python.exe scripts\02_benchmark_dev_decoders.py
.\.venv\Scripts\python.exe scripts\02b_benchmark_dev_cross_subject.py --eegnet-group-folds 8 --eegnet-threads 8
.\.venv\Scripts\python.exe scripts\02c_finalize_step_c.py

# 3. Step D: Verify literature DOIs/metadata & fetch OA full texts locally
#    (Requires CONTACT_EMAIL env var for API User-Agent; outputs are gitignored locally)
$env:CONTACT_EMAIL = "you@example.com"
.\.venv\Scripts\python.exe scripts\03_fetch_and_verify_literature.py
.\.venv\Scripts\python.exe scripts\03b_extract_oa_fulltexts.py

# 4. Step E: Tune & freeze Dev parameters, then evaluate Held-Out Test (N_test=73) ONCE
.\.venv\Scripts\python.exe scripts\04_step_e_dev_tune.py
.\.venv\Scripts\python.exe scripts\05_step_e_extract_test_decoder.py
.\.venv\Scripts\python.exe scripts\05b_compute_pooled_ece.py
.\.venv\Scripts\python.exe scripts\06_step_e_run_test_eval.py
.\.venv\Scripts\python.exe scripts\07_step_e_write_report.py
.\.venv\Scripts\python.exe scripts\07b_compute_subject_wins.py

# 5. Steps F-H: Generate figures (manuscript build & check require paper/main.tex)
.\.venv\Scripts\python.exe scripts\08_generate_figures.py
# When paper/main.tex is present locally:
# .\tools\tectonic.exe paper\main.tex
# .\.venv\Scripts\python.exe scripts\09_verify_paper.py
```

*(Note on Step 3, Step 5, & `scripts/09_verify_paper.py` in this repository: `03_fetch_and_verify_literature.py` regenerates local gitignored `results/literature_sources/verified_sources.json` for 25 API-verified entries and requires `CONTACT_EMAIL`, after which `03b_extract_oa_fulltexts.py` extracts open-access PDFs locally; tracked [`results/literature_verification.csv`](results/literature_verification.csv) summarizes metadata across all 29 BibTeX entries including 4 supplementary records checked offline. Because manuscript `.tex` and `.pdf` files are not included in this repository, [`scripts/09_verify_paper.py`](scripts/09_verify_paper.py) **requires `paper/main.tex` to run** and is retained in `scripts/` for transparency rather than removed—running it without restoring `paper/main.tex` fails with `FileNotFoundError`, and running `tectonic` likewise requires `paper/main.tex`.)*

## Reproducing Every Paper Table and Figure Directly

| Paper Element | Command(s) Required (Assuming Cached Outputs or Steps 1--4 Above) | Source Artifact(s) in `results/` & `paper/figures/` |
| :--- | :--- | :--- |
| **Table I** (Closest Prior Work) | `$env:CONTACT_EMAIL="you@example.com"; .\.venv\Scripts\python.exe scripts\03_fetch_and_verify_literature.py; .\.venv\Scripts\python.exe scripts\03b_extract_oa_fulltexts.py` | `related_work.md`, `results/literature_verification.csv` (local JSONs regenerated gitignored) |
| **Table II** (Held-Out Scenarios, $N=73$) | `scripts\06_step_e_run_test_eval.py` then `scripts\07b_compute_subject_wins.py` | `results/step_e_test_summary.json`, `results/step_e_subject_win_counts.csv` |
| **Fig. 1** (Architecture & Display Mock-Up) | `.\.venv\Scripts\python.exe scripts\08_generate_figures.py` | `paper/figures/fig1_architecture_mockup.{pdf,png}` |
| **Fig. 2** (Dev Selection & Test Confusion) | `scripts\02_benchmark_dev_decoders.py`, `02b`, `05`, then `scripts\08_generate_figures.py` | `results/step_c_dev_*.json`, `results/step_e_test_decoder_summary.json`, `fig2_decoder_benchmark.{pdf,png}` |
| **Fig. 3** (Presses vs. Decoder Accuracy) | `scripts\06_step_e_run_test_eval.py`, then `scripts\08_generate_figures.py` | `results/step_e_test_per_subject.csv`, `results/step_e_synthetic_accuracy_sweep.csv`, `fig3_presses_vs_accuracy.{pdf,png}` |
| **Fig. 4** (Scenarios & Learning Curves) | `scripts\06_step_e_run_test_eval.py`, then `scripts\08_generate_figures.py` | `results/step_e_test_summary.json`, `results/step_e_test_learning_curves.csv`, `fig4_scenarios_learning_curves.{pdf,png}` |
| **Fig. 5** (Simulator Sensitivity Sweeps) | `scripts\06_step_e_run_test_eval.py`, then `scripts\08_generate_figures.py` | `results/step_e_sensitivity_sweeps.csv`, `fig5_sensitivity_sweeps.{pdf,png}` |
| **PDF + Verification Audit** | `.\tools\tectonic.exe paper\main.tex` & `.\.venv\Scripts\python.exe scripts\09_verify_paper.py` *(requires withheld `paper/main.tex`)* | `paper/main.tex` / `paper/main.pdf` *(withheld here)*, `results/step_h_paper_verification.json` |
