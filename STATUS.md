# Study Status: Empirical vs. Simulated Components and Open Risks

## 1. What Was Empirically Measured (PhysioNet EEGMMIDB)
- **Dataset & Audit (`results/DATA_AUDIT.md`, `results/exclusions.csv`):** All `109` PhysioNet EEGMMIDB subjects (`runs` 4, 6, 8, 10, 12, 14) were downloaded locally (`0` simulated EEG). Four subjects were excluded prior to modeling (`S088`, `S092`, `S100` at `128.0 Hz`; `S104` truncated `R08`, `87` trials), retaining `N = 105` subjects with exact `[0.0, 3.99375] s` (`640`-sample) imagery epochs (`90` trials/subject; `21-24`/class).
- **Development-Set Selection (`N_dev = 32` only, `results/STEP_C_BENCHMARK.md`):** Strict leave-one-run-out (LORO) and cross-subject benchmarks ran across `CSP+LDA`, `RiemTS+LR`, and `EEGNet` (including 4-class and both within-block 2-class pairs), probability calibration (`Brier`, `BSS`, `NLL`, `ECE`, disjoint Dev temperature scaling), and locked `RiemTS+LR` (`within_subject_loro`, `39.62% +/- 14.52%` Dev 4-class accuracy, `22/32` above threshold).
- **One-Shot Held-Out Test Extraction (`N_test = 73`, ZERO filtering, `results/STEP_E_RESULTS.md`):** Locked `RiemTS+LR` was extracted **once** across all `73` held-out subjects (`40.35% +/- 12.08%` 4-class; `55/73` above threshold; `66.64%` L/R fist; `68.74%` fists/feet; per-command error rates `53.35%–65.33%`; excluding `S089` gives `40.42% +/- 12.15%`).

## 2. What Was Only Simulated (Generative Model)
- **Smart-Home Cues, Intents, & Households (`src/bci_study/household_sim.py`):** All 7 environmental cues (`room`, `time_of_day`, `device_states`, `activity`, `light`, `temperature`, `last_command`), household command priors, ambient noise marginals, reliability schedules across 6 scenarios (`stationary_heterogeneous`, `abrupt_drift`, `gradual_drift`, `misleading_cues`, `uniform_cues`, `very_noisy_home`), synthetic decoder-accuracy sweep (`25%–95%`), and display UI mock-up (`fig1b`) are **simulated**.
- **MI Navigation & Independent-Error Draws (`src/bci_study/mi_display_eval.py`):** Display cursor steps draw independently conditioned on the intended action from each subject's $\alpha=0.25$-smoothed empirical $4 \times 4$ LORO confusion matrix across $B_{\text{cm}}=25$ multinomial bootstrap draws.

## 3. Described Only / Not Built or Evaluated (Future Work)
- **Auto-Run Safety Principle:** Reversible, low-risk auto-execution is described in text/mock-up only and **not** evaluated experimentally.
- **Tongue Imagery Cancel:** Absent from EEGMMIDB (`both_fists` used as cancel/undo); unmeasured and deferred to future work.
- **Out-of-Scope Extensions (Not Built):** Hierarchical menu trees, Error-Related Potentials (ErrP), hybrid inputs (gaze/EMG), additional neural architectures, or pretrained EEG foundation models.

## 4. Open Risks & Documented Deviations
1. **Protocol Deviation on Cross-Subject `EEGNet`:** Full 32-fold LOSO (with a Windows multiprocessing deadlock) was computationally prohibitive on our CPU-only hardware, so 8-fold leave-four-subjects-out was used (`28` train / `4` target per fold + `S001` 31-subject LOSO sanity check; `RiemTS+LR` ran full 32-fold LOSO).
2. **Conditional Simulation Scope & Cold-Start Null:** Gains in stationary heterogeneous, abrupt-drift, and misleading-cue homes arise *by simulator construction*; learning tied equal weights under gradual drift/very noisy homes and slightly hurt under uniform cues, while the Dev population cold-start prior yielded no measurable early-trial benefit (`14.776` vs `14.791` presses) and is not claimed as a contribution.
3. **Healthy Cue-Based Offline EEG vs. Deployment:** PhysioNet EEGMMIDB uses 64-channel cue-based wet EEG from healthy subjects, splits fist vs.\ feet classes across separate run blocks (mitigated via within-block pairs), and simulated steps ignore non-stationary fatigue or inter-trial autocorrelation.
4. **Placeholder Paper Title:** Current manuscript title is pending student/mentor team confirmation.
