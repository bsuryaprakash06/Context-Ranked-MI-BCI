# PhysioNet EEGMMIDB Dataset Audit (Step B)

Generated from [01_audit_dataset.py](../scripts/01_audit_dataset.py) and saved artifacts in `results/`:
- [download_status.json](download_status.json)
- [dataset_audit.json](dataset_audit.json)
- [subject_audit.csv](subject_audit.csv)
- [run_audit.csv](run_audit.csv)
- [exclusions.csv](exclusions.csv)
- [subject_splits.json](subject_splits.json)

## 1. Download Verification
- **Source:** PhysioNet EEG Motor Movement/Imagery Database (`eegmmidb` v1.0.0) via `mne.datasets.eegbci.load_data`.
- **Runs fetched:** Imagery runs only (`4, 8, 12` for `left_fist` vs. `right_fist`; `6, 10, 14` for `both_fists` vs. `both_feet`).
- **Download status:** `109 / 109` subjects (`654 / 654` EDF files) downloaded and verified via MNE's SHA256 checksum registry (`0` failures). No simulated EEG was used.

## 2. Signal & Structural Checks Across All 109 Subjects
- **Channel Consistency:** All `654` runs contain exactly `64` EEG channels matching the canonical standardized 64-channel montage (`Fp1`–`O2`).
- **Signal Integrity:** Zero unreadable files, zero `NaN`/`Inf` samples, zero flat/dead channels (`std < 1e-12`), zero unexpected annotation codes (only `T0`, `T1`, `T2`), and physiological RMS amplitudes across all runs (`5–500 µV`).

## 3. Documented Exclusions (`4` Excluded, Final `N = 105`)

| Subject | Exclusion Reason | Observed Details |
| :--- | :--- | :--- |
| `S088` | Sampling rate mismatch (`128.0 Hz` != `160.0 Hz`) | `128.0 Hz` across all 6 runs; `T0 = 1.375 s`, `T1/T2 = 5.125 s`; `114` imagery trials |
| `S092` | Sampling rate mismatch (`128.0 Hz` != `160.0 Hz`) | `128.0 Hz` across all 6 runs; `T0 = 1.375 s`, `T1/T2 = 5.125 s`; `114` imagery trials |
| `S100` | Sampling rate mismatch (`128.0 Hz` != `160.0 Hz`) | `128.0 Hz` across all 6 runs; `T0 = 5.125 s`, `T1/T2 = 5.100–5.125 s`; `72` imagery trials |
| `S104` | Inconsistent trial timing / truncated run | `160.0 Hz`, but `R08` stops at `106.0 s` (vs `123–125 s`), truncating a cue to `2.975 s`; `87` imagery trials |

## 4. Included Subjects (`N = 105`) & Epoch Boundary Finding
- Every one of the `105` included subjects has `160.0 Hz` sampling across all 6 imagery runs, `T0` durations `4.05–4.20 s`, `T1/T2` cue durations `4.00–4.15 s`, and **exact `15` imagery trials per run** (`7` or `8` per class per run).
- **Important epoch-endpoint edge case caught:** Nine included subjects (`S034, S037, S041, S064, S072, S073, S074, S076, S102`) have `123.0 s` runs ending at `t = 122.99375 s`. Using an inclusive `tmax = 4.0 s` (`641` samples) drops `1–6` trailing trials by a single boundary sample (`6.25 ms`, reducing minimum total trials to `84`). Using the half-open 4.0 s window `[0.0, 3.99375] s` (`640` samples = `4.0 s` at `160 Hz`) preserves **all `90` imagery trials** (`21–24` per class; `45` per within-block pair) across every single one of the `105` subjects:
  - `left_fist`: min `21`, max `24`, mean `22.70`
  - `right_fist`: min `21`, max `24`, mean `22.30`
  - `both_fists`: min `21`, max `24`, mean `22.53`
  - `both_feet`: min `21`, max `24`, mean `22.47`
- **Run-paired CV property verified:** Because every included run contains `7–8` `T1` and `7–8` `T2` trials, 3-fold run-paired CV (`Fold 1: {4,6}`, `Fold 2: {8,10}`, `Fold 3: {12,14}`) guarantees `30` test trials and `60` train trials per fold with all 4 classes present in every fold and zero within-run leakage.

## 5. Chance & Exact Binomial Thresholds (`alpha = 0.05`, One-Sided)
- **4-class (`n = 90`, chance `25.0%`):** `>= 30 / 90 = 33.33%` (`p = 0.047284`).
- **Within-block 2-class (`n = 45`, chance `50.0%`):** `>= 29 / 45 = 64.44%` (`p = 0.036227`).

## 6. Locked Subject Split (`MASTER_SEED = 42`, `30% / 70%`)
- **Development set (`N_dev = 32`):** `[1, 3, 5, 8, 19, 22, 25, 26, 28, 29, 34, 38, 39, 46, 47, 51, 56, 57, 62, 70, 71, 76, 79, 80, 81, 82, 84, 86, 99, 102, 103, 109]`
- **Held-out Test set (`N_test = 73`):** Remaining `73` included subjects (held untouched until locked evaluation).
