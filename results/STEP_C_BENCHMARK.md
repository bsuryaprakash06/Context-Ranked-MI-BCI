# Step C Development-Set Selection Results (`N_dev = 32` Development Subjects Only)

> **Scope & Leakage Guarantee:** All numbers below are **development-set selection results** computed strictly on the `32` development subjects ([subject_splits.json](subject_splits.json)). The `73` held-out test subjects remain untouched. Per-subject models use strict leave-one-run-out (LORO) cross-validation (no random trial splits). Cross-subject `RiemTS+LR` uses full 32-fold Leave-One-Subject-Out (LOSO) with target Riemannian re-centering on disjoint `cal_idx` runs; cross-subject `EEGNet` uses `8`-fold Leave-4-Subjects-Out (`28` train / `4` target Dev subjects per fold, fine-tuned strictly on target `cal_idx`; a full 31-subject LOSO check on `S001` is also cached and did **not** match 8-fold (`4class` zero-shot `18.89%` vs. `34.44%`; fine-tuned `22.22%` vs. `28.89%`); full 32-fold x 3-task LOSO EEGNet was slow on our CPU-only laptop (a rough estimate was several hours), so 8-fold leave-four-subjects-out was used). Within-subject `EEGNet` was trained from scratch on `60` 4-class (`30` 2-class) trials per LORO fold and tuned on `S001` only.

- **Chance & Binomial Thresholds:** `4-class` chance = `25.00%` (`>= 30/90 = 33.33%`, exact binomial `p = 0.047284`; uniform Brier = `0.750`); within-block `2-class` chance = `50.00%` (`>= 29/45 = 64.44%`, exact binomial `p = 0.036227`; uniform Brier = `0.500`).
- **SD Precision Check:** In `step_c_dev_per_subject.csv`, 4-class Within-LORO `RiemTS+LR` SD = `14.5163%` and `CSP+LDA` SD = `14.5166%` (genuine rounding match at `14.52%`).

## 1. Development-Set Selection Results — Four-Class MI (`left_fist`, `right_fist`, `both_fists`, `both_feet`)

| Regime | Decoder | Acc Mean +/- SD | 95% Boot CI | Median (IQR) | Sig. ($p<0.05$) | Cal. Brier (BSS) / NLL / ECE (Pooled) | Global $T$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Within LORO | `RiemTS+LR` | `39.62% +/- 14.52%` | `[34.83%, 44.72%]` | `36.67%` (`16.94%`) | `22/32 (68.8%)` | `0.718` (`+0.043`) / `1.333` / `0.134` (`0.044`) | `2.32` |
| Within LORO | `CSP+LDA` | `34.03% +/- 14.52%` | `[29.20%, 39.10%]` | `33.89%` (`18.89%`) | `17/32 (53.1%)` | `0.743` (`+0.009`) / `1.374` / `0.119` (`0.050`) | `27.45` |
| Within LORO | `EEGNet` | `29.17% +/- 9.63%` | `[26.08%, 32.57%]` | `27.78%` (`9.17%`) | `8/32 (25.0%)` | `0.747` (`+0.005`) / `1.380` / `0.072` (`0.011`) | `4.27` |
| Cross-Subject | `RiemTS+LR_CrossCal` | `37.36% +/- 11.38%` | `[33.65%, 41.36%]` | `36.67%` (`16.39%`) | `19/32 (59.4%)` | `0.706` (`+0.058`) / `1.306` / `0.112` (`0.033`) | `2.30` |
| Cross-Subject | `RiemTS+LR_CrossRecenter` | `35.45% +/- 9.37%` | `[32.39%, 38.68%]` | `35.56%` (`14.72%`) | `19/32 (59.4%)` | `0.720` (`+0.040`) / `1.331` / `0.091` (`0.014`) | `8.72` |
| Cross-Subject | `EEGNet_CrossFinetuned` | `30.87% +/- 6.74%` | `[28.51%, 33.16%]` | `31.11%` (`5.83%`) | `14/32 (43.8%)` | `0.739` (`+0.014`) / `1.366` / `0.066` (`0.007`) | `0.43` |
| Cross-Subject | `EEGNet_CrossZeroShot` | `29.97% +/- 6.17%` | `[27.85%, 32.08%]` | `31.67%` (`8.33%`) | `12/32 (37.5%)` | `0.744` (`+0.008`) / `1.374` / `0.063` (`0.006`) | `0.52` |

## 2. Development-Set Selection Results — Within-Block Two-Class Controls (`lr_2class`, `ff_2class`)

Because `left_fist`/`right_fist` (`4, 8, 12`) and `both_fists`/`both_feet` (`6, 10, 14`) originate from separate runs, 4-class accuracies partly reflect cross-run baseline shifts. Within-block LORO isolates pure motor imagery:

| Task | Regime | Decoder | Acc Mean +/- SD | 95% Boot CI | Median (IQR) | Sig. ($p<0.05$) | Cal. Brier (BSS) / NLL / ECE (Pooled) | Global $T$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `lr_2class` | Within LORO | `RiemTS+LR` | `66.88% +/- 15.14%` | `[61.81%, 72.08%]` | `66.67%` (`25.00%`) | `18/32 (56.2%)` | `0.440` (`+0.119`) / `0.636` / `0.153` (`0.040`) | `1.19` |
| `lr_2class` | Within LORO | `CSP+LDA` | `61.74% +/- 14.12%` | `[57.08%, 66.81%]` | `57.78%` (`18.33%`) | `12/32 (37.5%)` | `0.457` (`+0.086`) / `0.650` / `0.131` (`0.022`) | `10.57` |
| `lr_2class` | Within LORO | `EEGNet` | `54.58% +/- 8.29%` | `[51.74%, 57.43%]` | `53.33%` (`10.00%`) | `4/32 (12.5%)` | `0.494` (`+0.012`) / `0.687` / `0.071` (`0.007`) | `1.28` |
| `lr_2class` | Cross-Subject | `RiemTS+LR_CrossCal` | `63.40% +/- 15.38%` | `[58.33%, 68.75%]` | `60.00%` (`19.44%`) | `14/32 (43.8%)` | `0.434` (`+0.133`) / `0.621` / `0.143` (`0.050`) | `1.45` |
| `lr_2class` | Cross-Subject | `RiemTS+LR_CrossRecenter` | `61.04% +/- 13.43%` | `[56.53%, 65.69%]` | `57.78%` (`18.33%`) | `12/32 (37.5%)` | `0.455` (`+0.089`) / `0.646` / `0.122` (`0.030`) | `5.87` |
| `lr_2class` | Cross-Subject | `EEGNet_CrossFinetuned` | `56.04% +/- 9.64%` | `[52.78%, 59.44%]` | `55.56%` (`12.22%`) | `7/32 (21.9%)` | `0.489` (`+0.023`) / `0.682` / `0.095` (`0.004`) | `0.42` |
| `lr_2class` | Cross-Subject | `EEGNet_CrossZeroShot` | `55.76% +/- 9.73%` | `[52.50%, 59.24%]` | `54.44%` (`8.89%`) | `7/32 (21.9%)` | `0.490` (`+0.021`) / `0.683` / `0.098` (`0.007`) | `0.41` |
| `ff_2class` | Within LORO | `RiemTS+LR` | `71.32% +/- 15.57%` | `[66.11%, 76.60%]` | `71.11%` (`27.22%`) | `20/32 (62.5%)` | `0.382` (`+0.237`) / `0.560` / `0.143` (`0.020`) | `0.81` |
| `ff_2class` | Within LORO | `CSP+LDA` | `67.71% +/- 15.93%` | `[62.43%, 73.26%]` | `64.44%` (`23.33%`) | `18/32 (56.2%)` | `0.399` (`+0.203`) / `0.582` / `0.131` (`0.023`) | `6.12` |
| `ff_2class` | Within LORO | `EEGNet` | `59.38% +/- 10.83%` | `[55.83%, 63.13%]` | `57.78%` (`13.89%`) | `11/32 (34.4%)` | `0.472` (`+0.056`) / `0.663` / `0.096` (`0.010`) | `0.86` |
| `ff_2class` | Cross-Subject | `RiemTS+LR_CrossCal` | `63.12% +/- 14.06%` | `[58.47%, 67.92%]` | `62.22%` (`21.11%`) | `14/32 (43.8%)` | `0.419` (`+0.162`) / `0.600` / `0.141` (`0.066`) | `1.25` |
| `ff_2class` | Cross-Subject | `RiemTS+LR_CrossRecenter` | `58.96% +/- 11.43%` | `[55.14%, 62.92%]` | `60.00%` (`13.89%`) | `10/32 (31.2%)` | `0.472` (`+0.057`) / `0.664` / `0.125` (`0.027`) | `7.01` |
| `ff_2class` | Cross-Subject | `EEGNet_CrossFinetuned` | `54.10% +/- 7.71%` | `[51.60%, 56.81%]` | `53.33%` (`11.11%`) | `3/32 (9.4%)` | `0.493` (`+0.013`) / `0.687` / `0.075` (`0.005`) | `0.58` |
| `ff_2class` | Cross-Subject | `EEGNet_CrossZeroShot` | `51.81% +/- 9.32%` | `[48.68%, 55.00%]` | `51.11%` (`10.00%`) | `4/32 (12.5%)` | `0.499` (`+0.002`) / `0.692` / `0.078` (`0.002`) | `1.26` |

## 3. Calibration & Paired Statistical Comparisons (`N_dev = 32`, Wilcoxon + Holm)

**Calibration Note:** Uncalibrated `CSP+LDA` logits were severely overconfident on 60 training trials (`raw NLL = 4.009`, `raw Brier = 0.971`, `BSS = -0.295`); disjoint Dev-LOSO scalar temperature scaling (`T = 27.45`) brought 4-class `CSP+LDA` NLL down to `1.374` (`BSS = +0.009`). `RiemTS+LR` (`C = 0.05`) achieved balanced calibration with modest Dev scalar scaling (`T = 2.32`, `pooled ECE = 0.044`, `BSS = +0.043`), whereas cross-subject `RiemTS+LR_CrossCal` lowered 4-class variance via 50/50 shrinkage (`BSS = +0.058`) at an accuracy cost (`37.36%` vs `39.62%`).

### Within-Subject LORO Contrasts (from [step_c_dev_comparisons.csv](step_c_dev_comparisons.csv))
- `4class` `accuracy` | `RiemTS+LR` (`0.3962`) vs `CSP+LDA` (`0.3403`): `diff = +0.0559`, $d_z = 0.51$, $r_{\text{rb}} = 0.52$, `p_raw = 1.095e-02`, **`p_holm = 2.191e-02`**
- `4class` `accuracy` | `RiemTS+LR` (`0.3962`) vs `EEGNet` (`0.2917`): `diff = +0.1045`, $d_z = 1.01$, $r_{\text{rb}} = 0.84$, `p_raw = 4.002e-05`, **`p_holm = 1.201e-04`**
- `4class` `accuracy` | `CSP+LDA` (`0.3403`) vs `EEGNet` (`0.2917`): `diff = +0.0486`, $d_z = 0.39$, $r_{\text{rb}} = 0.39$, `p_raw = 5.726e-02`, **`p_holm = 5.726e-02`**
- `4class` `brier_dev_loso_temp` | `RiemTS+LR` (`0.7180`) vs `CSP+LDA` (`0.7432`): `diff = -0.0253`, $d_z = -0.43$, $r_{\text{rb}} = -0.53$, `p_raw = 8.284e-03`, **`p_holm = 2.485e-02`**
- `4class` `brier_dev_loso_temp` | `RiemTS+LR` (`0.7180`) vs `EEGNet` (`0.7466`): `diff = -0.0287`, $d_z = -0.44$, $r_{\text{rb}} = -0.50$, `p_raw = 1.323e-02`, **`p_holm = 2.646e-02`**
- `4class` `brier_dev_loso_temp` | `CSP+LDA` (`0.7432`) vs `EEGNet` (`0.7466`): `diff = -0.0034`, $d_z = -0.11$, $r_{\text{rb}} = -0.07$, `p_raw = 7.468e-01`, **`p_holm = 7.468e-01`**
- `4class` `logloss_dev_loso_temp` | `RiemTS+LR` (`1.3330`) vs `CSP+LDA` (`1.3744`): `diff = -0.0415`, $d_z = -0.34$, $r_{\text{rb}} = -0.49$, `p_raw = 1.480e-02`, **`p_holm = 4.441e-02`**
- `4class` `logloss_dev_loso_temp` | `RiemTS+LR` (`1.3330`) vs `EEGNet` (`1.3802`): `diff = -0.0472`, $d_z = -0.36$, $r_{\text{rb}} = -0.47$, `p_raw = 1.843e-02`, **`p_holm = 4.441e-02`**
- `4class` `logloss_dev_loso_temp` | `CSP+LDA` (`1.3744`) vs `EEGNet` (`1.3802`): `diff = -0.0058`, $d_z = -0.09$, $r_{\text{rb}} = -0.06$, `p_raw = 7.750e-01`, **`p_holm = 7.750e-01`**

### Cross-Regime Contrasts (`RiemTS+LR Within LORO` vs Cross-Subject, from [step_c_dev_cross_comparisons.csv](step_c_dev_cross_comparisons.csv))
- `4class` `accuracy` | `RiemTS+LR_WithinLORO` (`0.3962`) vs `RiemTS+LR_CrossRecenter` (`0.3545`): `diff = +0.0417`, $d_z = 0.36$, $r_{\text{rb}} = 0.38$, `p_raw = 6.395e-02`, **`p_holm = 1.279e-01`**
- `4class` `accuracy` | `RiemTS+LR_WithinLORO` (`0.3962`) vs `RiemTS+LR_CrossCal` (`0.3736`): `diff = +0.0226`, $d_z = 0.22$, $r_{\text{rb}} = 0.25$, `p_raw = 2.135e-01`, **`p_holm = 2.135e-01`**
- `4class` `accuracy` | `RiemTS+LR_WithinLORO` (`0.3962`) vs `EEGNet_CrossFinetuned` (`0.3087`): `diff = +0.0875`, $d_z = 0.55$, $r_{\text{rb}} = 0.59$, `p_raw = 3.961e-03`, **`p_holm = 1.584e-02`**
- `4class` `accuracy` | `RiemTS+LR_CrossCal` (`0.3736`) vs `EEGNet_CrossFinetuned` (`0.3087`): `diff = +0.0649`, $d_z = 0.53$, $r_{\text{rb}} = 0.55$, `p_raw = 6.141e-03`, **`p_holm = 1.842e-02`**
- `4class` `brier_dev_loso_temp` | `RiemTS+LR_WithinLORO` (`0.7180`) vs `RiemTS+LR_CrossRecenter` (`0.7200`): `diff = -0.0021`, $d_z = -0.04$, $r_{\text{rb}} = -0.14$, `p_raw = 5.000e-01`, **`p_holm = 5.000e-01`**
- `4class` `brier_dev_loso_temp` | `RiemTS+LR_WithinLORO` (`0.7180`) vs `RiemTS+LR_CrossCal` (`0.7062`): `diff = +0.0118`, $d_z = 0.35$, $r_{\text{rb}} = 0.30$, `p_raw = 1.438e-01`, **`p_holm = 3.193e-01`**
- `4class` `brier_dev_loso_temp` | `RiemTS+LR_WithinLORO` (`0.7180`) vs `EEGNet_CrossFinetuned` (`0.7391`): `diff = -0.0212`, $d_z = -0.26$, $r_{\text{rb}} = -0.33$, `p_raw = 1.064e-01`, **`p_holm = 3.193e-01`**
- `4class` `brier_dev_loso_temp` | `RiemTS+LR_CrossCal` (`0.7062`) vs `EEGNet_CrossFinetuned` (`0.7391`): `diff = -0.0330`, $d_z = -0.47$, $r_{\text{rb}} = -0.48$, `p_raw = 1.565e-02`, **`p_holm = 6.259e-02`**

---

## 4. Diagnostics Summary ('What Did Not Work')

1. **Small-Sample Within-Subject `EEGNet` (`60` / `30` train trials per fold):** Even after raising `batch_norm_momentum` from `0.01` to `0.1` (`kernel_length=64`, `lr=3e-3`, `60` epochs, tuned on `S001` only), training from scratch yielded `29.17%` (`8/32` sig). In cross-subject pretraining (`28` Dev subjects -> `4` held-out targets per fold, `20` fine-tuning epochs on `cal_idx`), full-network fine-tuning vs zero-shot is reported in Table 1 above.
2. **Cross-Subject vs. Within-Subject `RiemTS+LR`:** Full 32-fold LOSO Riemannian re-centering (`RiemTS+LR_CrossRecenter`) reached `35.45%`, and 50/50 calibration (`RiemTS+LR_CrossCal`) reached `37.36%` with lower variance (`BSS = +0.058`) but lower 4-class and within-block 2-class accuracy than `RiemTS+LR` Within-Subject LORO.

## 5. Locked Step C Selection: `RiemTS+LR` (`within_subject_loro`)

- Locked in [step_c_locked_decoder.json](step_c_locked_decoder.json): **`RiemTS+LR`** under **`within_subject_loro`** achieves the highest 4-class Dev accuracy (`39.62%`, `22/32` sig), within-block 2-class accuracy (`66.88%` L/R, `71.32%` fists/feet), positive Brier skill (`+0.043`), and fast deterministic LORO extraction for `N_test = 73`.
