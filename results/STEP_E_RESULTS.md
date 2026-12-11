# Step E Evaluation Report (`N_test = 73` Held-Out Test Subjects)

> **Disclosure & Scope:** Empirical EEG decoder confusion matrices (`N_test = 73`, keeping ALL test subjects with no low-performer filtering) come from locked `RiemTS+LR` Within-Subject LORO runs on PhysioNet EEGMMIDB. All household contexts, cues, and reliability trajectories are **simulated** under the documented generative model and evaluated strictly **once** under Dev-frozen hyperparameters (`alpha = 0.25`, `learning_rate = 0.12`, `budget = 25`, `menu_size = 12`). Simulated navigation assumes **independent errors** conditioned on the current intended command.

## 1. Held-Out Test MI Decoder Performance (`N_test = 73`, Locked `RiemTS+LR`)

- **Chance Baselines & Exact Binomial Thresholds:** `25.00%` for 4-class (`>= 30/90 = 33.33%`, `p = 0.047284`); `50.00%` for within-block 2-class (`>= 29/45 = 64.44%`, `p = 0.036227`).

| Task | Acc Mean +/- SD | 95% Boot CI | Median (IQR) [Min, Max] | Excl. `S089` ($N=72$) | Sig. Subjects ($p<0.05$) | Calibrated Brier (Skill) / NLL / ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `4class` | `40.35% +/- 12.08%` | `[37.66%, 43.11%]` | `38.89%` (`13.33%`) `[15.56%, 71.11%]` | `40.42% +/- 12.15%` | `55/73 (75.3%)` | `0.706` (`+0.059`) / `1.305` / `0.117` |
| `lr_2class` | `66.64% +/- 13.74%` | `[63.56%, 69.80%]` | `64.44%` (`17.78%`) `[40.00%, 100.00%]` | `66.73% +/- 13.81%` | `39/73 (53.4%)` | `0.429` (`+0.141`) / `0.619` / `0.137` |
| `ff_2class` | `68.74% +/- 14.68%` | `[65.51%, 72.05%]` | `66.67%` (`20.00%`) `[37.78%, 100.00%]` | `68.83% +/- 14.76%` | `44/73 (60.3%)` | `0.402` (`+0.195`) / `0.593` / `0.142` |

### Per-Class Held-Out Error Rates (`1 - Recall`, `N_test = 73`)

| Class (`Display Action`) | Error Mean +/- SD | 95% Boot CI | Median (IQR) |
| :--- | :---: | :---: | :---: |
| `left_fist` (`Up`) | `62.94% +/- 16.38%` | `[59.17%, 66.67%]` | `63.64%` (`20.55%`) |
| `right_fist` (`Down`) | `65.33% +/- 16.44%` | `[61.64%, 69.14%]` | `66.67%` (`26.09%`) |
| `both_fists` (`Cancel/Undo`) | `57.70% +/- 17.64%` | `[53.69%, 61.67%]` | `60.87%` (`23.73%`) |
| `both_feet` (`Select`) | `53.35% +/- 22.17%` | `[48.32%, 58.33%]` | `52.17%` (`32.30%`) |

Pooled Held-Out Test Confusion Matrix (`73 x 90 = 6,570` trials, row-normalized `%`):
- `left_fist`: `[37.1, 13.2, 28.6, 21.1]`
- `right_fist`: `[16.4, 34.9, 27.5, 21.1]`
- `both_fists`: `[21.5, 19.6, 42.5, 16.4]`
- `both_feet`: `[18.1, 16.4, 18.7, 46.8]`

---

## 2. Primary & Secondary Display Evaluation Across Simulated Scenarios (`N_test = 73`)

| Scenario | Strategy | Capped Presses Mean +/- SD (95% CI) | Excl. `S089` | Completed Presses | Completion Rate | Wrong Executions | Mean Target Rank |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `stationary_heterogeneous` | `fixed_menu` | `19.767 +/- 3.293` `[19.008, 20.501]` | `19.742` | `10.657` | `37.5%` | `3.757` | `6.47` |
| `stationary_heterogeneous` | `device_state_only` | `16.760 +/- 3.504` `[15.955, 17.542]` | `16.706` | `8.465` | `50.2%` | `3.157` | `4.77` |
| `stationary_heterogeneous` | `fixed_equal_weights` | `15.300 +/- 3.739` `[14.443, 16.131]` | `15.243` | `7.850` | `56.8%` | `2.876` | `3.87` |
| `stationary_heterogeneous` | `learned_multi_cue` | `13.909 +/- 3.924` `[13.028, 14.800]` | `13.871` | `7.142` | `61.9%` | `2.556` | `3.34` |
| `stationary_heterogeneous` | `oracle` | `12.586 +/- 4.003` `[11.694, 13.504]` | `12.560` | `6.530` | `66.9%` | `2.239` | `2.82` |
| `abrupt_drift` | `fixed_menu` | `19.737 +/- 3.407` `[18.959, 20.482]` | `19.704` | `10.562` | `37.6%` | `3.710` | `6.51` |
| `abrupt_drift` | `device_state_only` | `17.439 +/- 3.535` `[16.639, 18.233]` | `17.415` | `8.883` | `47.4%` | `3.296` | `5.13` |
| `abrupt_drift` | `fixed_equal_weights` | `14.690 +/- 4.049` `[13.769, 15.598]` | `14.658` | `7.475` | `58.7%` | `2.701` | `3.63` |
| `abrupt_drift` | `learned_multi_cue` | `13.875 +/- 4.473` `[12.857, 14.889]` | `13.855` | `6.933` | `61.2%` | `2.598` | `3.38` |
| `abrupt_drift` | `oracle` | `11.571 +/- 4.152` `[10.645, 12.519]` | `11.547` | `6.096` | `70.5%` | `2.013` | `2.47` |
| `gradual_drift` | `fixed_menu` | `19.819 +/- 3.099` `[19.104, 20.510]` | `19.784` | `10.624` | `37.2%` | `3.748` | `6.53` |
| `gradual_drift` | `device_state_only` | `17.434 +/- 3.341` `[16.678, 18.185]` | `17.396` | `8.785` | `47.3%` | `3.277` | `5.17` |
| `gradual_drift` | `fixed_equal_weights` | `13.970 +/- 3.882` `[13.103, 14.852]` | `13.958` | `7.224` | `61.9%` | `2.533` | `3.38` |
| `gradual_drift` | `learned_multi_cue` | `13.984 +/- 3.841` `[13.122, 14.845]` | `13.960` | `7.146` | `61.5%` | `2.529` | `3.44` |
| `gradual_drift` | `oracle` | `12.308 +/- 3.997` `[11.421, 13.218]` | `12.283` | `6.438` | `67.9%` | `2.145` | `2.79` |
| `misleading_cues` | `fixed_menu` | `19.826 +/- 3.353` `[19.050, 20.566]` | `19.800` | `10.764` | `37.0%` | `3.811` | `6.48` |
| `misleading_cues` | `device_state_only` | `17.093 +/- 3.448` `[16.313, 17.867]` | `17.064` | `8.628` | `48.8%` | `3.193` | `4.95` |
| `misleading_cues` | `fixed_equal_weights` | `17.171 +/- 3.687` `[16.315, 18.003]` | `17.138` | `8.880` | `49.0%` | `3.269` | `4.79` |
| `misleading_cues` | `learned_multi_cue` | `14.170 +/- 3.920` `[13.289, 15.058]` | `14.153` | `7.304` | `61.0%` | `2.595` | `3.48` |
| `misleading_cues` | `oracle` | `12.132 +/- 3.946` `[11.247, 13.024]` | `12.135` | `6.347` | `68.5%` | `2.126` | `2.67` |
| `uniform_cues` | `fixed_menu` | `19.863 +/- 3.439` `[19.071, 20.628]` | `19.816` | `10.456` | `36.3%` | `3.798` | `6.64` |
| `uniform_cues` | `device_state_only` | `16.764 +/- 3.523` `[15.960, 17.556]` | `16.731` | `8.534` | `50.4%` | `3.139` | `4.77` |
| `uniform_cues` | `fixed_equal_weights` | `12.250 +/- 4.022` `[11.331, 13.154]` | `12.241` | `6.370` | `68.0%` | `2.183` | `2.69` |
| `uniform_cues` | `learned_multi_cue` | `12.664 +/- 3.953` `[11.771, 13.563]` | `12.650` | `6.536` | `66.5%` | `2.229` | `2.87` |
| `uniform_cues` | `oracle` | `11.421 +/- 4.078` `[10.517, 12.358]` | `11.417` | `5.975` | `70.9%` | `1.984` | `2.42` |
| `very_noisy_home` | `fixed_menu` | `19.584 +/- 3.198` `[18.853, 20.305]` | `19.559` | `10.358` | `38.0%` | `3.722` | `6.35` |
| `very_noisy_home` | `device_state_only` | `19.375 +/- 3.042` `[18.675, 20.059]` | `19.336` | `9.987` | `38.8%` | `3.684` | `6.26` |
| `very_noisy_home` | `fixed_equal_weights` | `18.994 +/- 3.500` `[18.192, 19.775]` | `18.949` | `9.996` | `40.7%` | `3.628` | `5.96` |
| `very_noisy_home` | `learned_multi_cue` | `18.985 +/- 3.386` `[18.210, 19.738]` | `18.946` | `9.839` | `40.6%` | `3.601` | `5.96` |
| `very_noisy_home` | `oracle` | `16.511 +/- 3.761` `[15.649, 17.355]` | `16.465` | `8.429` | `51.5%` | `3.082` | `4.54` |

---

## 3. Paired Wilcoxon Signed-Rank Tests with Holm Correction (`N_test = 73`, Primary Capped Presses)

| Scenario | Contrast (`A` vs `B`) | Mean A | Mean B | Diff (`A-B`) | Cohen's $d_z$ | $r_{\text{rb}}$ | $p_{\text{raw}}$ | $p_{\text{holm}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stationary_heterogeneous` | `learned_multi_cue` vs `fixed_menu` | `13.909` | `19.767` | `-5.858` | `-3.01` | `-1.00` | `1.133e-13` | **`5.663e-13`** |
| `stationary_heterogeneous` | `learned_multi_cue` vs `device_state_only` | `13.909` | `16.760` | `-2.852` | `-2.22` | `-1.00` | `1.133e-13` | **`5.663e-13`** |
| `stationary_heterogeneous` | `learned_multi_cue` vs `fixed_equal_weights` | `13.909` | `15.300` | `-1.391` | `-1.58` | `-0.99` | `1.860e-13` | **`5.663e-13`** |
| `stationary_heterogeneous` | `learned_multi_cue` vs `oracle` | `13.909` | `12.586` | `+1.322` | `1.53` | `0.96` | `1.198e-12` | **`2.396e-12`** |
| `stationary_heterogeneous` | `fixed_equal_weights` vs `device_state_only` | `15.300` | `16.760` | `-1.460` | `-1.14` | `-0.89` | `4.272e-11` | **`4.272e-11`** |
| `abrupt_drift` | `learned_multi_cue` vs `fixed_menu` | `13.875` | `19.737` | `-5.862` | `-2.95` | `-1.00` | `1.132e-13` | **`5.662e-13`** |
| `abrupt_drift` | `learned_multi_cue` vs `device_state_only` | `13.875` | `17.439` | `-3.564` | `-2.26` | `-1.00` | `1.181e-13` | **`5.662e-13`** |
| `abrupt_drift` | `learned_multi_cue` vs `fixed_equal_weights` | `13.875` | `14.690` | `-0.815` | `-0.90` | `-0.78` | `5.817e-09` | **`5.817e-09`** |
| `abrupt_drift` | `learned_multi_cue` vs `oracle` | `13.875` | `11.571` | `+2.304` | `1.86` | `1.00` | `1.231e-13` | **`5.662e-13`** |
| `abrupt_drift` | `fixed_equal_weights` vs `device_state_only` | `14.690` | `17.439` | `-2.749` | `-2.17` | `-1.00` | `1.181e-13` | **`5.662e-13`** |
| `gradual_drift` | `learned_multi_cue` vs `fixed_menu` | `13.984` | `19.819` | `-5.835` | `-3.20` | `-1.00` | `1.133e-13` | **`5.663e-13`** |
| `gradual_drift` | `learned_multi_cue` vs `device_state_only` | `13.984` | `17.434` | `-3.450` | `-2.89` | `-1.00` | `1.133e-13` | **`5.663e-13`** |
| `gradual_drift` | `learned_multi_cue` vs `fixed_equal_weights` | `13.984` | `13.970` | `+0.014` | `0.02` | `-0.01` | `9.321e-01` | **`9.321e-01`** |
| `gradual_drift` | `learned_multi_cue` vs `oracle` | `13.984` | `12.308` | `+1.676` | `1.87` | `0.99` | `1.577e-13` | **`5.663e-13`** |
| `gradual_drift` | `fixed_equal_weights` vs `device_state_only` | `13.970` | `17.434` | `-3.463` | `-2.73` | `-1.00` | `1.133e-13` | **`5.663e-13`** |
| `misleading_cues` | `learned_multi_cue` vs `fixed_menu` | `14.170` | `19.826` | `-5.655` | `-2.87` | `-1.00` | `1.133e-13` | **`5.663e-13`** |
| `misleading_cues` | `learned_multi_cue` vs `device_state_only` | `14.170` | `17.093` | `-2.923` | `-2.34` | `-1.00` | `1.133e-13` | **`5.663e-13`** |
| `misleading_cues` | `learned_multi_cue` vs `fixed_equal_weights` | `14.170` | `17.171` | `-3.001` | `-2.93` | `-1.00` | `1.133e-13` | **`5.663e-13`** |
| `misleading_cues` | `learned_multi_cue` vs `oracle` | `14.170` | `12.132` | `+2.038` | `2.18` | `1.00` | `1.133e-13` | **`5.663e-13`** |
| `misleading_cues` | `fixed_equal_weights` vs `device_state_only` | `17.171` | `17.093` | `+0.078` | `0.07` | `0.10` | `4.464e-01` | **`4.464e-01`** |
| `uniform_cues` | `learned_multi_cue` vs `fixed_menu` | `12.664` | `19.863` | `-7.199` | `-3.24` | `-1.00` | `1.133e-13` | **`5.662e-13`** |
| `uniform_cues` | `learned_multi_cue` vs `device_state_only` | `12.664` | `16.764` | `-4.100` | `-2.81` | `-1.00` | `1.133e-13` | **`5.662e-13`** |
| `uniform_cues` | `learned_multi_cue` vs `fixed_equal_weights` | `12.664` | `12.250` | `+0.414` | `0.63` | `0.64` | `1.705e-06` | **`1.705e-06`** |
| `uniform_cues` | `learned_multi_cue` vs `oracle` | `12.664` | `11.421` | `+1.243` | `1.47` | `0.95` | `1.461e-12` | **`2.923e-12`** |
| `uniform_cues` | `fixed_equal_weights` vs `device_state_only` | `12.250` | `16.764` | `-4.514` | `-2.77` | `-1.00` | `1.132e-13` | **`5.662e-13`** |
| `very_noisy_home` | `learned_multi_cue` vs `fixed_menu` | `18.985` | `19.584` | `-0.599` | `-0.41` | `-0.44` | `9.624e-04` | **`3.850e-03`** |
| `very_noisy_home` | `learned_multi_cue` vs `device_state_only` | `18.985` | `19.375` | `-0.390` | `-0.39` | `-0.44` | `1.021e-03` | **`3.850e-03`** |
| `very_noisy_home` | `learned_multi_cue` vs `fixed_equal_weights` | `18.985` | `18.994` | `-0.009` | `-0.01` | `-0.01` | `9.583e-01` | **`9.583e-01`** |
| `very_noisy_home` | `learned_multi_cue` vs `oracle` | `18.985` | `16.511` | `+2.474` | `1.84` | `1.00` | `1.133e-13` | **`5.663e-13`** |
| `very_noisy_home` | `fixed_equal_weights` vs `device_state_only` | `18.994` | `19.375` | `-0.381` | `-0.33` | `-0.34` | `1.209e-02` | **`2.417e-02`** |

---

## 4. Synthetic Decoder-Accuracy Sweep (Stationary Heterogeneous, `N_hh = 40`)

| Acc | `fixed_menu` Presses (Comp%) | `device_state_only` | `fixed_equal_weights` | `learned_multi_cue` | `oracle` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `25%` | `22.57` (`16%`) | `20.24` (`29%`) | `19.07` (`35%`) | `17.83` (`41%`) | `16.67` (`47%`) |
| `30%` | `21.73` (`22%`) | `18.85` (`38%`) | `17.47` (`45%`) | `16.08` (`52%`) | `14.76` (`58%`) |
| `35%` | `20.77` (`30%`) | `17.52` (`48%`) | `15.86` (`56%`) | `14.43` (`62%`) | `13.05` (`68%`) |
| `40%` | `19.70` (`39%`) | `16.09` (`57%`) | `14.41` (`65%`) | `12.78` (`72%`) | `11.38` (`76%`) |
| `50%` | `17.32` (`58%`) | `13.28` (`75%`) | `11.43` (`82%`) | `9.86` (`86%`) | `8.56` (`89%`) |
| `60%` | `14.52` (`79%`) | `10.68` (`89%`) | `8.95` (`92%`) | `7.71` (`94%`) | `6.49` (`96%`) |
| `70%` | `11.80` (`94%`) | `8.50` (`97%`) | `7.02` (`98%`) | `6.01` (`99%`) | `5.01` (`99%`) |
| `80%` | `9.47` (`99%`) | `6.80` (`100%`) | `5.58` (`100%`) | `4.77` (`100%`) | `3.98` (`100%`) |
| `90%` | `7.75` (`100%`) | `5.55` (`100%`) | `4.57` (`100%`) | `3.92` (`100%`) | `3.27` (`100%`) |
| `95%` | `7.08` (`100%`) | `5.07` (`100%`) | `4.18` (`100%`) | `3.59` (`100%`) | `3.00` (`100%`) |

---

## 5. Simulator & Hyperparameter Sensitivity (`N_test = 73`, Stationary Heterogeneous)

| Sweep Group | Setting | `fixed_menu` | `device_state_only` | `fixed_equal_weights` | `learned_multi_cue` | `oracle` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `menu_size` | `8.0` | `17.68` | `15.20` | `13.81` | `12.64` | `11.39` |
| `menu_size` | `12.0` | `19.89` | `16.81` | `15.15` | `13.94` | `12.62` |
| `menu_size` | `16.0` | `21.06` | `18.07` | `16.65` | `15.40` | `13.88` |
| `n_noisy_cues` | `0.0` | `19.89` | `16.81` | `10.11` | `10.31` | `9.65` |
| `n_noisy_cues` | `2.0` | `19.89` | `16.81` | `12.44` | `11.76` | `10.84` |
| `n_noisy_cues` | `4.0` | `19.89` | `16.81` | `15.15` | `13.94` | `12.62` |
| `n_noisy_cues` | `6.0` | `19.89` | `16.81` | `17.96` | `17.30` | `15.38` |
| `learning_rate` | `0.05` | `19.89` | `16.81` | `15.15` | `13.84` | `12.62` |
| `learning_rate` | `0.12` | `19.89` | `16.81` | `15.15` | `13.94` | `12.62` |
| `learning_rate` | `0.2` | `19.89` | `16.81` | `15.15` | `14.25` | `12.62` |
| `learning_rate` | `0.35` | `19.89` | `16.81` | `15.15` | `14.77` | `12.62` |
| `budget` | `20.0` | `16.49` | `14.24` | `12.83` | `11.92` | `10.75` |
| `budget` | `25.0` | `19.89` | `16.81` | `15.15` | `13.94` | `12.62` |
| `budget` | `30.0` | `22.88` | `19.42` | `17.16` | `15.70` | `14.20` |
