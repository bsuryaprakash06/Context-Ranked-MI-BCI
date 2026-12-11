# PLAN.md — Pre-Registered Study Plan and Experimental Protocol

> **Pre-registration Note:** All hypotheses, metrics, splits, exclusion rules, simulator scenarios, and statistical tests in this document are specified **before** downloading data or running evaluations, in accordance with `CLAUDE.md`.

---

## 1. Title (`TODO` Final Selection After Step E; Working Title = Option 2)
- **Working Title (Option 2):** *Evaluating Online Cue-Weight Adaptation in Context-Ranked Motor-Imagery Interfaces Using Empirical Confusion Matrices* *(final title will explicitly mention simulation and be chosen by the team after Step E)*
- **Other Candidates Retained for Reference:**
  1. *Online Cue-Reliability Learning for Context-Aware Motor-Imagery Smart-Home Control Evaluated Under Real EEG Decoder Errors*
  3. *Context-Aware Command Ranking with Online Cue-Reliability Learning for Four-Class Motor-Imagery Smart-Home Navigation*

---

## 2. Research Hypotheses

### Primary Hypothesis (H1 — Navigation Efficiency in Stationary Heterogeneous Contexts)
In simulated households where environmental cues (`room`, `time_of_day`, `device_states`, `activity`, `light`, `temperature`, `last_command`) differ in predictive reliability and those reliabilities are initially unknown to the system, **online cue-reliability learning (`learned_multi_cue`)** initialized with a development-set population prior will require significantly fewer mean MI presses per target command than:
1. `fixed_menu` (static unranked list),
2. `device_state_only` (ranking from device state alone), and
3. `fixed_equal_weights` (multi-cue fusion with uniform fixed weights),
when evaluated across held-out subjects using empirical out-of-fold MI decoder confusion matrices.

### Cold-Start & Convergence Hypothesis (H2)
Initialized from a population prior fitted on development-set simulated households, `learned_multi_cue` will outperform `fixed_equal_weights` during early episodes and narrow the gap toward the `oracle` upper bound (true per-cue reliabilities known) as household interaction episodes accumulate.

### Safety & Completion Hypothesis (H3)
By placing intended commands closer to rank 0 and thereby shortening navigation sequences, `learned_multi_cue` will reduce cumulative exposure to MI misclassifications, yielding fewer mean wrong executions per episode and higher (or non-inferior) task completion rates relative to `fixed_menu` and `device_state_only`.

### Boundary & Negative-Result Hypotheses (H4 — Drift & Misleading Cues)
A stationary generative model favours online weight learning by construction. To characterize when learning **does not help**, we explicitly hypothesize:
- **H4a (Abrupt Drift):** Immediately following an abrupt shift in cue reliabilities (e.g., sensor swap or routine change), `learned_multi_cue` will experience transient adaptation lag where it matches or temporarily underperforms `fixed_equal_weights` or `device_state_only` until forgetting/re-weighting takes effect.
- **H4b (Misleading / Anti-Predictive Cues):** When multiple cues are systematically misleading relative to the population prior (or when informative cues are sparse/noisy), `learned_multi_cue` may suffer cold-start miscalibration; depending on the forgetting rate, gains over `device_state_only` or `fixed_equal_weights` may vanish or reverse.
- **H4c (Uniform Cue Reliability):** When all seven cues have equal true reliability, `learned_multi_cue` will offer no statistically meaningful improvement over `fixed_equal_weights` (and may incur minor finite-sample estimation variance).

### Decoder-Floor Hypothesis (H5)
Across held-out subjects, navigation presses, wrong executions, and completion rate will depend strongly on individual 4-class MI decoder accuracy. For subjects near the 25% chance baseline or below statistical significance, context ranking alone cannot overcome frequent `select` / `cancel` confusion, establishing an empirical accuracy floor for usable MI menu control.

---

## 3. Metrics (Pre-Specified)

Let a subject $s$ be paired at random (fixed seed) with simulated household episodes $e = 1, \dots, E$, each targeting a smart-home command or multi-action mode (`Comfort`, `Sleep`, `Away`). Every episode has a fixed step budget $B_{\max}$ (pre-specified: $B_{\max} = 25$ MI presses).

### Primary Metric
- **Mean Presses to Reach Target Command (`mean_presses`):**
  - Within each episode $e$, every decoded MI command (`up`, `down`, `select`, `cancel/undo`) increments the press counter by 1.
  - To prevent survivorship bias when completion rates differ across methods, each episode records `presses_capped` $= \min(\text{presses}_e, B_{\max})$, where reaching and selecting the target command terminates the episode with `completed = True` and reaching $B_{\max}$ without success marks `completed = False` with `presses_capped` $= B_{\max}$.
  - Subject-level primary outcome is the mean of `presses_capped` across evaluation episodes for subject $s$.
  - As a transparent diagnostic companion, we also compute and log `mean_presses_completed_only` (mean presses conditional on `completed = True`), never in place of `presses_capped`.

### Secondary Metrics
1. **Wrong Executions (`wrong_executions`):**
   - Mean number of unintended command executions per episode: occurs whenever the MI decoder outputs `select` (`both feet`) while the cursor is highlighting a non-target item.
   - To keep all four MI classes meaningfully exercised in a single flat ranked display (no menu trees, no auto-run ablation): an unintended `select` records `+1` wrong execution and places the interface in a 1-step `pending_undo` recovery state; the user's intended next MI command is `both fists` (`cancel/undo`) to clear/undo the mistake before resuming navigation. (Any decoded non-`cancel` action during `pending_undo` keeps the interface awaiting recovery or incurs another wrong execution if `select` fires again on a non-target.)
   - Note on the **Auto-Run Rule**: "Only reversible, low-risk actions may run without confirmation" is a safety design principle described in the System section of the paper; per `CLAUDE.md`, we do **not** run an experimental evaluation of auto-run vs. confirmation unless the team asks otherwise.
2. **Completion Rate (`completion_rate`):**
   - Fraction of episodes for subject $s$ in which the target command is successfully reached and selected within $B_{\max}$ presses.

### Decoder Benchmark Metrics (Step C — Development Set Selection Only)
- **Classification Accuracy:** 4-class accuracy (`left_fist`, `right_fist`, `both_fists`, `both_feet`, chance = 25.0%) plus both within-block binary pairs (`left_fist` vs. `right_fist`, chance = 50.0%; `both_fists` vs. `both_feet`, chance = 50.0%).
- **Per-Subject Spread:** Mean, SD, median, IQR, min, max, and count/percentage of subjects exceeding the exact one-sided binomial $p < 0.05$ threshold for their trial count.
- **Probability Calibration:**
  - Multi-class **Brier Score** ($\frac{1}{N_{\text{trials}}} \sum_{i} \sum_{k=1}^{4} (\hat{p}_{i,k} - y_{i,k})^2$)
  - **Expected Calibration Error (ECE)** (10 equal-width confidence bins over top-class predicted probability)
  - **Multi-class Log-Loss** (cross-entropy)

---

## 4. Statistical Analysis Protocol

1. **Unit of Analysis:** Each held-out **subject** ($N_{\text{test}}$) is one independent observation. Episode-level results are aggregated to one scalar per subject per condition/scenario before hypothesis testing.
2. **Descriptive & Interval Reporting:** Report $N$, mean, standard deviation (SD), median, interquartile range (IQR), and **subject-level 95% percentile bootstrap confidence intervals** ($10{,}000$ bootstrap resamples, fixed seed).
3. **Hypothesis Tests:**
   - **Paired Wilcoxon signed-rank tests** (`scipy.stats.wilcoxon`) across held-out subjects comparing `learned_multi_cue` against each comparator (`fixed_menu`, `device_state_only`, `fixed_equal_weights`, and `oracle`).
   - **Multiple Comparison Correction:** **Holm-Bonferroni** step-down adjusted $p$-values within each pre-specified metric family (4 comparisons per metric in the main stationary study; clearly separated for drift/misleading/uniform stress tests). Significance level $\alpha = 0.05$.
4. **Effect Sizes:**
   - **Matched-pairs rank-biserial correlation ($r_{\text{rb}}$)** derived from Wilcoxon $W^+, W^-$.
   - **Paired Cohen's $d_z$** ($\text{mean}(\Delta) / \text{SD}(\Delta)$), reported alongside absolute and percentage change.
5. **Chance & Exact Binomial Thresholds (Rule 4):**
   - Report 4-class chance (`25.0%`) and 2-class within-block chance (`50.0%`).
   - For each subject $s$ with total evaluated trials $n_s$, compute the exact minimum correct trials $k_s^*$ such that $\Pr[\text{Binomial}(n_s, p_0) \ge k_s^*] < 0.05$ (`scipy.stats.binomtest`), and report the corresponding subject-specific threshold accuracy $k_s^* / n_s$ (and summary across subjects).

---

## 5. EEG Dataset, Exclusion Criteria, and Splitting Protocol

### Dataset & Runs
- **Source:** PhysioNet EEGMMIDB (`mne.datasets.eegbci`), up to $109$ subjects (`S001`–`S109`).
- **Imagery Runs Only:**
  - `runs = [4, 8, 12]`: imagined left fist (`T1`) vs. imagined right fist (`T2`).
  - `runs = [6, 10, 14]`: imagined both fists (`T1`) vs. imagined both feet (`T2`).
  - Baseline (`1, 2`) and real motor execution (`3, 5, 7, 9, 11, 13`) runs are **excluded**.

### A Priori Subject Audit & Exclusion Rules (Step B)
Every subject `S001`–`S109` is audited programmatically and logged in `results/dataset_audit.json` and `results/exclusions.csv`. A subject is excluded if **any** of the following hold:
1. Missing or unreadable EDF file among runs `{4, 6, 8, 10, 12, 14}`.
2. Inconsistent sampling frequency across runs or deviation from the expected `160.0 Hz`.
3. Inconsistent EEG channel count or missing/non-matching 64-channel montage names across runs.
4. Severe recording corruption (NaN/Inf values or dead/constant EEG channels across an entire run).
5. Inconsistent annotation/trial timing or severely truncated imagery runs (e.g., run duration/trial counts failing minimum epoch extraction or missing either `T1` or `T2` imagery events in a block).

### Subject-Level Split & Within-Subject Leave-One-Run-Out (LORO) Cross-Validation (Rule 2)
- **Random Seed:** `MASTER_SEED = 42` throughout.
- **Locked Step B Cohort (`N = 105`):** Excluded `S088`, `S092`, `S100` (`128 Hz` instead of `160 Hz`) and `S104` (truncated run `R08`, `2.975 s` cue). Epoch window locked to `[0.0, 3.99375] s` (`640` samples = `4.0 s`), yielding `90` trials per subject (`21–24` per class; `45` per within-block pair). `S089` is retained; an optional with/without-`S089` sensitivity check will be reported after Step E.
- **Subject Split (Locked after Step B audit, before Step C):**
  - **Development Set (`N_dev = 32`, `30%`):** Used exclusively for Step C decoder benchmarking/selection, calibration/smoothing design, and fitting the context engine's pretrained population prior.
  - **Held-Out Test Set (`N_test = 73`, `70%`):** Held untouched until final locked evaluation; zero hyperparameter or model-selection decisions may look at Test subjects.
- **Disjoint Calibration & Evaluation Trials via Leave-One-Run-Out (LORO) CV (No Random Trial Splits):**
  - Within each subject, evaluation uses strict **leave-one-run-out cross-validation** across the recording runs (no random trial-level splits):
    - **4-class LORO (run-paired across blocks):** Fold 1 holds out runs `{4, 6}` (30 test trials), Fold 2 holds out `{8, 10}`, Fold 3 holds out `{12, 14}`. Every evaluation trial comes from unseen runs with all 4 classes represented in every train and test fold.
    - **Within-block 2-class LORO:** `left_fist` vs. `right_fist` runs 3-fold LORO over `{4}, {8}, {12}` (`15` test trials/fold); `both_fists` vs. `both_feet` runs 3-fold LORO over `{6}, {10}, {14}` (`15` test trials/fold). Both within-block pairs are reported alongside 4-class results, explicitly noting the cross-run block confound.
  - Any per-subject model fitting, spatial filtering (CSP), covariance estimation, neural net training/early stopping, and probability calibration are fitted strictly on development data or on inner calibration trials inside the training runs that are disjoint from the evaluation trials.
- **Reproducibility Lock:** All package versions are pinned in `requirements-lock.txt`.

---

## 6. Decoder Benchmarking Plan (Step C — Development-Set Selection Only)
- Evaluate candidate MI decoders on **Development subjects only (`N_dev = 32`)** under two complementary evaluation regimes (implementing both within-subject LORO and the Step B cross-subject leave-one-subject-out + per-subject calibration instruction):
  1. **Regime 1 — Within-Subject LORO:** `CSP+LDA`, `Riemannian TS+LR`, and `EEGNet` (trained from scratch on 60 4-class / 30 2-class training trials per fold; hyperparameters checked on `S001` only).
  2. **Regime 2 — Cross-Subject + Per-Subject Calibration/Fine-Tuning (implementing original Step B instruction):** For target subjects $s \in \text{Dev}$, pretrain on disjoint Dev subjects and calibrate/fine-tune strictly on target subject $s$'s disjoint calibration runs (`cal_idx` = 2 runs/block; `eval_idx` = 1 held-out run/block across 3 LORO folds):
     - **`RiemTS+LR` with Riemannian re-centering (full 32-fold LOSO):** Re-center each of the `31` source subjects by its geometric Fréchet mean; re-center target calibration/evaluation trials using $M_s^{(\text{cal})}$ estimated strictly on `cal_idx` (evaluated both zero-label re-centered and 50/50 blended with a `cal_idx` LR calibration head).
     - **`EEGNet` pretrained + fine-tuned (8-fold Leave-4-Subjects-Out):** Pretrain `EEGNet` (`128 Hz`, `kernel_length=64`) on the `28` other Dev subjects per fold (per-subject z-scored) and fine-tune per fold strictly on target `cal_idx` (also logging zero-shot before fine-tuning; a full 31-subject single-target LOSO check was also run on `S001`, whereas full 32-fold $\times$ 3-task LOSO exceeds 3 h on CPU).
- **Calibration & Metrics:** Report accuracy, within-block 2-class pairs alongside 4-class, Brier score, **Brier skill score** ($1 - \text{Brier}/\text{Brier}_{\text{uniform}}$, where $\text{Brier}_{\text{uniform}} = 0.750$ for 4-class and $0.500$ for 2-class), ECE, and log-loss, with scalar temperature scaling fitted strictly on disjoint Dev subjects (`dev_loso_temp`) or inner training runs.
- **Selection Criterion:** Lock whichever regime and decoder wins on Development subjects by the pre-registered accuracy and calibration criteria before running the `73` held-out test subjects once.

---

## 7. Context Engine & Simulated Household Study Plan (Step E)
- **Environment & Command Space (Simulated):**
  - 7 observed cues: `room`, `time_of_day`, `device_states`, `activity`, `light`, `temperature`, `last_command`.
  - Command/macro set (e.g., $M = 12$ total items displayed in a flat ranked list): 3 multi-action mode macros (`Comfort`, `Sleep`, `Away`) + 9 atomic smart-home commands (`Lights On`, `Lights Off`, `Dim Lights`, `AC/Fan On`, `AC/Fan Off`, `Temp Up`, `Temp Down`, `Media Toggle`, `Lock Doors`).
- **Context Ranking & Online Reliability Learning:**
  - Generative household model assigns each cue $c \in \{1,\dots,7\}$ a true household-specific reliability $r_c$ (how strongly cue $c$ correlates with the user's intended command $y$ via cue-conditional likelihoods $P(x_c \mid y)$ / log-likelihood weights $w_c$).
  - Under `learned_multi_cue`, log-odds/log-posterior scores combine per-cue evidence weighted by learned reliability weights $\hat{w}_c^{(t)}$, initialized from a development-set population prior $w^{\text{prior}}$ (cold start) and updated online after each completed command via bounded exponential-moving-average / Bayes-style cue-agreement updates.
- **Confusion Matrix & Bootstrap Simulation:**
  - For each held-out subject $s$, build their empirical $4 \times 4$ MI confusion matrix $C_s$ from out-of-fold decoder predictions, apply Dirichlet/Laplace smoothing $\alpha$ (chosen on Development subjects) so unseen transitions have non-zero probability, and bootstrap confusion matrices ($B_{\text{cm}}$ resamples or multinomial draws over subject predictions) to propagate decoder uncertainty.
  - Explicitly state the **independent-error assumption**: simulated MI navigation steps draw decoder outcomes independently conditioned on the current intended class from $C_s$, ignoring sequential fatigue, frustration, or non-stationary inter-trial correlation.
- **Scenarios & Sensitivity Sweeps:**
  1. *Stationary Heterogeneous* (core hypothesis test H1–H3)
  2. *Abrupt Drift* (cue reliabilities shift midway, testing H4a)
  3. *Gradual Drift* (slow continuous reliability shift, testing H4a)
  4. *Misleading Cues* (systematically anti-predictive cues vs. population prior, testing H4b)
  5. *Uniform Cue Reliabilities* (all cues equally reliable, testing H4c)
  - Sensitivity variations: menu size $M$, smoothing/forgetting rate $\eta$, number of noisy cues, episode horizon.

---

## 8. Milestones, Commits, and Mandatory Approval Stops
- **Step A:** Commit `CLAUDE.md` and `PLAN.md`.
- **Step B:** Download & audit PhysioNet EEGMMIDB; document exclusions in `results/`. Commit. **-> STOP & WAIT FOR TEAM APPROVAL.**
- **Step C:** Benchmark CSP+LDA, Riemannian TS+LR, and EEGNet on Dev set; select decoder. Commit. **-> STOP & WAIT FOR TEAM APPROVAL.**
- **Step D:** Verify literature and write `related_work.md` + closest-prior-work table. Commit.
- **Step E:** Build context engine + household simulator; run Dev calibration and Held-Out Test evaluation across all scenarios. Commit. **-> STOP & WAIT FOR TEAM APPROVAL.**
- **Step F:** Generate publication figures (PDF + PNG, max 5) and tables (max 2) from `results/`. Commit.
- **Step G:** Write and compile 5–6 page `IEEEtran` paper via pinned Tectonic in `tools/`. Commit.
- **Step H:** Run number-match verification script, n-gram overlap check (`research_workspace/extracted_content/`, fetched sources, `earlier_docs/`), clean rebuild, `README.md`, and `STATUS.md`. Commit.
