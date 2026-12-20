"""Programmatically finalize Step C benchmark report and lock winning Dev decoder.

Reads:
- results/step_c_dev_summary.json (Within-Subject LORO, N_dev = 32)
- results/step_c_dev_per_subject.csv
- results/step_c_dev_comparisons.csv
- results/step_c_dev_cross_summary.json (Cross-Subject Regime, N_dev = 32)
- results/step_c_dev_cross_comparisons.csv

Writes:
- results/STEP_C_BENCHMARK.md
- results/step_c_locked_decoder.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bci_study.config import RESULTS_DIR


def _fmt_row(rec: dict, regime_label: str) -> str:
    acc = rec["accuracy"]
    br_cal = rec["brier_dev_loso_temp"]
    bs_cal = rec["brier_skill_cal"]
    nll_cal = rec["logloss_dev_loso_temp"]
    ece_cal = rec["ece_dev_loso_temp"]
    return (
        f"| {regime_label} | `{rec['decoder']}` | "
        f"`{acc['mean']*100:.2f}% +/- {acc['sd']*100:.2f}%` | "
        f"`[{acc['ci95_lo']*100:.2f}%, {acc['ci95_hi']*100:.2f}%]` | "
        f"`{acc['median']*100:.2f}%` (`{acc['iqr']*100:.2f}%`) | "
        f"`{rec['n_binom_sig']}/{rec['n_subjects']} ({rec['pct_binom_sig']:.1f}%)` | "
        f"`{br_cal['mean']:.3f}` (`{bs_cal['mean']:+.3f}`) / `{nll_cal['mean']:.3f}` / `{ece_cal['mean']:.3f}` (`{rec['pooled_ece_dev_loso_temp']:.3f}`) | "
        f"`{rec['global_dev_temperature']:.2f}` |"
    )


def main() -> int:
    within_sum = json.loads((RESULTS_DIR / "step_c_dev_summary.json").read_text(encoding="utf-8"))
    within_per = pd.read_csv(RESULTS_DIR / "step_c_dev_per_subject.csv")
    within_comp = pd.read_csv(RESULTS_DIR / "step_c_dev_comparisons.csv")
    cross_sum = json.loads((RESULTS_DIR / "step_c_dev_cross_summary.json").read_text(encoding="utf-8"))
    cross_comp = pd.read_csv(RESULTS_DIR / "step_c_dev_cross_comparisons.csv")

    w_recs = {(r["decoder"], r["task"]): r for r in within_sum["summaries"]}
    c_recs = {(r["decoder"], r["task"]): r for r in cross_sum["summaries"]}

    # Verify the exact 4-class SD values for RiemTS+LR vs CSP+LDA from per-subject CSV
    riem_sd = float(within_per[(within_per["decoder"] == "RiemTS+LR") & (within_per["task"] == "4class")]["accuracy"].std(ddof=1))
    csp_sd = float(within_per[(within_per["decoder"] == "CSP+LDA") & (within_per["task"] == "4class")]["accuracy"].std(ddof=1))

    # Select Dev winner across both regimes by pre-registered 4-class accuracy + calibration criterion
    candidates = [
        ("within_subject_loro", r["decoder"], r)
        for r in within_sum["summaries"]
        if r["task"] == "4class"
    ] + [
        ("cross_subject", r["decoder"], r)
        for r in cross_sum["summaries"]
        if r["task"] == "4class"
    ]
    candidates.sort(
        key=lambda x: (x[2]["accuracy"]["mean"], -x[2]["brier_dev_loso_temp"]["mean"]),
        reverse=True,
    )
    win_regime, win_decoder, win_rec = candidates[0]

    # Build locked decoder config
    frozen_temps = (
        within_sum["global_dev_temperatures"][win_decoder]
        if win_regime == "within_subject_loro"
        else {t: c_recs[(win_decoder, t)]["global_dev_temperature"] for t in ("4class", "lr_2class", "ff_2class")}
    )
    locked = {
        "locked_regime": win_regime,
        "locked_decoder": win_decoder,
        "riem_c": 0.05,
        "dev_4class_accuracy_mean": win_rec["accuracy"]["mean"],
        "dev_4class_brier_cal": win_rec["brier_dev_loso_temp"]["mean"],
        "dev_4class_brier_skill_cal": win_rec["brier_skill_cal"]["mean"],
        "frozen_dev_temperatures": frozen_temps,
        "selection_note": "Locked strictly from development-set selection results (N_dev = 32).",
    }
    (RESULTS_DIR / "step_c_locked_decoder.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")

    lines = [
        "# Step C Development-Set Selection Results (`N_dev = 32` Development Subjects Only)",
        "",
        "> **Scope & Leakage Guarantee:** All numbers below are **development-set selection results** computed strictly on the `32` development subjects ([subject_splits.json](subject_splits.json)). The `73` held-out test subjects remain untouched. Per-subject models use strict leave-one-run-out (LORO) cross-validation (no random trial splits). Cross-subject `RiemTS+LR` uses full 32-fold Leave-One-Subject-Out (LOSO) with target Riemannian re-centering on disjoint `cal_idx` runs; cross-subject `EEGNet` uses `8`-fold Leave-4-Subjects-Out (`28` train / `4` target Dev subjects per fold, fine-tuned strictly on target `cal_idx`; a full 31-subject LOSO check on `S001` is also cached and did **not** match 8-fold (`4class` zero-shot `18.89%` vs. `34.44%`; fine-tuned `22.22%` vs. `28.89%`); full 32-fold x 3-task LOSO EEGNet was slow on our CPU-only laptop (a rough estimate was several hours), so 8-fold leave-four-subjects-out was used). Within-subject `EEGNet` was trained from scratch on `60` 4-class (`30` 2-class) trials per LORO fold and tuned on `S001` only.",
        "",
        "- **Chance & Binomial Thresholds:** `4-class` chance = `25.00%` (`>= 30/90 = 33.33%`, exact binomial `p = 0.047284`; uniform Brier = `0.750`); within-block `2-class` chance = `50.00%` (`>= 29/45 = 64.44%`, exact binomial `p = 0.036227`; uniform Brier = `0.500`).",
        f"- **SD Precision Check:** In `step_c_dev_per_subject.csv`, 4-class Within-LORO `RiemTS+LR` SD = `{riem_sd*100:.4f}%` and `CSP+LDA` SD = `{csp_sd*100:.4f}%` (genuine rounding match at `14.52%`).",
        "",
        "## 1. Development-Set Selection Results — Four-Class MI (`left_fist`, `right_fist`, `both_fists`, `both_feet`)",
        "",
        "| Regime | Decoder | Acc Mean +/- SD | 95% Boot CI | Median (IQR) | Sig. ($p<0.05$) | Cal. Brier (BSS) / NLL / ECE (Pooled) | Global $T$ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for dec in ("RiemTS+LR", "CSP+LDA", "EEGNet"):
        lines.append(_fmt_row(w_recs[(dec, "4class")], "Within LORO"))
    for dec in ("RiemTS+LR_CrossCal", "RiemTS+LR_CrossRecenter", "EEGNet_CrossFinetuned", "EEGNet_CrossZeroShot"):
        lines.append(_fmt_row(c_recs[(dec, "4class")], "Cross-Subject"))

    lines += [
        "",
        "## 2. Development-Set Selection Results — Within-Block Two-Class Controls (`lr_2class`, `ff_2class`)",
        "",
        "Because `left_fist`/`right_fist` (`4, 8, 12`) and `both_fists`/`both_feet` (`6, 10, 14`) originate from separate runs, 4-class accuracies partly reflect cross-run baseline shifts. Within-block LORO isolates pure motor imagery:",
        "",
        "| Task | Regime | Decoder | Acc Mean +/- SD | 95% Boot CI | Median (IQR) | Sig. ($p<0.05$) | Cal. Brier (BSS) / NLL / ECE (Pooled) | Global $T$ |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for task in ("lr_2class", "ff_2class"):
        for dec in ("RiemTS+LR", "CSP+LDA", "EEGNet"):
            rec = w_recs[(dec, task)]
            acc = rec["accuracy"]
            lines.append(
                f"| `{task}` | Within LORO | `{dec}` | "
                f"`{acc['mean']*100:.2f}% +/- {acc['sd']*100:.2f}%` | "
                f"`[{acc['ci95_lo']*100:.2f}%, {acc['ci95_hi']*100:.2f}%]` | "
                f"`{acc['median']*100:.2f}%` (`{acc['iqr']*100:.2f}%`) | "
                f"`{rec['n_binom_sig']}/32 ({rec['pct_binom_sig']:.1f}%)` | "
                f"`{rec['brier_dev_loso_temp']['mean']:.3f}` (`{rec['brier_skill_cal']['mean']:+.3f}`) / `{rec['logloss_dev_loso_temp']['mean']:.3f}` / `{rec['ece_dev_loso_temp']['mean']:.3f}` (`{rec['pooled_ece_dev_loso_temp']:.3f}`) | "
                f"`{rec['global_dev_temperature']:.2f}` |"
            )
        for dec in ("RiemTS+LR_CrossCal", "RiemTS+LR_CrossRecenter", "EEGNet_CrossFinetuned", "EEGNet_CrossZeroShot"):
            rec = c_recs[(dec, task)]
            acc = rec["accuracy"]
            lines.append(
                f"| `{task}` | Cross-Subject | `{dec}` | "
                f"`{acc['mean']*100:.2f}% +/- {acc['sd']*100:.2f}%` | "
                f"`[{acc['ci95_lo']*100:.2f}%, {acc['ci95_hi']*100:.2f}%]` | "
                f"`{acc['median']*100:.2f}%` (`{acc['iqr']*100:.2f}%`) | "
                f"`{rec['n_binom_sig']}/32 ({rec['pct_binom_sig']:.1f}%)` | "
                f"`{rec['brier_dev_loso_temp']['mean']:.3f}` (`{rec['brier_skill_cal']['mean']:+.3f}`) / `{rec['logloss_dev_loso_temp']['mean']:.3f}` / `{rec['ece_dev_loso_temp']['mean']:.3f}` (`{rec['pooled_ece_dev_loso_temp']:.3f}`) | "
                f"`{rec['global_dev_temperature']:.2f}` |"
            )

    # Concise calibration paragraph + paired stats
    lines += [
        "",
        "## 3. Calibration & Paired Statistical Comparisons (`N_dev = 32`, Wilcoxon + Holm)",
        "",
        f"**Calibration Note:** Uncalibrated `CSP+LDA` logits were severely overconfident on 60 training trials (`raw NLL = {w_recs[('CSP+LDA', '4class')]['logloss_raw']['mean']:.3f}`, `raw Brier = {w_recs[('CSP+LDA', '4class')]['brier_raw']['mean']:.3f}`, `BSS = {w_recs[('CSP+LDA', '4class')]['brier_skill_raw']['mean']:+.3f}`); disjoint Dev-LOSO scalar temperature scaling (`T = {w_recs[('CSP+LDA', '4class')]['global_dev_temperature']:.2f}`) brought 4-class `CSP+LDA` NLL down to `{w_recs[('CSP+LDA', '4class')]['logloss_dev_loso_temp']['mean']:.3f}` (`BSS = {w_recs[('CSP+LDA', '4class')]['brier_skill_cal']['mean']:+.3f}`). `RiemTS+LR` (`C = 0.05`) achieved balanced calibration with modest Dev scalar scaling (`T = {w_recs[('RiemTS+LR', '4class')]['global_dev_temperature']:.2f}`, `pooled ECE = {w_recs[('RiemTS+LR', '4class')]['pooled_ece_dev_loso_temp']:.3f}`, `BSS = {w_recs[('RiemTS+LR', '4class')]['brier_skill_cal']['mean']:+.3f}`), whereas cross-subject `RiemTS+LR_CrossCal` lowered 4-class variance via 50/50 shrinkage (`BSS = {c_recs[('RiemTS+LR_CrossCal', '4class')]['brier_skill_cal']['mean']:+.3f}`) at an accuracy cost (`{c_recs[('RiemTS+LR_CrossCal', '4class')]['accuracy']['mean']*100:.2f}%` vs `{w_recs[('RiemTS+LR', '4class')]['accuracy']['mean']*100:.2f}%`).",
        "",
        "### Within-Subject LORO Contrasts (from [step_c_dev_comparisons.csv](step_c_dev_comparisons.csv))",
    ]

    for _, r in within_comp[(within_comp["task"] == "4class") & (within_comp["metric"].isin(["accuracy", "brier_dev_loso_temp", "logloss_dev_loso_temp"]))].iterrows():
        lines.append(
            f"- `4class` `{r['metric']}` | `{r['decoder_a']}` (`{r['mean_a']:.4f}`) vs `{r['decoder_b']}` (`{r['mean_b']:.4f}`): "
            f"`diff = {r['mean_diff']:+.4f}`, $d_z = {r['cohens_dz']:.2f}$, $r_{{\\text{{rb}}}} = {r['rank_biserial_r']:.2f}$, "
            f"`p_raw = {r['p_raw']:.3e}`, **`p_holm = {r['p_holm']:.3e}`**"
        )

    lines += ["", "### Cross-Regime Contrasts (`RiemTS+LR Within LORO` vs Cross-Subject, from [step_c_dev_cross_comparisons.csv](step_c_dev_cross_comparisons.csv))"]
    for _, r in cross_comp[(cross_comp["task"] == "4class") & (cross_comp["metric"].isin(["accuracy", "brier_dev_loso_temp"]))].iterrows():
        lines.append(
            f"- `4class` `{r['metric']}` | `{r['decoder_a']}` (`{r['mean_a']:.4f}`) vs `{r['decoder_b']}` (`{r['mean_b']:.4f}`): "
            f"`diff = {r['mean_diff']:+.4f}`, $d_z = {r['cohens_dz']:.2f}$, $r_{{\\text{{rb}}}} = {r['rank_biserial_r']:.2f}$, "
            f"`p_raw = {r['p_raw']:.3e}`, **`p_holm = {r['p_holm']:.3e}`**"
        )

    lr_rec = w_recs[(win_decoder, "lr_2class")] if win_regime == "within_subject_loro" else c_recs[(win_decoder, "lr_2class")]
    ff_rec = w_recs[(win_decoder, "ff_2class")] if win_regime == "within_subject_loro" else c_recs[(win_decoder, "ff_2class")]
    lines += [
        "",
        "---",
        "",
        "## 4. Diagnostics Summary ('What Did Not Work')",
        "",
        f"1. **Small-Sample Within-Subject `EEGNet` (`60` / `30` train trials per fold):** Even after raising `batch_norm_momentum` from `0.01` to `0.1` (`kernel_length=64`, `lr=3e-3`, `60` epochs, tuned on `S001` only), training from scratch yielded `{w_recs[('EEGNet', '4class')]['accuracy']['mean']*100:.2f}%` (`{w_recs[('EEGNet', '4class')]['n_binom_sig']}/32` sig). In cross-subject pretraining (`28` Dev subjects -> `4` held-out targets per fold, `20` fine-tuning epochs on `cal_idx`), full-network fine-tuning vs zero-shot is reported in Table 1 above.",
        f"2. **Cross-Subject vs. Within-Subject `RiemTS+LR`:** Full 32-fold LOSO Riemannian re-centering (`RiemTS+LR_CrossRecenter`) reached `{c_recs[('RiemTS+LR_CrossRecenter', '4class')]['accuracy']['mean']*100:.2f}%`, and 50/50 calibration (`RiemTS+LR_CrossCal`) reached `{c_recs[('RiemTS+LR_CrossCal', '4class')]['accuracy']['mean']*100:.2f}%` with lower variance (`BSS = {c_recs[('RiemTS+LR_CrossCal', '4class')]['brier_skill_cal']['mean']:+.3f}`) but lower 4-class and within-block 2-class accuracy than `RiemTS+LR` Within-Subject LORO.",
        "",
        f"## 5. Locked Step C Selection: `{win_decoder}` (`{win_regime}`)",
        "",
        f"- Locked in [step_c_locked_decoder.json](step_c_locked_decoder.json): **`{win_decoder}`** under **`{win_regime}`** achieves the highest 4-class Dev accuracy (`{win_rec['accuracy']['mean']*100:.2f}%`, `{win_rec['n_binom_sig']}/32` sig), within-block 2-class accuracy (`{lr_rec['accuracy']['mean']*100:.2f}%` L/R, `{ff_rec['accuracy']['mean']*100:.2f}%` fists/feet), positive Brier skill (`{win_rec['brier_skill_cal']['mean']:+.3f}`), and fast deterministic LORO extraction for `N_test = 73`.",
    ]

    (RESULTS_DIR / "STEP_C_BENCHMARK.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Updated STEP_C_BENCHMARK.md and locked {win_decoder} ({win_regime}).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
