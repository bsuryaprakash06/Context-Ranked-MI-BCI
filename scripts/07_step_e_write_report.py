"""Generate results/STEP_E_RESULTS.md programmatically from Step E saved outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bci_study.config import CLASS_NAMES, RESULTS_DIR


def main() -> int:
    dec_sum = json.loads((RESULTS_DIR / "step_e_test_decoder_summary.json").read_text(encoding="utf-8"))
    eval_sum = json.loads((RESULTS_DIR / "step_e_test_summary.json").read_text(encoding="utf-8"))
    comp_df = pd.read_csv(RESULTS_DIR / "step_e_test_comparisons.csv")
    syn_df = pd.read_csv(RESULTS_DIR / "step_e_synthetic_accuracy_sweep.csv")
    sens_df = pd.read_csv(RESULTS_DIR / "step_e_sensitivity_sweeps.csv")
    frozen = eval_sum["frozen_config"]

    lines: list[str] = [
        "# Step E Evaluation Report (`N_test = 73` Held-Out Test Subjects)",
        "",
        "> **Disclosure & Scope:** Empirical EEG decoder confusion matrices (`N_test = 73`, keeping ALL test subjects with no low-performer filtering) come from locked `RiemTS+LR` Within-Subject LORO runs on PhysioNet EEGMMIDB. All household contexts, cues, and reliability trajectories are **simulated** under the documented generative model and evaluated strictly **once** under Dev-frozen hyperparameters (`alpha = {alpha}`, `learning_rate = {lr}`, `budget = {budget}`, `menu_size = {menu_size}`). Simulated navigation assumes **independent errors** conditioned on the current intended command.".format(
            alpha=frozen["selected_alpha"],
            lr=frozen["selected_learning_rate"],
            budget=frozen["budget"],
            menu_size=frozen["menu_size"],
        ),
        "",
        "## 1. Held-Out Test MI Decoder Performance (`N_test = 73`, Locked `RiemTS+LR`)",
        "",
        "- **Chance Baselines & Exact Binomial Thresholds:** `25.00%` for 4-class (`>= 30/90 = 33.33%`, `p = 0.047284`); `50.00%` for within-block 2-class (`>= 29/45 = 64.44%`, `p = 0.036227`).",
        "",
        "| Task | Acc Mean +/- SD | 95% Boot CI | Median (IQR) [Min, Max] | Excl. `S089` ($N=72$) | Sig. Subjects ($p<0.05$) | Calibrated Brier (Skill) / NLL / ECE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for t in dec_sum["task_summaries"]:
        a = t["accuracy"]
        a89 = t["accuracy_excl_s089"]
        lines.append(
            f"| `{t['task']}` | `{a['mean']*100:.2f}% +/- {a['sd']*100:.2f}%` | "
            f"`[{a['ci95_lo']*100:.2f}%, {a['ci95_hi']*100:.2f}%]` | "
            f"`{a['median']*100:.2f}%` (`{a['iqr']*100:.2f}%`) `[{a['min']*100:.2f}%, {a['max']*100:.2f}%]` | "
            f"`{a89['mean']*100:.2f}% +/- {a89['sd']*100:.2f}%` | "
            f"`{t['n_binom_sig']}/{t['n_subjects']} ({t['pct_binom_sig']:.1f}%)` | "
            f"`{t['brier_cal']['mean']:.3f}` (`{t['brier_skill_cal']['mean']:+.3f}`) / `{t['logloss_cal']['mean']:.3f}` / `{t['ece_cal']['mean']:.3f}` |"
        )

    lines += ["", "### Per-Class Held-Out Error Rates (`1 - Recall`, `N_test = 73`)", ""]
    lines.append("| Class (`Display Action`) | Error Mean +/- SD | 95% Boot CI | Median (IQR) |")
    lines.append("| :--- | :---: | :---: | :---: |")
    action_map = {"left_fist": "Up", "right_fist": "Down", "both_fists": "Cancel/Undo", "both_feet": "Select"}
    for cname in CLASS_NAMES:
        st = dec_sum["per_class_error_summary"][cname]
        lines.append(
            f"| `{cname}` (`{action_map[cname]}`) | `{st['mean']*100:.2f}% +/- {st['sd']*100:.2f}%` | "
            f"`[{st['ci95_lo']*100:.2f}%, {st['ci95_hi']*100:.2f}%]` | `{st['median']*100:.2f}%` (`{st['iqr']*100:.2f}%`) |"
        )

    cm = dec_sum["pooled_4class_row_norm"]
    lines += [
        "",
        "Pooled Held-Out Test Confusion Matrix (`73 x 90 = 6,570` trials, row-normalized `%`):",
        "- `left_fist`: `[{:.1f}, {:.1f}, {:.1f}, {:.1f}]`".format(*(x * 100 for x in cm[0])),
        "- `right_fist`: `[{:.1f}, {:.1f}, {:.1f}, {:.1f}]`".format(*(x * 100 for x in cm[1])),
        "- `both_fists`: `[{:.1f}, {:.1f}, {:.1f}, {:.1f}]`".format(*(x * 100 for x in cm[2])),
        "- `both_feet`: `[{:.1f}, {:.1f}, {:.1f}, {:.1f}]`".format(*(x * 100 for x in cm[3])),
        "",
        "---",
        "",
        "## 2. Primary & Secondary Display Evaluation Across Simulated Scenarios (`N_test = 73`)",
        "",
        "| Scenario | Strategy | Capped Presses Mean +/- SD (95% CI) | Excl. `S089` | Completed Presses | Completion Rate | Wrong Executions | Mean Target Rank |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for row in eval_sum["scenario_summaries"]:
        pc = row["mean_presses_capped"]
        p89 = row["mean_presses_capped_excl_s089"]
        pcomp = row["mean_presses_completed"]
        comp = row["completion_rate"]
        wr = row["mean_wrong_executions"]
        rk = row["mean_target_rank"]
        lines.append(
            f"| `{row['scenario']}` | `{row['strategy']}` | "
            f"`{pc['mean']:.3f} +/- {pc['sd']:.3f}` `[{pc['ci95_lo']:.3f}, {pc['ci95_hi']:.3f}]` | "
            f"`{p89['mean']:.3f}` | `{pcomp['mean']:.3f}` | `{comp['mean']*100:.1f}%` | "
            f"`{wr['mean']:.3f}` | `{rk['mean']:.2f}` |"
        )

    lines += ["", "---", "", "## 3. Paired Wilcoxon Signed-Rank Tests with Holm Correction (`N_test = 73`, Primary Capped Presses)", ""]
    lines.append("| Scenario | Contrast (`A` vs `B`) | Mean A | Mean B | Diff (`A-B`) | Cohen's $d_z$ | $r_{\\text{rb}}$ | $p_{\\text{raw}}$ | $p_{\\text{holm}}$ |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    sub_comp = comp_df[comp_df["metric"] == "mean_presses_capped"]
    for _, r in sub_comp.iterrows():
        lines.append(
            f"| `{r['scenario']}` | `{r['strategy_a']}` vs `{r['strategy_b']}` | "
            f"`{r['mean_a']:.3f}` | `{r['mean_b']:.3f}` | `{r['mean_diff']:+.3f}` | "
            f"`{r['cohens_dz']:.2f}` | `{r['rank_biserial_r']:.2f}` | `{r['p_raw']:.3e}` | **`{r['p_holm']:.3e}`** |"
        )

    lines += ["", "---", "", "## 4. Synthetic Decoder-Accuracy Sweep (Stationary Heterogeneous, `N_hh = 40`)", ""]
    lines.append("| Acc | `fixed_menu` Presses (Comp%) | `device_state_only` | `fixed_equal_weights` | `learned_multi_cue` | `oracle` |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for acc_val, grp in syn_df.groupby("decoder_accuracy"):
        g = grp.set_index("strategy")
        lines.append(
            f"| `{acc_val*100:.0f}%` | "
            f"`{g.loc['fixed_menu', 'presses_mean']:.2f}` (`{g.loc['fixed_menu', 'completion_mean']*100:.0f}%`) | "
            f"`{g.loc['device_state_only', 'presses_mean']:.2f}` (`{g.loc['device_state_only', 'completion_mean']*100:.0f}%`) | "
            f"`{g.loc['fixed_equal_weights', 'presses_mean']:.2f}` (`{g.loc['fixed_equal_weights', 'completion_mean']*100:.0f}%`) | "
            f"`{g.loc['learned_multi_cue', 'presses_mean']:.2f}` (`{g.loc['learned_multi_cue', 'completion_mean']*100:.0f}%`) | "
            f"`{g.loc['oracle', 'presses_mean']:.2f}` (`{g.loc['oracle', 'completion_mean']*100:.0f}%`) |"
        )

    lines += ["", "---", "", "## 5. Simulator & Hyperparameter Sensitivity (`N_test = 73`, Stationary Heterogeneous)", ""]
    lines.append("| Sweep Group | Setting | `fixed_menu` | `device_state_only` | `fixed_equal_weights` | `learned_multi_cue` | `oracle` |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for (grp_name, setting), grp in sens_df.groupby(["group", "setting"], sort=False):
        g = grp.set_index("strategy")
        lines.append(
            f"| `{grp_name}` | `{setting}` | "
            f"`{g.loc['fixed_menu', 'presses_mean']:.2f}` | "
            f"`{g.loc['device_state_only', 'presses_mean']:.2f}` | "
            f"`{g.loc['fixed_equal_weights', 'presses_mean']:.2f}` | "
            f"`{g.loc['learned_multi_cue', 'presses_mean']:.2f}` | "
            f"`{g.loc['oracle', 'presses_mean']:.2f}` |"
        )

    out_path = RESULTS_DIR / "STEP_E_RESULTS.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
