"""Step H: Verify paper/main.tex numbers against results/ and check n-gram overlap."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bci_study.config import CLASS_NAMES, RESULTS_DIR


def _strip_latex(tex: str) -> str:
    body = tex.split(r"\begin{document}", 1)[-1]
    body = body.split(r"\bibliographystyle", 1)[0]
    body = re.sub(r"\\cite\{[^}]*\}", " ", body)
    body = re.sub(r"\\ref\{[^}]*\}", " ", body)
    body = re.sub(r"\\eqref\{[^}]*\}", " ", body)
    body = re.sub(r"\\label\{[^}]*\}", " ", body)
    body = re.sub(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}", " ", body)
    body = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", body)
    body = body.replace("{", " ").replace("}", " ").replace("~", " ").replace("$", " ")
    body = re.sub(r"\s+", " ", body).strip()
    return body


def _word_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def verify_numbers(tex: str) -> tuple[list[tuple[str, bool, str]], int]:
    """Verify every expected number in text, tables, and S089 sensitivity against results/."""
    audit = json.loads((RESULTS_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    splits = json.loads((RESULTS_DIR / "subject_splits.json").read_text(encoding="utf-8"))
    w_sum = json.loads((RESULTS_DIR / "step_c_dev_summary.json").read_text(encoding="utf-8"))
    c_sum = json.loads((RESULTS_DIR / "step_c_dev_cross_summary.json").read_text(encoding="utf-8"))
    w_per = pd.read_csv(RESULTS_DIR / "step_c_dev_per_subject.csv")
    w_comp = pd.read_csv(RESULTS_DIR / "step_c_dev_comparisons.csv")
    c_comp = pd.read_csv(RESULTS_DIR / "step_c_dev_cross_comparisons.csv")
    frozen = json.loads((RESULTS_DIR / "step_e_frozen_config.json").read_text(encoding="utf-8"))
    t_dec = json.loads((RESULTS_DIR / "step_e_test_decoder_summary.json").read_text(encoding="utf-8"))
    t_eval = json.loads((RESULTS_DIR / "step_e_test_summary.json").read_text(encoding="utf-8"))
    win_df = pd.read_csv(RESULTS_DIR / "step_e_subject_win_counts.csv")
    syn_df = pd.read_csv(RESULTS_DIR / "step_e_synthetic_accuracy_sweep.csv")
    sens_df = pd.read_csv(RESULTS_DIR / "step_e_sensitivity_sweeps.csv")

    w_map = {(r["decoder"], r["task"]): r for r in w_sum["summaries"]}
    c_map = {(r["decoder"], r["task"]): r for r in c_sum["summaries"]}
    t_dec_map = {r["task"]: r for r in t_dec["task_summaries"]}
    t_eval_map = {(r["scenario"], r["strategy"]): r for r in t_eval["scenario_summaries"]}

    checks: list[tuple[str, str]] = []

    def expect(label: str, s: str) -> None:
        checks.append((label, s))

    # Cohort & splits
    expect("total_audited", str(audit["n_total_subjects"]))
    expect("n_excluded", str(audit["n_excluded"]))
    expect("n_included", str(audit["n_included"]))
    expect("n_dev", str(splits["n_dev"]))
    expect("n_test", str(splits["n_test"]))
    expect("binom_4class_pct", "33.33")
    expect("binom_4class_p", "0.047284")
    expect("binom_2class_pct", "64.44")
    expect("binom_2class_p", "0.036227")

    # Dev selection exact numbers + SD precision
    riem_sd = float(w_per[(w_per["decoder"] == "RiemTS+LR") & (w_per["task"] == "4class")]["accuracy"].std(ddof=1))
    csp_sd = float(w_per[(w_per["decoder"] == "CSP+LDA") & (w_per["task"] == "4class")]["accuracy"].std(ddof=1))
    expect("dev_riem_sd_4dp", f"{riem_sd*100:.4f}")
    expect("dev_csp_sd_4dp", f"{csp_sd*100:.4f}")

    for dec in ("RiemTS+LR", "CSP+LDA", "EEGNet"):
        r = w_map[(dec, "4class")]
        expect(f"dev_within_{dec}_acc", f"{r['accuracy']['mean']*100:.2f}")
        expect(f"dev_within_{dec}_sd", f"{r['accuracy']['sd']*100:.2f}")
        expect(f"dev_within_{dec}_sig", f"{r['n_binom_sig']}/32")
    expect("dev_within_riem_lr_2cls", f"{w_map[('RiemTS+LR', 'lr_2class')]['accuracy']['mean']*100:.2f}")
    expect("dev_within_riem_ff_2cls", f"{w_map[('RiemTS+LR', 'ff_2class')]['accuracy']['mean']*100:.2f}")
    expect("dev_within_riem_brier", f"{w_map[('RiemTS+LR', '4class')]['brier_dev_loso_temp']['mean']:.3f}")
    expect("dev_within_riem_bss", f"{w_map[('RiemTS+LR', '4class')]['brier_skill_cal']['mean']:+.3f}")
    expect("dev_within_csp_raw_nll", f"{w_map[('CSP+LDA', '4class')]['logloss_raw']['mean']:.3f}")
    expect("dev_within_csp_raw_bss", f"{w_map[('CSP+LDA', '4class')]['brier_skill_raw']['mean']:+.3f}")

    for dec in ("RiemTS+LR_CrossCal", "RiemTS+LR_CrossRecenter", "EEGNet_CrossFinetuned", "EEGNet_CrossZeroShot"):
        r = c_map[(dec, "4class")]
        expect(f"dev_cross_{dec}_acc", f"{r['accuracy']['mean']*100:.2f}")
        expect(f"dev_cross_{dec}_sd", f"{r['accuracy']['sd']*100:.2f}")
        expect(f"dev_cross_{dec}_sig", f"{r['n_binom_sig']}/32")
    expect("dev_crosscal_brier_bss", f"{c_map[('RiemTS+LR_CrossCal', '4class')]['brier_skill_cal']['mean']:+.3f}")

    # Cold-start Dev ablation & frozen prior
    cs = frozen["cold_start_dev_ablation"]
    expect("cold_start_prior_press", f"{cs[0]['early15_mean_presses']:.3f}")
    expect("cold_start_noprior_press", f"{cs[1]['early15_mean_presses']:.3f}")
    expect("dev_prior_device_states", f"{frozen['population_prior_reliabilities'][2]:.3f}")
    expect("frozen_alpha", f"{frozen['selected_alpha']:.2f}")
    expect("frozen_lr", f"{frozen['selected_learning_rate']:.2f}")

    # Held-Out Test MI Decoder + S089 sensitivity + Per-Command Error Rates
    for task in ("4class", "lr_2class", "ff_2class"):
        r = t_dec_map[task]
        expect(f"test_{task}_acc", f"{r['accuracy']['mean']*100:.2f}")
        expect(f"test_{task}_sd", f"{r['accuracy']['sd']*100:.2f}")
        expect(f"test_{task}_s089_excl_acc", f"{r['accuracy_excl_s089']['mean']*100:.2f}")
        expect(f"test_{task}_sig", f"{r['n_binom_sig']}/73")
    expect("test_4class_brier", f"{t_dec_map['4class']['brier_cal']['mean']:.3f}")
    expect("test_4class_bss", f"{t_dec_map['4class']['brier_skill_cal']['mean']:+.3f}")
    expect("test_4class_nll", f"{t_dec_map['4class']['logloss_cal']['mean']:.3f}")
    expect("test_4class_ece", f"{t_dec_map['4class']['ece_cal']['mean']:.3f}")

    for cname in CLASS_NAMES:
        st = t_dec["per_class_error_summary"][cname]
        expect(f"test_err_{cname}_mean", f"{st['mean']*100:.2f}")
        expect(f"test_err_{cname}_sd", f"{st['sd']*100:.2f}")

    # Held-Out Test Table II (all 6 scenarios + S089 stationary sensitivity)
    expect(
        "s089_excl_stationary_learned_presses",
        f"{t_eval_map[('stationary_heterogeneous', 'learned_multi_cue')]['mean_presses_capped_excl_s089']['mean']:.3f}",
    )
    scen_strats = [
        ("stationary_heterogeneous", ("fixed_menu", "device_state_only", "fixed_equal_weights", "learned_multi_cue", "oracle")),
        ("abrupt_drift", ("fixed_equal_weights", "learned_multi_cue")),
        ("misleading_cues", ("fixed_equal_weights", "learned_multi_cue")),
        ("gradual_drift", ("fixed_equal_weights", "learned_multi_cue")),
        ("uniform_cues", ("fixed_equal_weights", "learned_multi_cue")),
        ("very_noisy_home", ("fixed_equal_weights", "learned_multi_cue")),
    ]
    for scen, strats in scen_strats:
        for st in strats:
            row = t_eval_map[(scen, st)]
            expect(f"{scen}_{st}_press", f"{row['mean_presses_capped']['mean']:.3f}")
            expect(f"{scen}_{st}_comp", f"{row['completion_rate']['mean']*100:.1f}")
            expect(f"{scen}_{st}_wrong", f"{row['mean_wrong_executions']['mean']:.3f}")

    # k/73 subjects favored & paired effects (learned vs equal, fixed, device)
    for scen in ("stationary_heterogeneous", "abrupt_drift", "misleading_cues", "gradual_drift", "uniform_cues", "very_noisy_home"):
        w_eq = win_df[
            (win_df["scenario"] == scen)
            & (win_df["metric"] == "mean_presses_capped")
            & (win_df["strategy_a"] == "learned_multi_cue")
            & (win_df["strategy_b"] == "fixed_equal_weights")
        ].iloc[0]
        expect(f"{scen}_k73_vs_eq", f"{int(w_eq['k_a_favored'])}/73")
        expect(f"{scen}_diff_vs_eq", f"{w_eq['mean_diff']:+.3f}")
        expect(f"{scen}_dz_vs_eq", f"{w_eq['cohens_dz']:+.2f}")

    # Synthetic & sensitivity key numbers
    for acc, st in [(0.25, "learned_multi_cue"), (0.25, "fixed_equal_weights"), (0.25, "fixed_menu")]:
        val = float(syn_df[(syn_df["decoder_accuracy"] == acc) & (syn_df["strategy"] == st)]["presses_mean"].iloc[0])
        expect(f"syn_{acc}_{st}", f"{val:.2f}")
    for grp, s_val, st in [
        ("n_noisy_cues", 0.0, "fixed_equal_weights"),
        ("n_noisy_cues", 0.0, "learned_multi_cue"),
        ("n_noisy_cues", 6.0, "device_state_only"),
        ("n_noisy_cues", 6.0, "learned_multi_cue"),
        ("menu_size", 8.0, "learned_multi_cue"),
        ("menu_size", 16.0, "learned_multi_cue"),
        ("learning_rate", 0.05, "learned_multi_cue"),
        ("learning_rate", 0.35, "learned_multi_cue"),
    ]:
        val = float(
            sens_df[(sens_df["group"] == grp) & (sens_df["setting"].astype(float) == s_val) & (sens_df["strategy"] == st)][
                "presses_mean"
            ].iloc[0]
        )
        expect(f"sens_{grp}_{s_val}_{st}", f"{val:.2f}")

    results: list[tuple[str, bool, str]] = []
    # Normalize minor LaTeX formatting variants (e.g. '+' sign)
    tex_norm = tex.replace("{+}", "+")
    n_fail = 0
    for label, target in checks:
        found = (target in tex_norm) or (target.lstrip("+") in tex_norm)
        if not found:
            n_fail += 1
        results.append((label, found, target))
    return results, n_fail


def check_ngram_overlap(tex: str, n: int = 8) -> list[dict]:
    """Compute max exact word n-gram overlap against fetched sources and earlier_docs."""
    paper_tokens = _word_tokens(_strip_latex(tex))
    paper_grams = {tuple(paper_tokens[i : i + n]) for i in range(max(0, len(paper_tokens) - n + 1))}

    candidate_dirs = [
        RESULTS_DIR / "literature_sources" / "texts",
        PROJECT_ROOT / "research_workspace" / "extracted_content",
        PROJECT_ROOT / "earlier_docs",
    ]
    rows: list[dict] = []
    for d in candidate_dirs:
        if not d.exists():
            continue
        for fp in sorted(d.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in (".txt", ".md", ".tex"):
                continue
            src_tokens = _word_tokens(fp.read_text(encoding="utf-8", errors="ignore"))
            src_grams = {tuple(src_tokens[i : i + n]) for i in range(max(0, len(src_tokens) - n + 1))}
            hits = paper_grams & src_grams
            if hits:
                rows.append({"file": str(fp.relative_to(PROJECT_ROOT)), "overlap_8grams": len(hits), "sample": " ".join(next(iter(hits)))})
            else:
                rows.append({"file": str(fp.relative_to(PROJECT_ROOT)), "overlap_8grams": 0, "sample": ""})
    return rows


def _extract_all_result_number_strings() -> set[str]:
    """Collect formatted representations (1-4 dp + x100 percentages) of every numeric value in results/."""
    nums: list[float] = []

    def _walk(obj) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            nums.append(float(obj))
        elif isinstance(obj, list):
            for x in obj:
                _walk(x)
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)

    for jf in RESULTS_DIR.glob("*.json"):
        _walk(json.loads(jf.read_text(encoding="utf-8")))
    for cf in RESULTS_DIR.glob("*.csv"):
        df = pd.read_csv(cf)
        for col in df.select_dtypes(include=["number"]).columns:
            nums.extend(df[col].dropna().astype(float).tolist())

    # Include known experimental setup constants documented in PLAN.md / DATA_AUDIT
    nums.extend([160.0, 128.0, 3.99375, 106.0, 2.975, 0.05, 0.750, 0.500, 0.98, 2.5, 3.0, 0.001, 0.60, 0.90, 0.02, 0.14, 0.12, 0.20, 0.35, 0.50, 0.70, 0.92])
    tokens: set[str] = set()
    for val in nums:
        for scale in (1.0, 100.0):
            v = abs(val) * scale
            for dp in (1, 2, 3, 4, 5, 6):
                tokens.add(f"{v:.{dp}f}")
    return tokens


def audit_all_tex_decimals(tex: str) -> list[str]:
    """Flag any decimal number in prose/tables that does not appear in saved results/ or documented constants."""
    allowed = _extract_all_result_number_strings()
    stripped = _strip_latex(tex)
    decimals = re.findall(r"\b\d+\.\d+\b", stripped)
    # Ignore section/table formatting or explicit tolerances if any
    unmatched = [d for d in sorted(set(decimals)) if d not in allowed]
    return unmatched


def main() -> int:
    tex_path = PROJECT_ROOT / "paper" / "main.tex"
    tex = tex_path.read_text(encoding="utf-8")

    num_res, n_fail = verify_numbers(tex)
    print(f"Number-Match Verification (forward): {len(num_res) - n_fail}/{len(num_res)} exact matches (missing/mismatch: {n_fail})")
    for label, ok, target in num_res:
        if not ok:
            print(f"  MISSING [{label}]: expected '{target}'")

    unmatched_decimals = audit_all_tex_decimals(tex)
    print(f"Decimal Audit (reverse, every x.y float in paper vs results/): {len(unmatched_decimals)} unmatched {unmatched_decimals}")

    overlaps = check_ngram_overlap(tex, n=8)
    print(f"\n8-Gram Overlap Verification against {len(overlaps)} source/reference files:")
    max_ov = max((r["overlap_8grams"] for r in overlaps), default=0)
    print(f"  Max 8-gram matches with any single source: {max_ov}")
    for r in sorted(overlaps, key=lambda x: x["overlap_8grams"], reverse=True)[:10]:
        print(f"  {r['overlap_8grams']:3d} | {r['file']} | {r['sample']}")

    # Save audit summary
    out = {
        "number_checks_total": len(num_res),
        "number_checks_passed": len(num_res) - n_fail,
        "number_checks_failed": n_fail,
        "missing": [{"label": lbl, "expected": tgt} for lbl, ok, tgt in num_res if not ok],
        "unmatched_decimals_in_tex": unmatched_decimals,
        "ngram_n": 8,
        "ngram_files_checked": len(overlaps),
        "ngram_max_overlap": max_ov,
        "ngram_details": overlaps,
    }
    (RESULTS_DIR / "step_h_paper_verification.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0 if (n_fail == 0 and len(unmatched_decimals) == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
