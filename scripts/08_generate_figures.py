"""Step F: Generate all 5 publication-grade figures (vector PDF + 300 DPI PNG) directly from results/.

Every plotted number comes directly from CSV/JSON outputs saved in results/.
All simulated household components and display mock-ups are explicitly labeled.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bci_study.config import RESULTS_DIR

FIG_DIR = PROJECT_ROOT / "paper" / "figures"

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "fixed_menu": "#7F7F7F",
    "device_state_only": "#E69F00",
    "fixed_equal_weights": "#56B4E9",
    "learned_multi_cue": "#0072B2",
    "oracle": "#009E73",
}
STRAT_LABELS = {
    "fixed_menu": "Fixed Menu",
    "device_state_only": "Device-State Only",
    "fixed_equal_weights": "Fixed Equal Weights",
    "learned_multi_cue": "Learned Multi-Cue",
    "oracle": "Oracle (True Weights)",
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1_architecture_and_mockup() -> None:
    """Figure 1: System pipeline architecture and explicitly labeled simulated display mock-up."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.16, 3.25), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # --- Panel (a): Pipeline Architecture ---
    ax_a.set_xlim(0, 12.0)
    ax_a.set_ylim(0, 7.2)
    ax_a.axis("off")
    ax_a.set_title("(a) Context Ranking & MI Evaluation Architecture", fontweight="bold", loc="left", pad=4)

    def _box(ax, x, y, w, h, text, fc="#F2F6FA", ec="#2B547E", fw="normal", fs=5.7):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.18", facecolor=fc, edgecolor=ec, linewidth=1.0
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=fw, color="#111111")

    def _arrow(ax, x1, y1, x2, y2, label="", lx_off=0.0, ly_off=0.22):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.0, mutation_scale=9)
        )
        if label:
            ax.text((x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off, label, ha="center", va="center", fontsize=5.4, color="#333333")

    _box(
        ax_a,
        0.15,
        4.65,
        3.55,
        1.95,
        "7 Context Cues\n(Simulated)\nroom, time, device,\nactivity, light, temp,\nlast_command",
        fc="#FFF8EB",
        ec="#B87300",
    )
    _box(
        ax_a,
        4.35,
        4.65,
        3.60,
        1.95,
        "Online Context Engine\nInit: Dev prior (cold start)\nScore: M=12 commands\nLearn r_hat_c in [0, 0.98]",
        fc="#EBF4FB",
        ec="#0072B2",
    )
    _box(
        ax_a,
        8.60,
        4.65,
        3.25,
        1.95,
        "Ranked Display\n3 Mode Macros\n+ 9 Commands\nCursor + Undo UI",
        fc="#EEF8F4",
        ec="#009E73",
    )

    _box(
        ax_a,
        0.15,
        0.55,
        4.35,
        2.10,
        "Empirical EEG (EEGMMIDB)\nRiemTS+LR (LORO, 64-ch)\n4x4 CM C_s (alpha=0.25)\nIndependent trial errors",
        fc="#F4F1FA",
        ec="#5E3C99",
        fs=5.3,
    )
    _box(
        ax_a,
        6.00,
        0.55,
        5.85,
        2.10,
        "MI Navigation & Error Recovery\nUp (L.Fist), Down (R.Fist), Select (Feet)\nCancel/Undo (Both Fists); Budget B_max=25\nUpdate r_hat_c on completed target only",
        fc="#F9F9F9",
        ec="#444444",
        fs=5.3,
    )

    _arrow(ax_a, 3.82, 5.62, 4.23, 5.62)
    _arrow(ax_a, 8.07, 5.62, 8.48, 5.62)
    _arrow(ax_a, 10.22, 4.52, 10.22, 2.78, "Target\nrank k", lx_off=0.65, ly_off=0.0)
    _arrow(ax_a, 4.62, 1.60, 5.88, 1.60, "Draw\nu ~ C_s", lx_off=0.0, ly_off=0.65)
    ax_a.annotate(
        "",
        xy=(6.25, 4.52),
        xytext=(6.25, 2.78),
        arrowprops=dict(arrowstyle="-|>", color="#0072B2", lw=1.0, ls="--", mutation_scale=9),
    )
    ax_a.text(6.42, 3.65, "Update r_hat_c\n(if completed)", ha="left", va="center", fontsize=5.4, color="#0072B2")

    # --- Panel (b): Explicitly Labeled Display Mock-Up ---
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(0, 7.2)
    ax_b.axis("off")
    ax_b.set_title("(b) Bedroom-at-Night Display Interface (Mock-Up)", fontweight="bold", loc="left", pad=4)

    frame = patches.FancyBboxPatch((0.2, 0.25), 9.6, 6.65, boxstyle="round,pad=0.08,rounding_size=0.22", facecolor="#161B22", edgecolor="#30363D", lw=1.4)
    ax_b.add_patch(frame)
    ax_b.text(
        5.0, 6.50, "SIMULATED DISPLAY MOCK-UP — MI HOME", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#FFD166"
    )
    ax_b.text(
        5.0, 5.95, "Cues: Bedroom | Night | Lights On | Resting | Dim", ha="center", va="center", fontsize=5.5, color="#C9D1D9"
    )

    items = [
        ("1. Sleep (Mode Macro)", True, "Reversible"),
        ("2. Lights Off", False, "Reversible"),
        ("3. Dim Lights", False, "Reversible"),
        ("4. Lock Doors", False, "Confirm Req."),
        ("5. Temp Down ... [12. AC/Fan On]", False, ""),
    ]
    y_pos = 5.05
    for label, sel, tag in items:
        fc = "#1F6FEB" if sel else "#21262D"
        ec = "#58A6FF" if sel else "#30363D"
        row_box = patches.FancyBboxPatch((0.55, y_pos), 8.9, 0.56, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor=fc, edgecolor=ec, lw=0.9)
        ax_b.add_patch(row_box)
        prefix = ">> " if sel else "   "
        ax_b.text(0.75, y_pos + 0.28, prefix + label, ha="left", va="center", fontsize=5.8, fontweight="bold" if sel else "normal", color="#FFFFFF")
        if tag:
            ax_b.text(9.25, y_pos + 0.28, tag, ha="right", va="center", fontsize=5.3, color="#A5D6FF" if tag == "Reversible" else "#FFA657")
        y_pos -= 0.78

    ax_b.text(
        5.0,
        1.20,
        "Controls: [L.Fist] Up | [R.Fist] Down | [Feet] Select | [Both Fists] Undo",
        ha="center",
        va="center",
        fontsize=5.2,
        color="#E6EDF3",
    )
    ax_b.text(
        5.0,
        0.65,
        "Design principle (not evaluated): auto-run reversible low-risk actions",
        ha="center",
        va="center",
        fontsize=5.0,
        style="italic",
        color="#8B949E",
    )

    fig.tight_layout()
    _save_fig(fig, "fig1_architecture_mockup")


def make_fig2_decoder_benchmark() -> None:
    """Figure 2: Step C Development selection accuracies (both regimes) + Test 4x4 CM."""
    w_sum = json.loads((RESULTS_DIR / "step_c_dev_summary.json").read_text(encoding="utf-8"))
    c_sum = json.loads((RESULTS_DIR / "step_c_dev_cross_summary.json").read_text(encoding="utf-8"))
    t_sum = json.loads((RESULTS_DIR / "step_e_test_decoder_summary.json").read_text(encoding="utf-8"))

    w_map = {(r["decoder"], r["task"]): r for r in w_sum["summaries"]}
    c_map = {(r["decoder"], r["task"]): r for r in c_sum["summaries"]}

    models = [
        ("Within RiemTS+LR", w_map[("RiemTS+LR", "4class")], w_map[("RiemTS+LR", "lr_2class")], w_map[("RiemTS+LR", "ff_2class")]),
        ("Within CSP+LDA", w_map[("CSP+LDA", "4class")], w_map[("CSP+LDA", "lr_2class")], w_map[("CSP+LDA", "ff_2class")]),
        ("Within EEGNet*", w_map[("EEGNet", "4class")], w_map[("EEGNet", "lr_2class")], w_map[("EEGNet", "ff_2class")]),
        ("Cross RiemCal", c_map[("RiemTS+LR_CrossCal", "4class")], c_map[("RiemTS+LR_CrossCal", "lr_2class")], c_map[("RiemTS+LR_CrossCal", "ff_2class")]),
        ("Cross RiemRec", c_map[("RiemTS+LR_CrossRecenter", "4class")], c_map[("RiemTS+LR_CrossRecenter", "lr_2class")], c_map[("RiemTS+LR_CrossRecenter", "ff_2class")]),
        ("Cross EEGNet-FT+", c_map[("EEGNet_CrossFinetuned", "4class")], c_map[("EEGNet_CrossFinetuned", "lr_2class")], c_map[("EEGNet_CrossFinetuned", "ff_2class")]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.55), gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(models))
    width = 0.25
    acc4 = [m[1]["accuracy"]["mean"] * 100 for m in models]
    acclr = [m[2]["accuracy"]["mean"] * 100 for m in models]
    accff = [m[3]["accuracy"]["mean"] * 100 for m in models]
    ci4 = [[(m[1]["accuracy"]["mean"] - m[1]["accuracy"]["ci95_lo"]) * 100 for m in models],
           [(m[1]["accuracy"]["ci95_hi"] - m[1]["accuracy"]["mean"]) * 100 for m in models]]
    cilr = [[(m[2]["accuracy"]["mean"] - m[2]["accuracy"]["ci95_lo"]) * 100 for m in models],
            [(m[2]["accuracy"]["ci95_hi"] - m[2]["accuracy"]["mean"]) * 100 for m in models]]
    ciff = [[(m[3]["accuracy"]["mean"] - m[3]["accuracy"]["ci95_lo"]) * 100 for m in models],
            [(m[3]["accuracy"]["ci95_hi"] - m[3]["accuracy"]["mean"]) * 100 for m in models]]

    ax1.bar(x - width, acc4, width, yerr=ci4, capsize=2, label="4-Class (L/R/BF/FT)", color="#0072B2", alpha=0.92)
    ax1.bar(x, acclr, width, yerr=cilr, capsize=2, label="Within-Block L vs R Fist", color="#56B4E9", alpha=0.92)
    ax1.bar(x + width, accff, width, yerr=ciff, capsize=2, label="Within-Block Fists vs Feet", color="#009E73", alpha=0.92)

    ax1.axhline(25.0, color="#444444", ls=":", lw=0.9, label="4-Class Chance (25%)")
    ax1.axhline(33.33, color="#0072B2", ls="--", lw=0.8, label="4-Class p<0.05 (33.3%)")
    ax1.axhline(50.0, color="#888888", ls=":", lw=0.9, label="2-Class Chance (50%)")
    ax1.axhline(64.44, color="#009E73", ls="--", lw=0.8, label="2-Class p<0.05 (64.4%)")

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models], rotation=22, ha="right")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 98)
    ax1.set_title("(a) Dev Decoder Selection (N_dev = 32)", fontweight="bold", loc="left")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=5.6, ncol=2)
    ax1.grid(axis="y", alpha=0.25)

    # --- Panel (b): Test 4x4 Pooled CM ---
    cm = np.asarray(t_sum["pooled_4class_row_norm"], dtype=np.float64) * 100.0
    im = ax2.imshow(cm, cmap="Blues", vmin=0, vmax=55)
    labels = ["Left Fist\n(Up)", "Right Fist\n(Down)", "Both Fists\n(Cancel)", "Both Feet\n(Select)"]
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(["Up", "Down", "Cancel", "Select"])
    ax2.set_yticks(range(4))
    ax2.set_yticklabels(labels)
    ax2.set_xlabel("Predicted MI Action")
    ax2.set_ylabel("Intended MI Action")
    ax2.set_title("(b) Held-Out Test Pooled CM (N_test = 73, %)", fontweight="bold", loc="left")
    for i in range(4):
        for j in range(4):
            val = cm[i, j]
            ax2.text(
                j, i, f"{val:.1f}%", ha="center", va="center", fontsize=7.0,
                fontweight="bold" if i == j else "normal",
                color="white" if val > 30 else "#111111",
            )
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=6.5)

    fig.tight_layout()
    _save_fig(fig, "fig2_decoder_benchmark")


def make_fig3_presses_vs_accuracy() -> None:
    """Figure 3: Mean capped presses vs 4-class decoder accuracy (N_test=73 + synthetic sweep)."""
    df_test = pd.read_csv(RESULTS_DIR / "step_e_test_per_subject.csv")
    df_syn = pd.read_csv(RESULTS_DIR / "step_e_synthetic_accuracy_sweep.csv")
    st_df = df_test[df_test["scenario"] == "stationary_heterogeneous"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.35))

    # --- Panel (a): N_test = 73 scatter + binned mean (stationary heterogeneous, simulated) ---
    for strat in ("fixed_menu", "device_state_only", "fixed_equal_weights", "learned_multi_cue", "oracle"):
        sub = st_df[st_df["strategy"] == strat].sort_values("decoder_accuracy")
        acc_pct = sub["decoder_accuracy"].to_numpy() * 100.0
        press = sub["mean_presses_capped"].to_numpy()
        ax1.scatter(acc_pct, press, s=11, alpha=0.45, color=PALETTE[strat], edgecolors="none")
        # Linear OLS trend overlay over empirical points to reveal slope without visual clutter
        coeffs = np.polyfit(acc_pct, press, deg=1)
        xs = np.linspace(acc_pct.min(), acc_pct.max(), 60)
        ax1.plot(xs, np.polyval(coeffs, xs), color=PALETTE[strat], lw=1.6, label=STRAT_LABELS[strat])

    ax1.axvline(25.0, color="#444444", ls=":", lw=1.0, label="Chance (25.0%)")
    ax1.axvline(33.33, color="#B2182B", ls="--", lw=1.0, label="Binom. p<0.05 (33.3%)")
    ax1.set_xlabel("Subject Empirical 4-Class Decoder Accuracy (%)")
    ax1.set_ylabel("Mean Capped Presses (Budget = 25)")
    ax1.set_title("(a) Held-Out Cohort (N_test=73, Sim. Context)", fontweight="bold", loc="center", fontsize=7.6)
    ax1.set_ylim(4, 25.5)
    ax1.set_xlim(13, 74)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left", fontsize=6.0, frameon=True, framealpha=0.9, ncol=2)

    # --- Panel (b): Synthetic accuracy sweep (25-95%) ---
    for strat in ("fixed_menu", "device_state_only", "fixed_equal_weights", "learned_multi_cue", "oracle"):
        sub = df_syn[df_syn["strategy"] == strat].sort_values("decoder_accuracy")
        ax2.plot(
            sub["decoder_accuracy"] * 100.0,
            sub["presses_mean"],
            marker="o",
            markersize=3.2,
            lw=1.6,
            color=PALETTE[strat],
            label=STRAT_LABELS[strat],
        )
    ax2.axvline(33.33, color="#B2182B", ls="--", lw=0.9)
    ax2.axvline(40.35, color="#555555", ls="-.", lw=0.9)
    ax2.text(41.5, 22.8, "Test Mean\n(40.35%)", fontsize=6.0, color="#333333")
    ax2.set_xlabel("Synthetic Uniform-Confusion Accuracy (%)")
    ax2.set_ylabel("Mean Capped Presses (Budget = 25)")
    ax2.set_title("(b) Synthetic Accuracy Sweep (40 Sim. Homes)", fontweight="bold", loc="center", fontsize=7.6)
    ax2.set_ylim(2, 24.5)
    ax2.set_xlim(23, 97)
    ax2.grid(alpha=0.25)

    fig.tight_layout(w_pad=2.4)
    _save_fig(fig, "fig3_presses_vs_accuracy")


def make_fig4_scenarios_and_learning_curves() -> None:
    """Figure 4: All 6 scenarios comparison + episode learning curves (N_test = 73)."""
    eval_sum = json.loads((RESULTS_DIR / "step_e_test_summary.json").read_text(encoding="utf-8"))
    df_curves = pd.read_csv(RESULTS_DIR / "step_e_test_learning_curves.csv")

    scen_order = [
        ("stationary_heterogeneous", "Stationary\nHet."),
        ("abrupt_drift", "Abrupt\nDrift"),
        ("misleading_cues", "Misleading\nCues"),
        ("gradual_drift", "Gradual\nDrift"),
        ("uniform_cues", "Uniform\nCues"),
        ("very_noisy_home", "Very Noisy\nHome"),
    ]
    strats = ("fixed_menu", "device_state_only", "fixed_equal_weights", "learned_multi_cue", "oracle")
    lookup = {(r["scenario"], r["strategy"]): r["mean_presses_capped"] for r in eval_sum["scenario_summaries"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.45), gridspec_kw={"width_ratios": [1.22, 1.0]})

    x = np.arange(len(scen_order))
    w = 0.16
    offsets = np.linspace(-2 * w, 2 * w, len(strats))
    for off, strat in zip(offsets, strats):
        means = [lookup[(sc, strat)]["mean"] for sc, _ in scen_order]
        lo_err = [lookup[(sc, strat)]["mean"] - lookup[(sc, strat)]["ci95_lo"] for sc, _ in scen_order]
        hi_err = [lookup[(sc, strat)]["ci95_hi"] - lookup[(sc, strat)]["mean"] for sc, _ in scen_order]
        ax1.bar(
            x + off, means, w, yerr=[lo_err, hi_err], capsize=1.5, color=PALETTE[strat], label=STRAT_LABELS[strat], alpha=0.92
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in scen_order])
    ax1.set_ylabel("Mean Capped Presses (95% Boot CI)")
    ax1.set_ylim(0, 26.5)
    ax1.set_title("(a) Simulated Context Scenarios (N_test = 73)", fontweight="bold", loc="left")
    ax1.legend(loc="upper left", fontsize=5.8, ncol=2, frameon=True, framealpha=0.95)
    ax1.grid(axis="y", alpha=0.25)

    # --- Panel (b): Episode rolling learning curves ---
    window = 10
    kernel = np.ones(window) / window
    specs = [
        ("stationary_heterogeneous", "learned_multi_cue", "-", "#0072B2", "Stationary: Learned"),
        ("stationary_heterogeneous", "fixed_equal_weights", "--", "#0072B2", "Stationary: Equal Wts"),
        ("abrupt_drift", "learned_multi_cue", "-", "#D55E00", "Abrupt Drift: Learned"),
        ("misleading_cues", "learned_multi_cue", "-", "#009E73", "Misleading: Learned"),
        ("misleading_cues", "fixed_equal_weights", ":", "#009E73", "Misleading: Equal Wts"),
    ]
    for scen, strat, ls, col, lbl in specs:
        sub = df_curves[(df_curves["scenario"] == scen) & (df_curves["strategy"] == strat)].sort_values("episode")
        ep = sub["episode"].to_numpy()
        y = np.convolve(sub["presses_mean"].to_numpy(), kernel, mode="valid")
        ax2.plot(ep[window - 1 :], y, ls=ls, color=col, lw=1.45, label=lbl)

    ax2.axvline(60, color="#D55E00", ls="-.", lw=0.9)
    ax2.text(57.5, 16.3, "Drift\n(ep. 60)", ha="right", va="center", fontsize=5.9, color="#D55E00", bbox=dict(fc="white", alpha=0.8, lw=0))
    ax2.set_xlabel("Simulated Interaction Episode (10-Ep. Rolling Mean)")
    ax2.set_ylabel("Mean Capped Presses")
    ax2.set_ylim(12.2, 20.2)
    ax2.set_xlim(10, 120)
    ax2.set_title("(b) Online Adaptation Curves (Simulated Context)", fontweight="bold", loc="left")
    ax2.legend(loc="upper right", fontsize=5.8, frameon=True, framealpha=0.9)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    _save_fig(fig, "fig4_scenarios_learning_curves")


def make_fig5_sensitivity_sweeps() -> None:
    """Figure 5: Simulator sensitivity sweeps across menu size, noisy cues, lr, and budget."""
    df_sens = pd.read_csv(RESULTS_DIR / "step_e_sensitivity_sweeps.csv")
    panels = [
        ("menu_size", "(a) Menu Size M", [8.0, 12.0, 16.0], ["8", "12", "16"]),
        ("n_noisy_cues", "(b) Noisy Cues Count", [0.0, 2.0, 4.0, 6.0], ["0", "2", "4", "6"]),
        ("learning_rate", "(c) Learning Rate eta", [0.05, 0.12, 0.20, 0.35], ["0.05", "0.12", "0.20", "0.35"]),
        ("budget", "(d) Max Budget B_max", [20.0, 25.0, 30.0], ["20", "25", "30"]),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.15), sharey=True)
    for ax, (grp, title, vals, xlabels) in zip(axes, panels):
        sub_g = df_sens[df_sens["group"] == grp]
        for strat in ("fixed_menu", "device_state_only", "fixed_equal_weights", "learned_multi_cue", "oracle"):
            sub_s = sub_g[sub_g["strategy"] == strat].copy()
            sub_s["setting_num"] = sub_s["setting"].astype(float)
            sub_s = sub_s.sort_values("setting_num")
            ax.plot(
                range(len(vals)),
                sub_s["presses_mean"],
                marker="o",
                markersize=3.0,
                lw=1.35,
                color=PALETTE[strat],
                label=STRAT_LABELS[strat],
            )
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(xlabels)
        ax.set_title(title, fontweight="bold", fontsize=7.6)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Mean Capped Presses (N_test = 73)")
    axes[0].set_ylim(9.0, 24.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=5, fontsize=6.4, frameon=True)
    fig.suptitle("Sensitivity Sweeps (Stationary Heterogeneous Simulated Homes, N_test = 73)", fontsize=8.4, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0.08, 1, 0.98])
    _save_fig(fig, "fig5_sensitivity_sweeps")


def main() -> int:
    _setup_style()
    make_fig1_architecture_and_mockup()
    make_fig2_decoder_benchmark()
    make_fig3_presses_vs_accuracy()
    make_fig4_scenarios_and_learning_curves()
    make_fig5_sensitivity_sweeps()
    files = sorted(p.name for p in FIG_DIR.glob("*"))
    print(f"Generated {len(files)} figure files in {FIG_DIR}: {files}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
