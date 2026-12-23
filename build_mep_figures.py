"""Reproduce unified-palette manuscript data figures (Figs. 2-4) into results/figures/mep/.

Palette matches Fig. 1 (results/figures/mep/fig1_workflow.html):
- NAVY       #2B4C7E  (HC, Measured GT, GT Ceiling, negative Spearman)
- CRIMSON    #9E2A2B  (ICH, Closed-Form NVC, EB-NVC, ICH clinical markers, positive Spearman)
- TERRACOTTA #A06130  (HbO-Only, Acute IS pure-EEG t_pk)
- SAGE       #386641  (Combined NVC)
- SLATE      #6E6E6E  (EEG-Only, baseline models)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter
import numpy as np
import pandas as pd
from scipy.stats import sem, theilslopes

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import publication_figures as pf
from finalize_route_a import (
    compute_nested_loso_and_clinical,
    compute_reconstruction_benchmark,
    load_hefmi_dataset,
)

OUT_DIR = ROOT / "results" / "figures" / "mep"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#2B4C7E"
CRIMSON = "#9E2A2B"
TERRACOTTA = "#A06130"
SAGE = "#386641"
SLATE = "#6E6E6E"


def save_pdf(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print("Saved:", pdf_path)


@mpl.rc_context(pf.STYLE)
def build_fig2_pathology(records, bio_df) -> None:
    fig = plt.figure(figsize=(pf.WIDTH_IN, 2.15))
    gs = GridSpec(
        1, 4,
        figure=fig,
        width_ratios=[1.05, 0.96, 0.96, 1.58],
        left=0.070, right=0.988, bottom=0.20, top=0.82, wspace=0.46,
    )
    a, b, c, d = [fig.add_subplot(gs[0, idx]) for idx in range(4)]

    hc = bio_df[bio_df["is_patient"] == 0]
    ich = bio_df[bio_df["is_patient"] == 1]
    cohorts = [(0, "HC", hc, NAVY, "o"), (1, "ICH", ich, CRIMSON, "^")]

    rng = np.random.default_rng(42)
    for i, _, sub, color, marker in cohorts:
        nvc = sub["clean_gain"].to_numpy()
        violin = a.violinplot(nvc, positions=[i + 0.06], widths=0.58, showmeans=False, showmedians=False, showextrema=False)
        body = violin["bodies"][0]
        verts = body.get_paths()[0].vertices
        verts[:, 0] = np.maximum(verts[:, 0], i + 0.06)
        body.set(facecolor=color, edgecolor=color, alpha=0.20, linewidth=0.65)
        q1, med, q3 = np.quantile(nvc, [0.25, 0.5, 0.75])
        a.vlines(i + 0.06, q1, q3, color=color, lw=2.8, zorder=3)
        a.scatter(i + 0.06, med, s=16, color="white", edgecolor=color, lw=0.9, zorder=4)
        jit = rng.uniform(-0.07, 0.07, len(nvc))
        a.scatter(i - 0.14 + jit, nvc, s=10, marker=marker, facecolor="white", edgecolor=color, lw=0.72, zorder=3)
    a.set(
        xlim=(-0.48, 1.48), ylim=(0.0, 0.46),
        yticks=[0.0, 0.1, 0.2, 0.3, 0.4],
        xticks=[0, 1], xticklabels=["HC", "ICH"],
        ylabel=r"$\hat{R}_{\mathrm{amp}}$",
    )
    pf.sig_bracket(a, 0, 1, 0.395, 0.015, r"$p = 1.3\times 10^{-4}$", fs=7.2)
    pf.add_ieee_label(a, "a", "NVC ratio", x_offset_pt=-30)

    eeg_hc = hc["clean_x_std"].to_numpy() / hc["clean_x_std"].mean()
    eeg_ich = ich["clean_x_std"].to_numpy() / hc["clean_x_std"].mean()
    b.axhline(1.0, color=pf.LIGHT, lw=0.7, ls="--", zorder=1)
    pf.styled_box_strip(b, [eeg_hc, eeg_ich], [NAVY, CRIMSON], ["o", "^"], is_log=True)
    b.set_yscale("log")
    b.set(xlim=(-0.50, 1.50), ylim=(0.50, 8.8), xticks=[0, 1], xticklabels=["HC", "ICH"], ylabel="Norm. EEG")
    b.yaxis.set_major_locator(FixedLocator([0.6, 1, 2, 4, 6]))
    b.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    b.yaxis.set_minor_locator(NullLocator())
    pf.sig_bracket(b, 0, 1, 6.4, 0.65, r"$p = 0.015$", fs=7.2)
    pf.add_ieee_label(b, "b", "EEG amp.", x_offset_pt=-26)

    hbo_hc = hc["hbo_peak"].to_numpy() / hc["hbo_peak"].mean()
    hbo_ich = ich["hbo_peak"].to_numpy() / hc["hbo_peak"].mean()
    c.axhline(1.0, color=pf.LIGHT, lw=0.7, ls="--", zorder=1)
    pf.styled_box_strip(c, [hbo_hc, hbo_ich], [NAVY, CRIMSON], ["o", "^"], is_log=False)
    c.set(
        xlim=(-0.50, 1.50), ylim=(0.0, 2.22),
        yticks=[0.0, 0.5, 1.0, 1.5, 2.0],
        xticks=[0, 1], xticklabels=["HC", "ICH"],
        ylabel="Norm. HbO",
    )
    pf.sig_bracket(c, 0, 1, 1.88, 0.07, r"$p = 0.010$", fs=7.2)
    pf.add_ieee_label(c, "c", "HbO peak", x_offset_pt=-26)

    d.axvspan(0.0, 1.0, color=pf.FAINT, zorder=0)
    d.axvline(2.0, color=pf.LIGHT, ls=":", lw=0.7)
    d.axvline(9.0, color=pf.LIGHT, ls=":", lw=0.7)
    d.text(5.5, 1.47, "MI", ha="center", va="bottom", fontsize=7.4, color=SLATE)
    for i, name, _, color, marker in cohorts:
        rms = np.asarray([np.sqrt(np.mean(r.y_hbo**2, axis=1)).mean(0) for r in records if int(r.is_patient) == i])
        t = np.arange(rms.shape[1]) / 10.0
        center, spread = rms.mean(axis=0), sem(rms, axis=0)
        d.fill_between(t, center - spread, center + spread, color=color, alpha=0.16, lw=0)
        d.plot(
            t, center, color=color, lw=1.25, ls="-" if i == 0 else "--",
            marker=marker, markevery=[20, 50, 80], markersize=3.2,
            markerfacecolor="white", markeredgewidth=0.8, label=name,
        )
    d.legend(loc="lower right", bbox_to_anchor=(0.99, 0.03), handlelength=1.6, labelspacing=0.25)
    d.set(
        xlim=(0.0, 9.9), ylim=(0.0, 1.62),
        xticks=[0, 2, 4, 6, 8], yticks=[0.0, 0.5, 1.0, 1.5],
        xlabel="Time (s)", ylabel=r"RMS $\Delta$HbO ($\mu$M)",
    )
    pf.add_ieee_label(d, "d", "HbO time course", x_offset_pt=-26)
    save_pdf(fig, "fig2_nvc_pathology_comparison")


@mpl.rc_context(pf.STYLE)
def build_fig3_clinical(bio_df, roc_data, nested_res) -> None:
    fig = plt.figure(figsize=(pf.WIDTH_IN, 2.70))
    gs = GridSpec(
        1, 3, figure=fig, width_ratios=[1.10, 1.16, 1.10],
        left=0.068, right=0.988, bottom=0.16, top=0.87, wspace=0.40,
    )
    a = fig.add_subplot(gs[0, 0])
    gs_mid = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.05, 1.0], hspace=0.78)
    gs_hm = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_mid[0, 0], width_ratios=[1.0, 0.070], wspace=0.08)
    b, cax, c = fig.add_subplot(gs_hm[0, 0]), fig.add_subplot(gs_hm[0, 1]), fig.add_subplot(gs_mid[1, 0])
    d = fig.add_subplot(gs[0, 2])

    a.plot([0, 1], [0, 1], color=pf.LIGHT, ls=":", lw=0.8)
    for key, name, color, ls in [
        ("Strict Outer-Fold Closed-Form NVC", "Closed-form", CRIMSON, "-"),
        ("NVC Biomarkers", "Combined", SAGE, "-."),
        ("HbO-Only Features", "HbO", TERRACOTTA, ":"),
        ("EEG-Only Features", "EEG", SLATE, "--"),
    ]:
        curve = roc_data[key]
        auc_v = nested_res["nested_loso"][key]["auc"]
        a.step(curve["fpr"], curve["tpr"], where="post", color=color, ls=ls, lw=1.25, label=f"{name} ({auc_v:.3f})")

    cf_stats = nested_res["nested_loso"]["Strict Outer-Fold Closed-Form NVC"]
    a.scatter([1.0 - cf_stats["specificity"]], [cf_stats["sensitivity"]], s=28, color=CRIMSON, edgecolor="white", lw=0.7, zorder=5)
    a.legend(loc="lower right", bbox_to_anchor=(1.00, 0.02), labelspacing=0.22, fontsize=6.9, frameon=True, facecolor="white", edgecolor="none", framealpha=0.88)
    a.set(xlim=(0.0, 1.02), ylim=(0.0, 1.02), xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.25, 0.5, 0.75, 1], xlabel="1 − Specificity", ylabel="Sensitivity")
    for axis in (a.xaxis, a.yaxis):
        axis.set_major_formatter(StrMethodFormatter("{x:g}"))
    pf.add_ieee_label(a, "a", "ICH screening", x_offset_pt=-30)

    fdr = nested_res["clinical_ich_fdr"]
    keys = ["tau_mean", "res_ipsi", "clean_gain", "delta_tau_ipsi_contra"]
    endpoints = ["mrs", "mbi", "fma_ue"]
    mat, qmat = np.zeros((4, 3)), np.ones((4, 3))
    for i, key in enumerate(keys):
        for j, ep in enumerate(endpoints):
            row = fdr[ep][key]
            mat[i, j], qmat[i, j] = row["partial_spearman_rho"], row["partial_fdr_q"]

    signed_map = LinearSegmentedColormap.from_list("partial", [NAVY, "#F8F8F8", CRIMSON])
    im = b.imshow(mat, cmap=signed_map, vmin=-1.0, vmax=1.0, aspect="auto")
    for i in range(4):
        for j in range(3):
            rho, q = mat[i, j], qmat[i, j]
            suffix = "**" if q < 0.01 else "*" if q < 0.05 else ""
            b.text(j, i, f"{rho:+.2f}{suffix}", ha="center", va="center", fontsize=7.1, fontweight="bold" if suffix else "normal", color="white" if abs(rho) > 0.58 else pf.BLACK)
    b.set_xticks(range(3))
    b.set_xticklabels(["mRS", "MBI", "FMA"])
    b.set_yticks(range(4))
    b.set_yticklabels([r"$\bar{\tau}_{\mathrm{eff}}$", r"$r_{\mathrm{res}}$", r"$\hat{R}_{\mathrm{amp}}$", r"$\Delta\tau$"])
    b.tick_params(length=0, pad=3)
    b.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    b.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    b.grid(which="minor", color="white", linestyle="-", linewidth=0.9)
    b.tick_params(which="minor", bottom=False, left=False)
    for sp in b.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([-1, 0, 1])
    cb.ax.tick_params(labelsize=7.0, length=2, pad=1.5)
    cb.outline.set_linewidth(0.5)
    cb.set_label(r"$\rho$", fontsize=7.6, labelpad=1.5)
    pf.add_ieee_label(b, "b", r"Partial $\rho$", x_offset_pt=-28, y_offset_pt=4)

    ich = bio_df[bio_df["is_patient"] == 1]
    x_ms, y_mbi, mrs_vals = ich["delta_tau_ipsi_contra"].to_numpy() * 1000.0, ich["mbi"].to_numpy(), ich["mrs"].to_numpy()
    c.axhline(0.0, color=pf.LIGHT, lw=0.65, ls="--")
    pf.ordinal_beeswarm(c, mrs_vals, x_ms, CRIMSON, y_span=32.0, size=13.0)
    c.set(xlim=(0.45, 4.55), ylim=(-16.5, 20.5), xticks=[1, 2, 3, 4], xticklabels=["1", "2", "3", "4"], yticks=[-10, 0, 10], xlabel="mRS", ylabel=r"$\Delta\tau$ (ms)")
    pf.sig_bracket(c, 1.0, 3.5, 14.5, 1.4, r"$p = 0.045$", fs=7.1)
    pf.add_ieee_label(c, "c", "mRS", x_offset_pt=-28, y_offset_pt=5)

    d.axvline(0.0, color=pf.LIGHT, lw=0.65, ls=":")
    fit_x = np.linspace(x_ms.min(), x_ms.max(), 80)
    ts_res = theilslopes(y_mbi, x_ms)
    rng = np.random.default_rng(42)
    boot_ts = [theilslopes(y_mbi[ids], x_ms[ids]).slope * fit_x + theilslopes(y_mbi[ids], x_ms[ids]).intercept for ids in (rng.integers(0, len(x_ms), size=len(x_ms)) for _ in range(1000)) if np.std(x_ms[ids]) > 1e-5]
    lo, hi = np.percentile(boot_ts, [2.5, 97.5], axis=0)
    d.fill_between(fit_x, lo, hi, color=CRIMSON, lw=0, alpha=0.15)
    d.plot(fit_x, ts_res.slope * fit_x + ts_res.intercept, color=CRIMSON, lw=1.15)
    for side, marker in [("Left", "o"), ("Right", "s"), ("Brainstem", "^")]:
        sub = ich[ich["lesion_side"] == side]
        d.scatter(sub["delta_tau_ipsi_contra"] * 1000.0, sub["mbi"], marker=marker, s=16, edgecolor=CRIMSON, facecolor="white", lw=0.85, label=side, zorder=3)
    d.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), labelspacing=0.20, handlelength=1.0, fontsize=7.0)
    d.text(0.04, 0.06, r"$\rho_{\mathrm{adj}} = -0.75^{**}$", transform=d.transAxes, fontsize=7.4, color=pf.BLACK, va="bottom", ha="left")
    d.set(xlim=(-15.0, 14.0), ylim=(0.0, 106.0), xticks=[-10, 0, 10], yticks=[0, 25, 50, 75, 100], xlabel=r"$\Delta\tau$ (ms)", ylabel="MBI")
    pf.add_ieee_label(d, "d", "MBI", x_offset_pt=-28)
    save_pdf(fig, "fig3_lesion_asymmetry_clinical")


@mpl.rc_context(pf.STYLE)
def build_fig4_recon_and_is(recon_res, rep_wave, liu_df) -> None:
    fig = plt.figure(figsize=(pf.WIDTH_IN, 2.26))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.30, 1.08, 0.96], left=0.095, right=0.988, bottom=0.20, top=0.79, wspace=0.33)
    gs_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], width_ratios=[1.0, 1.12], wspace=0.15)
    ax_r, ax_rmse = fig.add_subplot(gs_a[0, 0]), fig.add_subplot(gs_a[0, 1])
    b, c = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])

    rb = recon_res["regime_b_matched_8trial"]
    methods = [
        ("Ridge", "Ridge-FIR (8-Trial Cal)", "o"),
        ("TCN", "BlackBox-TCN (8-Trial Cal)", "^"),
        ("Canon.", "Canonical-HRF (K=1, 8-Trial Cal)", "s"),
        ("Local", "Local Multi-Basis Ridge (K=5, 8-Trial Cal)", "v"),
        ("EB-NVC", "EB-NVC (K=5, LOSO Prior MAP, 8-Trial Cal)", "D"),
    ]
    ax_r.axvline(0.0, color=pf.LIGHT, lw=0.7, ls="--")
    ax_r.axvline(0.0420, color=NAVY, lw=0.80, ls=":", alpha=0.90)
    ax_r.text(0.045, 3.00, "Ceiling", ha="left", va="center", fontsize=6.4, color=NAVY)
    for i, (_, key, mk) in enumerate(methods):
        y, is_ours = 4 - i, i == len(methods) - 1
        col = CRIMSON if is_ours else SLATE
        for ax_sub, mkey in [(ax_r, "all90_contrast_signed_r"), (ax_rmse, "top25_rmse_uM")]:
            v = rb[key][mkey]
            ax_sub.errorbar(v["mean"], y, xerr=v["std"] / np.sqrt(len(v["per_subject"])), fmt=mk, ms=3.5, color=col, mfc=col if is_ours else "white", mew=0.8, capsize=1.7, lw=0.9)
    for ax in (ax_r, ax_rmse):
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.set_ylim(-0.55, 4.55)
        ax.set_yticks(range(5))
    ax_r.set(xlim=(-0.032, 0.098), xticks=[-0.02, 0.02, 0.06], yticklabels=[name for name, _, _ in methods[::-1]], xlabel="Signed $r$")
    bx_r = 0.068
    ax_r.plot([bx_r, bx_r + 0.004, bx_r + 0.004, bx_r], [2, 2, 0, 0], color=pf.BLACK, lw=0.6)
    ax_r.text(bx_r + 0.007, 1.0, "*", va="center", ha="left", fontsize=7.6, color=pf.BLACK)
    ax_rmse.set(xlim=(0.50, 1.30), xticks=[0.6, 0.8, 1.0], yticklabels=[], xlabel=r"RMSE ($\mu$M)")
    for bx, ys, txt, fs in [(0.995, (1, 0, 0.5), "****", 6.8), (1.155, (2, 0, 1.0), "*", 7.6)]:
        ax_rmse.plot([bx, bx + 0.02, bx + 0.02, bx], [ys[0], ys[0], ys[1], ys[1]], color=pf.BLACK, lw=0.6)
        ax_rmse.text(bx + 0.026, ys[2], txt, va="center", ha="left", fontsize=fs, color=pf.BLACK)
    pf.add_ieee_label(ax_r, "a", "8-trial calibration", x_offset_pt=-42, y_offset_pt=10)

    b.axhline(0.0, color=pf.LIGHT, lw=0.65, ls=":")
    b.axvline(2.0, color=pf.FAINT, lw=0.80, ls="--", zorder=0)
    b.axvline(9.0, color=pf.FAINT, lw=0.80, ls="--", zorder=0)
    t = np.arange(len(rep_wave["y_true"])) / 10.0
    for key, name, color, ls in [("y_true", "Measured", NAVY, "-"), ("y_canon", "Canon.", SLATE, ":"), ("y_multi", "EB-NVC", CRIMSON, "--")]:
        b.plot(t, rep_wave[key], color=color, ls=ls, lw=1.25, label=name)
    b.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=1, labelspacing=0.22, handlelength=1.4, fontsize=6.9)
    b.set(xlim=(0.0, 9.9), ylim=(-0.22, 1.98), xticks=[0, 2, 4, 6, 8], yticks=[0.0, 0.5, 1.0, 1.5], xlabel="Time (s)", ylabel=r"$\Delta$HbO ($\mu$M)")
    pf.add_ieee_label(b, "b", "Held-out HbO", x_offset_pt=-28, y_offset_pt=10)

    pf.ordinal_beeswarm(c, liu_df["mrs"].to_numpy(), liu_df["t_pk_ipsi"].to_numpy(), TERRACOTTA, y_span=6.5, size=12.5)
    c.set(xlim=(-0.55, 5.55), ylim=(1.5, 8.3), xticks=np.arange(6), xticklabels=[str(g) for g in range(6)], yticks=[2, 4, 6, 8], xlabel="mRS", ylabel=r"$t_{\mathrm{pk}}$ (s)")
    c.text(0.05, 0.14, r"$\rho = -0.46^*$", transform=c.transAxes, fontsize=7.4, color=pf.BLACK, va="bottom", ha="left")
    pf.add_ieee_label(c, "c", "Acute IS", x_offset_pt=-24, y_offset_pt=10)
    save_pdf(fig, "fig4_eb_nvc_and_is_clinical")


def main() -> None:
    records = load_hefmi_dataset()
    bio_df = pd.read_csv(ROOT / "results" / "subject_nvc_biomarkers.csv")
    with open(ROOT / "results" / "route_a_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    _, rep_wave = compute_reconstruction_benchmark(records)
    roc_data, _, _ = compute_nested_loso_and_clinical(bio_df, records)
    liu_df = pd.read_csv(ROOT / "results" / "liu2024_nvc_biomarkers.csv")
    build_fig2_pathology(records, bio_df)
    build_fig3_clinical(bio_df, roc_data, metrics["experiment_2_v2"])
    build_fig4_recon_and_is(metrics["experiment_1_v2"], rep_wave, liu_df)


if __name__ == "__main__":
    main()
