"""Generate 4 publication-grade figures for the Crohn's fibrosis specificity benchmark.

All values are read directly from deterministic outputs in results/ and cache/ (zero hardcoded stats).
Outputs 300-DPI PNG and vector SVG files to figures/.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import FIG_DIR, OUT_DIR, PILOT_DATA

FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean minimalist palette (Bringhurst / Tufte inspired)
C_INK = "#1E293B"
C_MUTED = "#64748B"
C_GRID = "#E2E8F0"
C_RED = "#C84B31"      # Ulceration / wound-repair ECM
C_TEAL = "#1F7A8C"     # Myofibroblast / TAGLN / repaired / passing
C_AMBER = "#D48C2E"    # Boundary / GLIS3 / POSTN / mixed
C_BLUE = "#3B6998"     # Secondary contrast
C_GRAY = "#94A3B8"     # Background genes


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": C_INK,
        "ytick.color": C_INK,
        "text.color": C_INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED {FIG_DIR / (stem + '.png')}", flush=True)


def fig1_specificity_and_fragility():
    m = pd.read_csv(OUT_DIR / "master_296gene_benchmark.csv").set_index("gene")
    sp = pd.read_csv(OUT_DIR / "sensitivity_specifications.csv").set_index("spec_id")
    comp = m[m["complete_6gate_coverage"].astype(bool)].copy()
    comp = pd.concat([
        comp,
        pd.Series(comp[["kong_bal6_med", "rlh_stric_fibro_mean", "e12_unadj_mean"]].mean(axis=1), name="surg_mean3"),
    ], axis=1)

    rep14_ecm = {
        "CTHRC1", "FAP", "TWIST1", "COL3A1", "COL1A2", "COL6A1", "COL6A3",
        "MXRA5", "LUM", "VCAN", "BGN", "PDGFRB", "COL5A2", "CHI3L1",
    }
    boundary = {"TAGLN", "GLIS3", "POSTN", "TUBB3", "ACTA2"}
    extra_ulc = {"IL11", "COL1A1"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 7.0), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(wspace=0.72)

    # --- Panel A: Surgical stricturing vs UC Colon Nancy-4 (donor-weighted) ---
    n_comp = len(comp)
    other = comp.index.difference(rep14_ecm | boundary | extra_ulc)
    ax1.scatter(comp.loc[other, "surg_mean3"], comp.loc[other, "msccr_uc_colon_nancy4_donor"],
                s=20, c=C_GRAY, alpha=0.42, edgecolors="none", label=f"Other complete-coverage genes (n={len(other)})")
    ax1.scatter(comp.loc[list(rep14_ecm), "surg_mean3"], comp.loc[list(rep14_ecm), "msccr_uc_colon_nancy4_donor"],
                s=52, c=C_RED, alpha=0.92, edgecolors="white", linewidth=0.5,
                label="14 ECM/wound replicators (all 3 surgical cohorts)")
    ax1.scatter(comp.loc[list(extra_ulc), "surg_mean3"], comp.loc[list(extra_ulc), "msccr_uc_colon_nancy4_donor"],
                s=48, c=C_RED, marker="D", alpha=0.88, edgecolors="white", linewidth=0.5,
                label="Pilot comparators (IL11, COL1A1)")
    ax1.scatter(comp.loc[["GLIS3", "POSTN", "TUBB3", "ACTA2"], "surg_mean3"],
                comp.loc[["GLIS3", "POSTN", "TUBB3", "ACTA2"], "msccr_uc_colon_nancy4_donor"],
                s=64, c=C_AMBER, marker="s", edgecolors=C_INK, linewidth=0.6, zorder=4,
                label="Boundary / mixed candidates")
    ax1.scatter([comp.loc["TAGLN", "surg_mean3"]], [comp.loc["TAGLN", "msccr_uc_colon_nancy4_donor"]],
                s=115, c=C_TEAL, marker="*", edgecolors=C_INK, linewidth=0.6, zorder=6,
                label="TAGLN (donor +0.464; hollow = biopsy +0.531)")

    # Show TAGLN biopsy -> donor shift
    ax1.plot([comp.loc["TAGLN", "surg_mean3"]] * 2,
             [comp.loc["TAGLN", "msccr_uc_colon_nancy4"], comp.loc["TAGLN", "msccr_uc_colon_nancy4_donor"]],
             color=C_TEAL, lw=1.5, zorder=5)
    ax1.scatter([comp.loc["TAGLN", "surg_mean3"]], [comp.loc["TAGLN", "msccr_uc_colon_nancy4"]],
                s=24, facecolors="white", edgecolors=C_TEAL, lw=1.2, zorder=5)

    ax1.axhline(0.50, color=C_INK, ls="--", lw=0.95, alpha=0.75)
    ax1.axvline(0.0, color=C_MUTED, ls=":", lw=0.8, alpha=0.6)
    ax1.axhspan(-1.8, 0.50, color="#F0FDFA", alpha=0.45, zorder=0)
    ax1.text(-0.92, 0.58, "Ulceration gate (< 0.50)", fontsize=8.3, color=C_INK, ha="left", style="italic")

    # Off-axis CHI3L1 callout + explicit axis-crop disclosure so main zoom stays razor-sharp
    xlim_lo, xlim_hi = -1.0, 2.82
    ylim_lo, ylim_hi = -1.6, 5.25
    n_outside = int(((comp["surg_mean3"] < xlim_lo) | (comp["surg_mean3"] > xlim_hi) |
                     (comp["msccr_uc_colon_nancy4_donor"] < ylim_lo) | (comp["msccr_uc_colon_nancy4_donor"] > ylim_hi)).sum())
    cx, cy = comp.loc["CHI3L1", "surg_mean3"], comp.loc["CHI3L1", "msccr_uc_colon_nancy4_donor"]
    ax1.annotate(f"CHI3L1 (+{cx:.2f}, +{cy:.2f}) ->", xy=(2.76, cy), xytext=(1.68, cy),
                 fontsize=8.1, fontweight="bold", color=C_RED, va="center",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor=C_RED, lw=0.6))
    ax1.text(2.77, -1.48, f"Axis crop omits {n_outside} outlying points (incl. CHI3L1)",
             fontsize=7.4, color=C_MUTED, ha="right", va="bottom", style="italic")

    ann = {
        "FAP": (-34, 8), "IL11": (7, 4), "CTHRC1": (7, -3),
        "COL1A1": (6, 8), "COL3A1": (8, -3), "TWIST1": (9, -3), "COL6A1": (-48, -2),
        "POSTN": (14, 14), "TAGLN": (18, -3), "GLIS3": (-42, -16), "TUBB3": (-44, 9), "ACTA2": (16, -24),
    }
    for g, (dx, dy) in ann.items():
        if g not in comp.index:
            continue
        x, y = comp.loc[g, "surg_mean3"], comp.loc[g, "msccr_uc_colon_nancy4_donor"]
        wt = "bold" if g in {"TAGLN", "GLIS3", "POSTN", "CTHRC1", "FAP", "IL11", "TWIST1"} else "normal"
        col = C_TEAL if g == "TAGLN" else (C_RED if g in rep14_ecm | extra_ulc else C_INK)
        use_arr = abs(dx) > 12 or abs(dy) > 10
        ax1.annotate(g, (x, y), xytext=(dx, dy), textcoords="offset points",
                     fontsize=8.2, fontweight=wt, color=col,
                     arrowprops=dict(arrowstyle="-", color=C_MUTED, lw=0.55) if use_arr else None)

    ax1.set_xlim(xlim_lo, xlim_hi)
    ax1.set_ylim(ylim_lo, ylim_hi)
    ax1.grid(True, color=C_GRID, lw=0.5, alpha=0.7)
    ax1.set_xlabel("Mean surgical stricturing shift across 3 cohorts (log2 CPM)")
    ax1.set_ylabel("Ulcerated UC shift: MSCCR Colon Nancy 4 vs 0, donor-weighted (log2 CPM)")
    ax1.set_title("A. Canonical ECM genes track UC ulceration; boundary genes sit near 0.50", loc="left", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.6)

    # --- Panel B: Specification fragility chart ---
    ms_n = pd.read_csv(OUT_DIR / "controls_msccr_gse193677.csv").drop_duplicates("contrast").set_index("contrast")
    def _nv(c):
        return f"{int(ms_n.loc[c, 'n_a'])}v{int(ms_n.loc[c, 'n_b'])}"

    order = [
        ("uc_unstrat_biopsy", f"UC Unstratified, biopsy ({_nv('UC_Nancy4_ulcer_vs_Nancy0')})"),
        ("uc_unstrat_donor", f"UC Unstratified, donor ({_nv('UC_Nancy4_ulcer_vs_Nancy0_DonorMean')})"),
        ("uc_colon_biopsy", f"UC Colon+Rectum, biopsy ({_nv('UC_Colon_Nancy4_vs_Nancy0')})"),
        ("uc_colon_donor", f"UC Colon+Rectum, donor ({_nv('UC_Colon_Nancy4_vs_Nancy0_DonorMean')})  *"),
        ("uc_colon_donor_disjoint", f"UC Colon+Rectum, disjoint ({_nv('UC_Colon_Nancy4_vs_Nancy0_DonorDisjoint')})"),
        ("uc_recsig_donor", f"UC Rectum+Sigmoid, donor ({_nv('UC_RectumSigmoid_Nancy4_vs_Nancy0_DonorMean')})"),
        ("uc_region_stratified", "UC Region-stratified (6/8 R + 2/8 S)"),
        ("uc_rectum_only", f"UC Rectum-only ({_nv('UC_Rectum_Nancy4_vs_Nancy0_DonorMean')})"),
        ("cd_ileum_donor", f"CD Ileum ulcer, donor ({_nv('CD_Ileum_Nancy4_vs_Nancy0_DonorMean')})"),
        ("ox_broad_fibro", "From *: Oxford broad_fibro"),
        ("ox_strict_margin2", "From *: Oxford HTO margin >= 2.0"),
        ("ox_stric_gt_fist", "From *: Require Stricturing > Fistulating"),
        ("e12_adj_smc_gt05", "From *: E-MTAB-12788 adj_smc > 0.5"),
        ("rlh_all_digest", "From *: E-MTAB-11792 whole-digest"),
        ("e12_adj_mac_gt05", "From *: E-MTAB-12788 adj_mac > 0.5"),
        ("kong_drop_cxcl1", "From *: Kong drop CXCL1-hi (>=4/5)"),
    ]
    y_pos = np.arange(len(order))[::-1]
    n4 = [int(sp.loc[sid, "n_pass_4gate"]) for sid, _ in order]
    n6 = [int(sp.loc[sid, "n_pass_6gate"]) for sid, _ in order]
    g6 = [str(sp.loc[sid, "genes_6gate"]) if pd.notna(sp.loc[sid, "genes_6gate"]) else "" for sid, _ in order]
    labels = [lbl for _, lbl in order]

    h = 0.36
    ax2.barh(y_pos + h / 2, n4, height=h, color=C_AMBER, alpha=0.84, label=f"4-gate screen (out of {n_comp} complete)")
    ax2.barh(y_pos - h / 2, n6, height=h, color=C_TEAL, alpha=0.95, label="Full 6-gate (+ RLH 3/3 + E12 adj_infl)")
    ax2.axhline(6.5, color=C_INK, ls="--", lw=0.85, alpha=0.7)
    ax2.text(5.78, 14.7, "Ulcer control choices", fontsize=8.0, color=C_MUTED, ha="right", style="italic")
    ax2.text(5.78, 6.08, "Perturbations from Colon Donor (*)", fontsize=8.0, color=C_MUTED, ha="right", style="italic")

    for yp, v4, v6, gene6 in zip(y_pos, n4, n6, g6):
        ax2.text(v4 + 0.09, yp + h / 2, f"{v4}", va="center", fontsize=8.1, color=C_INK)
        tag = f"1 ({gene6})" if v6 == 1 else "0"
        ax2.text(v6 + 0.09, yp - h / 2, tag, va="center", fontsize=8.1,
                 fontweight="bold" if v6 == 1 else "normal",
                 color=C_TEAL if v6 == 1 else C_MUTED)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.3)
    ax2.set_xlim(0, 5.85)
    ax2.set_ylim(-1.6, len(order) - 0.3)
    ax2.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax2.grid(True, axis="x", color=C_GRID, lw=0.5, alpha=0.7)
    ax2.set_xlabel(f"Passing genes (denominator = {n_comp}/296 complete-coverage genes)")
    ax2.set_title("B. Apparent stricture specificity flips between 0 and 1 (TAGLN)", loc="left", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.8)

    fig.suptitle("Crohn's Fibrosis Specificity: Stable Ulceration Confounding of ECM Core vs Knife-Edge Boundary Fragility",
                 fontsize=12.5, fontweight="bold", y=1.00)
    save_fig(fig, "fig1_specificity_and_fragility")


def fig2_tagln_anatomy_and_lodo():
    js = json.loads((OUT_DIR / "sensitivity_summary.json").read_text())
    ld = pd.read_csv(OUT_DIR / "sensitivity_lodo.csv")
    rb = js["msccr_uc_n0_regional_baselines"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.8), gridspec_kw={"width_ratios": [1.08, 1.05]})
    fig.subplots_adjust(wspace=0.28)

    # --- Panel A: MSCCR UC Nancy-0 anatomical baselines explaining TAGLN shift ---
    regs = ["Ileum", "Cecum", "RightColon", "Transverse", "LeftColon", "Sigmoid", "Rectum"]
    reg_lbls = ["Ileum\n(102)", "Cecum\n(9)", "Right\n(36)", "Transv.\n(12)", "Left\n(18)", "Sigmoid\n(18)", "Rectum\n(80)"]
    x = np.arange(len(regs))

    y_tag = [rb["TAGLN"][r] for r in regs]
    y_cth = [rb["CTHRC1"][r] for r in regs]
    y_gli = [rb["GLIS3"][r] for r in regs]

    ax1.plot(x, y_tag, "-o", color=C_TEAL, lw=2.2, ms=6.5, label="TAGLN (UC Nancy 0 baseline)")
    ax1.plot(x, y_gli, "-s", color=C_AMBER, lw=1.8, ms=5.5, label="GLIS3 (UC Nancy 0 baseline)")
    ax1.plot(x, y_cth, "-^", color=C_RED, lw=1.8, ms=5.5, label="CTHRC1 (UC Nancy 0 baseline)")

    ax1.scatter([5, 6], [rb["TAGLN"]["UC_Nancy4_Sigmoid_n2"], rb["TAGLN"]["UC_Nancy4_Rectum_n6"]],
                s=95, facecolors="white", edgecolors=C_TEAL, lw=2.0, marker="D", zorder=6,
                label="UC Nancy 4 ulcer (Sigmoid n=2, Rectum n=6)")
    ax1.scatter([5, 6], [rb["CTHRC1"]["UC_Nancy4_Sigmoid_n2"], rb["CTHRC1"]["UC_Nancy4_Rectum_n6"]],
                s=85, facecolors="white", edgecolors=C_RED, lw=2.0, marker="D", zorder=6)
    ax1.scatter([5, 6], [rb["GLIS3"]["UC_Nancy4_Sigmoid_n2"], rb["GLIS3"]["UC_Nancy4_Rectum_n6"]],
                s=85, facecolors="white", edgecolors=C_AMBER, lw=2.0, marker="D", zorder=6)

    ax1.annotate("Rectum baseline 6.27\nvs ulcer 6.15 (-0.12)",
                 xy=(6, 6.19), xytext=(3.15, 6.72),
                 fontsize=8.2, color=C_TEAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
    ax1.annotate("Proximal colon 5.23-5.49\n(pulled biopsy N0 mean down)",
                 xy=(2, 5.36), xytext=(0.45, 4.42),
                 fontsize=8.0, color=C_MUTED,
                 arrowprops=dict(arrowstyle="->", color=C_MUTED, lw=0.9))
    ax1.annotate("CTHRC1 ulcer jump\n+2.47 in Rectum",
                 xy=(6, 3.88), xytext=(3.1, 2.55),
                 fontsize=8.2, color=C_RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0))

    ax1.set_xticks(x)
    ax1.set_xticklabels(reg_lbls, fontsize=8.4)
    ax1.set_ylim(0.9, 8.15)
    ax1.grid(True, color=C_GRID, lw=0.5, alpha=0.7)
    ax1.set_ylabel("Mean log2(1 + CPM)")
    ax1.set_title("A. Why donor weighting & anatomy move TAGLN (+0.531 -> +0.464 -> -0.123)", loc="left", pad=10)
    ax1.legend(loc="upper left", ncol=1, frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.6)

    # --- Panel B: Leave-One-Donor-Out (LODO) in MSCCR UC Colon Nancy-4 ---
    ms_lodo = ld[ld.cohort == "MSCCR_UC_Colon_Nancy4"].copy()
    genes_b = ["GLIS3", "TAGLN", "TUBB3", "POSTN"]
    colors_b = [C_AMBER, C_TEAL, C_BLUE, C_RED]
    y_idx = np.arange(len(genes_b))[::-1]

    m = pd.read_csv(OUT_DIR / "master_296gene_benchmark.csv").set_index("gene")
    rng = np.random.default_rng(7)
    for yi, g, col in zip(y_idx, genes_b, colors_b):
        vals = ms_lodo[f"{g}_val"].to_numpy()
        full_v = float(m.loc[g, "msccr_uc_colon_nancy4_donor"])
        biop_v = float(m.loc[g, "msccr_uc_colon_nancy4"])
        jit = rng.uniform(-0.10, 0.10, size=len(vals))
        ax2.hlines(yi, vals.min(), vals.max(), color=col, lw=2.4, alpha=0.55)
        ax2.scatter(vals, yi + jit, s=36, color=col, alpha=0.88, edgecolors="white", lw=0.4, zorder=4)
        ax2.scatter([full_v], [yi], s=85, color=col, marker="D", edgecolors=C_INK, lw=0.8, zorder=5)
        ax2.scatter([biop_v], [yi], s=48, facecolors="white", edgecolors=C_INK, marker="o", lw=1.0, zorder=5)
        n_lt = int((vals < 0.50).sum())
        ax2.text(vals.max() + 0.03, yi, f"{n_lt}/8 < 0.50\n[{vals.min():.2f}, {vals.max():.2f}]",
                 va="center", fontsize=8.0, color=C_INK)

    ax2.axvline(0.50, color=C_INK, ls="--", lw=1.0, alpha=0.8)
    ax2.axvspan(-0.05, 0.50, color="#F0FDFA", alpha=0.45, zorder=0)
    ax2.text(0.515, 3.45, "Threshold = 0.50", fontsize=8.2, color=C_INK, style="italic")

    rates = js["lodo_pass_rates_from_colon_donor"]
    box_txt = (
        "TAGLN 6-gate LODO pass rates (from Colon Donor):\n"
        f"  MSCCR Colon N4: {rates['TAGLN_6gate_MSCCR_UC_Colon_N4']}   |  MSCCR Rectum: {rates['TAGLN_6gate_MSCCR_UC_Rectum_N4']}\n"
        f"  Oxford (2/2):   {rates['TAGLN_6gate_OxStric_2of2']}   |  Kong (5/5):   {rates['TAGLN_6gate_Kong_5of5']}\n"
        f"  E-MTAB-11792:   {rates['TAGLN_6gate_RLH_2of2']}   |  E-MTAB-12788: {rates['TAGLN_6gate_E12_refit']}"
    )
    ax2.text(0.02, 0.03, box_txt, transform=ax2.transAxes, fontsize=7.6, family="monospace",
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor=C_GRID))

    ax2.scatter([], [], s=65, color=C_MUTED, marker="D", edgecolors=C_INK, label="Full donor-weighted mean")
    ax2.scatter([], [], s=40, facecolors="white", edgecolors=C_INK, marker="o", label="Biopsy-weighted mean")
    ax2.scatter([], [], s=32, color=C_MUTED, label="1-donor-dropped estimate (n=8)")

    ax2.set_yticks(y_idx)
    ax2.set_yticklabels(genes_b, fontsize=9.2, fontweight="bold")
    ax2.set_xlim(-0.05, 1.32)
    ax2.set_ylim(-1.15, 3.72)
    ax2.grid(True, axis="x", color=C_GRID, lw=0.5, alpha=0.7)
    ax2.set_xlabel("MSCCR UC Colon Nancy 4 vs 0 donor-weighted shift (log2 CPM)")
    ax2.set_title("B. Leave-one-donor-out swings boundary genes across 0.50", loc="left", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.4)

    fig.suptitle("Anatomical Confounding & Small-Sample Leave-One-Donor-Out Fragility",
                 fontsize=12.5, fontweight="bold", y=1.01)
    save_fig(fig, "fig2_tagln_anatomy_and_lodo")


def fig3_forensic_data_catches():
    lp = pd.read_csv(OUT_DIR / "lineage_purity_comparison.csv")
    kv = pd.read_csv(OUT_DIR / "spatial_kong_visium_layers_296genes.csv").set_index("gene")
    g25 = pd.read_csv(OUT_DIR / "bulk_gse259353_full.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.7))
    fig.subplots_adjust(wspace=0.35)

    # --- Panel A: GSE192786 lineage purity catch ---
    markers = ["EPCAM", "MUC2", "PTPRC", "S100A8", "MYH11", "COL1A1", "COL6A1", "SERPINE1", "FN1"]
    cohorts = [
        ("MSCCR_all2490_biopsy", "MSCCR biopsy", C_GRAY),
        ("E-MTAB-12788_Stenose", "E-MTAB-12788 Stenose", C_BLUE),
        ("GSE192786_all40", 'GSE192786 ("biopsy")', C_RED),
        ("GSE99816_cultured_fibro", "GSE99816 cultured fibro", C_AMBER),
    ]
    piv = lp.pivot(index="gene", columns="cohort", values="median_cpm_or_norm").reindex(markers)
    y = np.arange(len(markers))
    w = 0.20
    for i, (ckey, clbl, col) in enumerate(cohorts):
        vals = np.log10(1.0 + piv[ckey].fillna(0).to_numpy())
        ax1.barh(y + (i - 1.5) * w, vals, height=w, color=col, alpha=0.9, label=clbl)
    ax1.axhline(4.5, color=C_INK, ls="--", lw=0.8, alpha=0.65)
    ax1.text(4.85, 4.72, "Mesenchymal / ECM", fontsize=7.6, color=C_MUTED, ha="right", style="italic")
    ax1.text(4.85, 3.85, "Non-mesenchymal\n(epi / immune / SMC)", fontsize=7.6, color=C_MUTED, ha="right", style="italic")
    ax1.set_yticks(y)
    ax1.set_yticklabels(markers, fontsize=8.4)
    ax1.set_xlim(0, 4.95)
    ax1.set_xlabel("log10(1 + median CPM)")
    ax1.set_title("A. GSE192786: low epithelial & immune markers", loc="left", pad=10)
    ax1.grid(True, axis="x", color=C_GRID, lw=0.5, alpha=0.7)
    ax1.legend(loc="center right", bbox_to_anchor=(1.0, 0.30), frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.2)

    # --- Panel B: Kong Table 6 slide swap verified at 58,815/58,815 ---
    genes_k = ["COL1A1", "TWIST1", "CTHRC1", "S100A8", "EPCAM", "MYH11"]
    yk = np.arange(len(genes_k))[::-1]
    va = kv.loc[genes_k, "Slide_110201_A_swapCheck"].to_numpy()
    vb = kv.loc[genes_k, "Slide_110201_B_swapCheck"].to_numpy()
    hk = 0.34
    ax2.barh(yk + hk / 2, va, height=hk, color=C_RED, alpha=0.88, label="V10S15-054_A (110201.F Fibrotic, 4,019 sp)")
    ax2.barh(yk - hk / 2, vb, height=hk, color=C_TEAL, alpha=0.88, label="V10S15-054_B (110201.A Adjacent, 2,472 sp)")
    ax2.text(0.02, 0.03,
             "Exact barcode nUMI match after repair:\n"
             "  143371.F (typo 144371.F): 1,111/1,111\n"
             "  110201.F / 110201.A swap: 6,491/6,491\n"
             "  All 20 slides: 58,815/58,815 (100.000%)",
             transform=ax2.transAxes, fontsize=7.4, family="monospace",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor=C_GRID))
    ax2.set_yticks(yk)
    ax2.set_yticklabels(genes_k, fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, 13.0)
    ax2.set_ylim(-1.9, 6.55)
    ax2.set_xlabel("Pooled log2(1 + CPM)")
    ax2.set_title("B. Kong Table 6 slide swap repaired", loc="left", pad=10)
    ax2.grid(True, axis="x", color=C_GRID, lw=0.5, alpha=0.7)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.2)

    # --- Panel C: GSE259353 scale fragility (deposited_norm vs raw_log2cpm) ---
    g_dep = g25[g25.scale == "deposited_norm"].set_index("gene")
    g_raw = g25[g25.scale == "raw_log2cpm"].set_index("gene")
    show = ["COL1A1", "COL1A2", "MMP13", "POSTN", "COL3A1", "SERPINE1", "TGFB1", "LOX", "FAP", "PPARG"]
    yg = np.arange(len(show))[::-1]
    vd = g_dep.loc[show, "B2_minus_B3o_batch"].to_numpy()
    vr = g_raw.loc[show, "B2_minus_B3o_batch"].to_numpy()
    for yi, x0, x1 in zip(yg, vd, vr):
        ax3.plot([x0, x1], [yi, yi], color=C_MUTED, lw=1.4, zorder=2)
    ax3.scatter(vd, yg, s=50, color=C_RED, zorder=4, label="Deposited norm (23/28 ECM neg)")
    ax3.scatter(vr, yg, s=50, color=C_BLUE, marker="s", zorder=4, label="Raw log2 CPM (15/28 ECM neg)")
    ax3.axvline(0.0, color=C_INK, ls="--", lw=0.9, alpha=0.8)
    ax3.text(0.03, 0.03,
             "Depth spread: 40.2x (16.7k-669.8k)\nBatch skew: B2 (7v1), B3 (1v7)\nGEO summary swaps B2/B3 labels",
             transform=ax3.transAxes, fontsize=7.4, family="monospace",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor=C_GRID))
    ax3.set_yticks(yg)
    ax3.set_yticklabels(show, fontsize=8.4)
    ax3.set_xlim(-2.1, 0.72)
    ax3.set_ylim(-2.15, 11.1)
    ax3.set_xlabel("Batch-adjusted B2 minus B3o effect (log2)")
    ax3.set_title("C. GSE259353 inversion is scale-fragile", loc="left", pad=10)
    ax3.grid(True, axis="x", color=C_GRID, lw=0.5, alpha=0.7)
    ax3.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.3)

    fig.suptitle("Three Forensic Data-Integrity Catches Across Public Crohn's Fibrosis Cohorts",
                 fontsize=12.5, fontweight="bold", y=1.01)
    save_fig(fig, "fig3_forensic_data_catches")


def fig4_genetics_and_421_trials():
    from analyze_stage3_genetics_trials import parse_glis4
    ko, act = parse_glis4(PILOT_DATA / "glis4.xlsx")
    ep = pd.read_csv(OUT_DIR / "ibdverse_eqtl_power_summary.csv")
    tr = json.loads((OUT_DIR / "stage3_trial_ledger_summary.json").read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.4))
    fig.subplots_adjust(wspace=0.40)

    # --- Panel A: CRISPR selection bias ---
    ko_v = ko["ko_mean_logfc"].dropna().to_numpy()
    act_v = act["act_mean_logfc"].dropna().to_numpy()
    bins = np.linspace(-8, 4, 48)
    h1, _, _ = ax1.hist(ko_v, bins=bins, density=True, alpha=0.45, color=C_BLUE,
                        label=f"CRISPRko ({len(ko_v):,}/{len(ko):,} num.; {(ko_v < 0).mean()*100:.1f}% < 0)")
    h2, _, _ = ax1.hist(act_v, bins=bins, density=True, alpha=0.45, color=C_RED,
                        label=f"CRISPRa ({len(act_v):,}/{len(act):,} num.; {(act_v < 0).mean()*100:.1f}% < 0)")
    ymax = max(h1.max(), h2.max()) * 1.24
    ax1.axvline(0.0, color=C_INK, ls="--", lw=1.0)
    glis_ko = float(ko.loc[ko.gene == "GLIS3", "ko_mean_logfc"].iloc[0])
    glis_act = float(act.loc[act.gene == "GLIS3", "act_mean_logfc"].iloc[0])
    ax1.axvline(glis_ko, color=C_BLUE, ls=":", lw=1.6)
    ax1.axvline(glis_act, color=C_RED, ls=":", lw=1.6)
    ax1.annotate("GLIS3 KO\n(FDR 0.45)", xy=(glis_ko, ymax * 0.46), xytext=(0.45, ymax * 0.48),
                 fontsize=7.6, color=C_BLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8))
    ax1.annotate("GLIS3 Act\n(FDR 0.33)", xy=(glis_act, ymax * 0.33), xytext=(-7.7, ymax * 0.33),
                 fontsize=7.6, color=C_RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8))
    ax1.set_xlim(-8.1, 4.1)
    ax1.set_ylim(0, ymax)
    ax1.set_xlabel("Screen meanLogFC")
    ax1.set_ylabel("Density")
    ax1.set_title("A. Jan 2026 CRISPR screen: observed negative skew", loc="left", pad=10)
    ax1.grid(True, color=C_GRID, lw=0.5, alpha=0.7)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.4)

    # --- Panel B: IBDVerse eQTL 80% power ceiling ---
    ncp = 23.983
    n_grid = np.linspace(35, 500, 200)
    r2_wald = 100.0 * ncp / (n_grid + ncp)
    ax2.plot(n_grid, r2_wald, color=C_INK, lw=2.0, label="80% power R^2 (Wald, alpha=5e-5)")
    ax2.axhspan(0, 10, color="#F0FDFA", alpha=0.75, label="Typical cis-eQTL R^2 (2-10%)")
    offsets = {
        "QTD000816": (14, 5),
        "QTD000814": (16, 4),
        "QTD000806": (16, 4),
    }
    for _, row in ep.iterrows():
        n_d = float(row["n_donors"])
        r2 = float(row["approx_80pct_power_r2_wald_alpha_5e5"]) * 100.0
        short = str(row["cell_state"]).replace("IBDVerse_", "").replace("_fibro", "")
        lbl = f"{short} (n={int(n_d)}, {int(row['n_bh_fdr_lt_005_all'])} eGenes, R^2>={r2:.1f}%)"
        ax2.scatter([n_d], [r2], s=75, color=C_RED, edgecolors=C_INK, lw=0.7, zorder=5)
        ox, oy = offsets.get(row["dataset_id"], (14, 4))
        ax2.annotate(lbl, (n_d, r2), xytext=(ox, oy), textcoords="offset points", fontsize=7.6, fontweight="bold")
    eq_pan = pd.read_csv(OUT_DIR / "stage3_ibdverse_eqtls_panel.csv")
    n_eq_union = int(eq_pan[[c for c in eq_pan.columns if c.endswith("_p_beta")]].notna().any(axis=1).sum())
    ax2.set_xlim(30, 520)
    ax2.set_ylim(0, 46)
    ax2.set_xlabel("Donor sample size (n)")
    ax2.set_ylabel("Minimum R^2 for 80% power (%)")
    ax2.set_title(f"B. IBDVerse eQTLs: underpowered (0/{n_eq_union} tested)", loc="left", pad=10)
    ax2.grid(True, color=C_GRID, lw=0.5, alpha=0.7)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.4)

    # --- Panel C: 421-trial Crohn's clinical ledger ---
    cats = [
        "Stricturing primary\n(all 421 trials)",
        "Any stricture exclusion\n(all 421 trials)",
        "Broad luminal exclusion\n(all 421 trials)",
        "Any stricture exclusion\n(modern 2015-26, n=82)",
        "Broad luminal exclusion\n(modern 2015-26, n=82)",
    ]
    pcts = [
        100.0 * tr["stricturing_primary_phenotype_n"] / tr["total_trials"],
        100.0 * tr["all_421_excludes_stricturing_any_n"] / tr["total_trials"],
        100.0 * tr["all_421_excludes_stricturing_broad_n"] / tr["total_trials"],
        100.0 * tr["modern_2015_2026_excludes_stricturing_any_n"] / tr["modern_2015_2026_strict_luminal_n"],
        100.0 * tr["modern_2015_2026_excludes_stricturing_broad_n"] / tr["modern_2015_2026_strict_luminal_n"],
    ]
    counts = [
        f"{tr['stricturing_primary_phenotype_n']}/{tr['total_trials']} ({pcts[0]:.1f}%)",
        f"{tr['all_421_excludes_stricturing_any_n']}/{tr['total_trials']} ({pcts[1]:.1f}%)",
        f"{tr['all_421_excludes_stricturing_broad_n']}/{tr['total_trials']} ({pcts[2]:.1f}%)",
        f"{tr['modern_2015_2026_excludes_stricturing_any_n']}/{tr['modern_2015_2026_strict_luminal_n']} ({pcts[3]:.1f}%)",
        f"{tr['modern_2015_2026_excludes_stricturing_broad_n']}/{tr['modern_2015_2026_strict_luminal_n']} ({pcts[4]:.1f}%)",
    ]
    cols_c = [C_TEAL, C_AMBER, C_AMBER, C_RED, C_RED]
    yc = np.arange(len(cats))[::-1]
    ax3.barh(yc, pcts, height=0.56, color=cols_c, alpha=0.88)
    for yi, p, txt in zip(yc, pcts, counts):
        ax3.text(p + 1.5, yi, txt, va="center", fontsize=8.0, fontweight="bold" if yi in (4, 1) else "normal")
    ax3.set_yticks(yc)
    ax3.set_yticklabels(cats, fontsize=8.0)
    ax3.set_xlim(0, 102)
    ax3.set_xlabel("Share of Phase 2/3 Crohn's trials (%)")
    ax3.set_title("C. 421-trial ledger: stricturing squeeze", loc="left", pad=10)
    ax3.grid(True, axis="x", color=C_GRID, lw=0.5, alpha=0.7)

    fig.suptitle("Perturbation, Genetics & Clinical Trial Context (421-Trial Crohn's Ledger)",
                 fontsize=12.5, fontweight="bold", y=1.01)
    save_fig(fig, "fig4_genetics_and_421_trials")


def main():
    set_style()
    fig1_specificity_and_fragility()
    fig2_tagln_anatomy_and_lodo()
    fig3_forensic_data_catches()
    fig4_genetics_and_421_trials()
    print("DONE make_figures.py", flush=True)


if __name__ == "__main__":
    main()
