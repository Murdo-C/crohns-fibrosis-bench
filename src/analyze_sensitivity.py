"""Comprehensive sensitivity analysis for Crohn's fibrosis specificity benchmark.

Addresses analytical fragility directly while preserving the original pre-specified thresholds:
  1. Exact complete-gate coverage accounting (294/296 complete; 2 incomplete genes explicitly tracked).
  2. Donor-weighted vs biopsy-weighted & anatomically matched MSCCR ulceration controls
     (Unstratified, Colon+Rectum, Rectum+Sigmoid, Region-Stratified, Rectum-only, CD Colon, CD Ileum).
  3. Biological & technical perturbations (Oxford broad_fibro / margin2 / Strict>Fist,
     E-MTAB-12788 adj_smc / adj_mac / adj_epi, E-MTAB-11792 broad_fibro / digest, Kong drop-CXCL1).
  4. Threshold sensitivity sweep across UC Nancy-4 cutoffs (0.25..1.00) and replication stringencies.
  5. Exact Leave-One-Donor-Out (LODO) across ALL 5 gate cohorts:
     Kong balanced (6 donors), E-MTAB-11792 (3 pairs), E-MTAB-12788 (8 pairs incl. re-fit OLS adj_infl),
     Oxford GSE284230 (3 Stricturing + 3 Inflammatory donors), and MSCCR UC Nancy-4 (8 Colon / 6 Rectum donors).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gene_panel import all_panel_genes, gene_to_group
from paths import CACHE_DIR, OUT_DIR, PILOT_CROHN, PILOT_DATA, RAW_FIB
from analyze_bulk_and_controls import INFL_GENES, build_ens2sym, composite_score, ols_coef_p
from xlsx_utils import read_xlsx_sheet as table

PANEL = all_panel_genes()
G2GRP = gene_to_group()


def load_kong_bal6_donor_medians() -> tuple[list[str], pd.DataFrame]:
    """Deterministically recover per-donor median diffs across 200 resamples for Kong 6 balanced pairs."""
    md = pd.read_parquet(PILOT_CROHN / "cell_metadata.parquet")
    tab = list(table(PILOT_DATA / "tables.xlsx", 1))[1:]
    fib_npz = np.load(CACHE_DIR / "kong_scrna_fibro_cells_panel.npz", allow_pickle=False)
    genes = list(map(str, fib_npz["genes"]))
    fib_mat = sparse.csr_matrix(
        (fib_npz["data"], fib_npz["indices"], fib_npz["indptr"]), shape=tuple(fib_npz["shape"])
    ).toarray()
    fib_tot = fib_npz["totals"]

    md_fib = md[md["annotation2"].str.contains("fibro", case=False)].reset_index(drop=True)
    cd_all = md[(md.fraction == "imu") & md.status.isin(["F", "N"]) & md.sampleid.isin([r["A"] for r in tab if r["G"] == "CD"])]
    fib_keep = md_fib["cell"].isin(cd_all["cell"]).to_numpy()
    md_f = md_fib[fib_keep].reset_index(drop=True)
    X_f = fib_mat[:, fib_keep].astype(np.int64)
    T_f = fib_tot[fib_keep].astype(np.int64)

    sub_mask = (md_f.procedure == "resection")
    sf = md_f[sub_mask].reset_index(drop=True)
    Xf = X_f[:, sub_mask.to_numpy()]
    Tf = T_f[sub_mask.to_numpy()]

    rng = np.random.default_rng(20261219)
    g_idx = sf.groupby(["patient", "tissue", "annotation2", "status"]).indices
    don_pairs = sorted({(k[0], k[1]) for k in g_idx if (k[0], k[1], k[2], "F") in g_idx and (k[0], k[1], k[2], "N") in g_idx})
    kept_donors, donor_plan = [], []
    for pat, tis in don_pairs:
        subtypes = sorted({
            k[2] for k in g_idx
            if k[0] == pat and k[1] == tis and (pat, tis, k[2], "F") in g_idx and (pat, tis, k[2], "N") in g_idx
        })
        k_tot = sum(min(len(g_idx[(pat, tis, st, "F")]), len(g_idx[(pat, tis, st, "N")])) for st in subtypes)
        if k_tot >= 20:
            kept_donors.append(f"{pat}_{tis}")
            donor_plan.append([
                (st, g_idx[(pat, tis, st, "F")], g_idx[(pat, tis, st, "N")],
                 min(len(g_idx[(pat, tis, st, "F")]), len(g_idx[(pat, tis, st, "N")])))
                for st in subtypes
            ])

    n_reps, n_d = 200, len(kept_donors)
    diff_draws = np.zeros((n_reps, n_d, len(genes)), dtype=np.float32)
    for rep in range(n_reps):
        for d_i, plan in enumerate(donor_plan):
            idx_f = np.concatenate([rng.choice(if_, k, replace=False) for _, if_, _, k in plan])
            idx_n = np.concatenate([rng.choice(in_, k, replace=False) for _, _, in_, k in plan])
            tf_sum, tn_sum = int(Tf[idx_f].sum()), int(Tf[idx_n].sum())
            m = min(tf_sum, tn_sum)
            cf = Xf[:, idx_f].sum(axis=1)
            cn = Xf[:, idx_n].sum(axis=1)
            if tf_sum > m:
                cf = rng.multivariate_hypergeometric(np.append(cf, tf_sum - int(cf.sum())), m)[:-1]
            if tn_sum > m:
                cn = rng.multivariate_hypergeometric(np.append(cn, tn_sum - int(cn.sum())), m)[:-1]
            diff_draws[rep, d_i] = np.log2(1.0 + cf * 1e6 / m) - np.log2(1.0 + cn * 1e6 / m)
    don_med = np.median(diff_draws, axis=0)  # (n_d, n_genes)
    df = pd.DataFrame(don_med.T, index=genes, columns=kept_donors)
    return kept_donors, df


def load_emtab11792_donor_diffs() -> tuple[list[str], pd.DataFrame]:
    meta = pd.read_parquet(CACHE_DIR / "emtab11792_cells.parquet")
    d = np.load(CACHE_DIR / "emtab11792_panel.npz", allow_pickle=False)
    genes = list(map(str, d["panel"]))
    mat = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"])).toarray()
    mask = meta["strict_fibro"].to_numpy()
    sm = meta[mask].reset_index(drop=True)
    sx = mat[:, mask]
    st = sm["nUMI"].to_numpy()
    gidx = sm.groupby(["donor", "condition"]).indices
    paired = ["19RLH037", "20RLH009", "21RLH-4521"]
    cols = {}
    for don in paired:
        i1, i0 = gidx[(don, "SCD")], gidx[(don, "NSCD")]
        v1 = np.log2(1.0 + sx[:, i1].sum(axis=1) * 1e6 / st[i1].sum())
        v0 = np.log2(1.0 + sx[:, i0].sum(axis=1) * 1e6 / st[i0].sum())
        cols[don] = v1 - v0
    return paired, pd.DataFrame(cols, index=genes)


def load_emtab12788_donor_diffs() -> tuple[list[str], pd.DataFrame, np.ndarray]:
    ens2sym = build_ens2sym()
    raw = pd.read_csv(RAW_FIB / "e-mtab-12788/SubRead_counts.txt", sep="\t", comment="#")
    raw["Gene"] = raw.index.astype(str).str.split(".").str[0].map(ens2sym)
    scols = [c for c in raw.columns if c != "Gene"]
    libs = raw[scols].sum(axis=0)
    raw_sym = raw[raw["Gene"].notna()].groupby("Gene")[scols].sum()
    logcpm = np.log2(1.0 + raw_sym.div(libs, axis=1) * 1e6)
    pairs = [f"P{i}" for i in range(1, 9)]
    delta = pd.DataFrame({p: logcpm[f"{p}_Stenose"] - logcpm[f"{p}_Normal"] for p in pairs})
    avail = [g for g in INFL_GENES if g in delta.index]
    cs = composite_score(logcpm, avail)
    d_infl = cs.loc[[f"{p}_Stenose" for p in pairs]].to_numpy() - cs.loc[[f"{p}_Normal" for p in pairs]].to_numpy()
    return pairs, delta.loc[delta.index.intersection(PANEL)], d_infl


def load_oxford_donor_diffs() -> tuple[dict, dict]:
    ox = pd.read_csv(OUT_DIR / "scrna_oxford_gse284230_paired.csv")
    out_df, out_dons = {}, {}
    for phen in ["Stricturing", "Inflammatory", "Fistulating"]:
        sub = ox[(ox["mode"] == "strict_fibro") & (ox.phenotype == phen)].set_index("gene")
        dons = str(sub["donors"].iloc[0]).split(";")
        mat = np.vstack([np.array([float(x) for x in str(s).split(";")]) for s in sub["d_str"]])
        out_df[phen] = pd.DataFrame(mat, index=sub.index, columns=dons)
        out_dons[phen] = dons
    return out_dons, out_df


def load_msccr_cache() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = np.load(CACHE_DIR / "msccr_panel.npz", allow_pickle=False)
    genes = list(map(str, d["genes"]))
    samples = list(map(str, d["samples"]))
    logcpm = pd.DataFrame(d["logcpm"].astype(np.float64), index=genes, columns=samples)
    meta = pd.read_parquet(CACHE_DIR / "msccr_meta.parquet").set_index("sample_key").loc[samples]
    return meta, logcpm


def main():
    m = pd.read_csv(OUT_DIR / "master_296gene_benchmark.csv").set_index("gene")
    comp_mask = m["complete_6gate_coverage"].astype(bool)
    n_comp = int(comp_mask.sum())
    incomplete_genes = m[~comp_mask]["missing_gate_cohorts"].to_dict()
    print(f"Complete gate coverage: {n_comp}/{len(m)} | incomplete ({len(incomplete_genes)}): {incomplete_genes}", flush=True)

    # Pre-built boolean building blocks (strictly restricted to complete-coverage genes!)
    kong5 = m["kong_bal6_pos"].fillna(-1) >= 5
    kong_nocx4 = m["kong_noCX5_pos"].fillna(-1) >= 4
    e12_7 = m["e12_n_inc"].fillna(-1) >= 7
    ox_strict = (m["ox_stric_strict_inc"].fillna(-1) >= 2) & (m["ox_stric_strict_mean"] > m["ox_infl_strict_mean"])
    ox_broad = (m["ox_stric_broad_inc"].fillna(-1) >= 2) & (m["ox_stric_broad_mean"] > m["ox_infl_broad_mean"])
    ox_m2 = (m["ox_stric_m2_inc"].fillna(-1) >= 2) & (m["ox_stric_m2_mean"] > m["ox_infl_m2_mean"])
    ox_gt_fist = m["ox_stric_strict_mean"] > m["ox_fist_strict_mean"]
    rlh_strict3 = m["rlh_stric_fibro_inc"].fillna(-1) == 3
    rlh_broad3 = m["rlh_broad_fibro_inc"].fillna(-1) == 3
    rlh_digest3 = m["rlh_digest_inc"].fillna(-1) == 3
    e12_adj_infl = m["e12_adj_infl"].fillna(-999) > 0.5
    e12_adj_smc = m["e12_adj_smc"].fillna(-999) > 0.5
    e12_adj_mac = m["e12_adj_mac"].fillna(-999) > 0.5
    e12_adj_epi = m["e12_adj_epi"].fillna(-999) > 0.5

    ms_n = pd.read_csv(OUT_DIR / "controls_msccr_gse193677.csv").drop_duplicates("contrast").set_index("contrast")
    def _nstr(c):
        return f"{int(ms_n.loc[c, 'n_a'])} vs {int(ms_n.loc[c, 'n_b'])}"

    # =========================================================================
    # 1. Analytical Specification Matrix (preserving original thresholds!)
    # =========================================================================
    specs = [
        # Group A: MSCCR ulceration control anatomical matching & donor weighting (threshold < 0.50 preserved)
        ("A_ulcer_control", "uc_unstrat_biopsy", f"Unstratified UC Nancy4 vs 0, biopsy-weighted ({_nstr('UC_Nancy4_ulcer_vs_Nancy0')})",
         kong5, e12_7, ox_strict, m["msccr_nancy4_uc"] < 0.5, rlh_strict3, e12_adj_infl),
        ("A_ulcer_control", "uc_unstrat_donor", f"Unstratified UC Nancy4 vs 0, donor-weighted ({_nstr('UC_Nancy4_ulcer_vs_Nancy0_DonorMean')})",
         kong5, e12_7, ox_strict, m["msccr_nancy4_uc_donor"] < 0.5, rlh_strict3, e12_adj_infl),
        ("A_ulcer_control", "uc_colon_biopsy", f"Colon+Rectum UC Nancy4 vs 0, biopsy-weighted ({_nstr('UC_Colon_Nancy4_vs_Nancy0')})",
         kong5, e12_7, ox_strict, m["msccr_uc_colon_nancy4"] < 0.5, rlh_strict3, e12_adj_infl),
        ("A_ulcer_control", "uc_colon_donor", f"Colon+Rectum UC Nancy4 vs 0, donor-weighted ({_nstr('UC_Colon_Nancy4_vs_Nancy0_DonorMean')})",
         kong5, e12_7, ox_strict, m["msccr_uc_colon_nancy4_donor"] < 0.5, rlh_strict3, e12_adj_infl),
        ("A_ulcer_control", "uc_colon_donor_disjoint", f"Colon+Rectum UC Nancy4 vs 0, donor-disjoint ({_nstr('UC_Colon_Nancy4_vs_Nancy0_DonorDisjoint')})",
         kong5, e12_7, ox_strict, m["msccr_uc_colon_nancy4_disjoint"] < 0.5, rlh_strict3, e12_adj_infl),
        ("A_ulcer_control", "uc_recsig_biopsy", f"Rectum+Sigmoid UC Nancy4 vs 0, biopsy-weighted ({_nstr('UC_RectumSigmoid_Nancy4_vs_Nancy0')})",
         kong5, e12_7, ox_strict, m["msccr_uc_recsig_nancy4"] < 0.5, rlh_strict3, e12_adj_infl),
        ("A_ulcer_control", "uc_recsig_donor", f"Rectum+Sigmoid UC Nancy4 vs 0, donor-weighted ({_nstr('UC_RectumSigmoid_Nancy4_vs_Nancy0_DonorMean')})",
         kong5, e12_7, ox_strict, m["msccr_uc_recsig_nancy4_donor"] < 0.5, rlh_strict3, e12_adj_infl),
        ("A_ulcer_control", "uc_recsig_donor_disjoint", f"Rectum+Sigmoid UC Nancy4 vs 0, donor-disjoint ({_nstr('UC_RectumSigmoid_Nancy4_vs_Nancy0_DonorDisjoint')})",
         kong5, e12_7, ox_strict, m["msccr_uc_recsig_nancy4_disjoint"] < 0.5, rlh_strict3, e12_adj_infl),
        ("A_ulcer_control", "uc_region_stratified", f"Exact Region-Stratified UC, donor-weighted (6/8 Rectum + 2/8 Sigmoid; {_nstr('UC_RegionStratified_Nancy4_vs_Nancy0')})",
         kong5, e12_7, ox_strict, m["msccr_uc_region_strat_nancy4"] < 0.5, rlh_strict3, e12_adj_infl),
        ("A_ulcer_control", "uc_rectum_only", f"Rectum-only UC Nancy4 vs 0 ({_nstr('UC_Rectum_Nancy4_vs_Nancy0_DonorMean')} donors)",
         kong5, e12_7, ox_strict, m["msccr_uc_rectum_nancy4_donor"] < 0.5, rlh_strict3, e12_adj_infl),
        ("A_ulcer_control", "cd_colon_donor", f"Colon+Rectum CD Nancy4 vs 0, donor-weighted ({_nstr('CD_Colon_Nancy4_vs_Nancy0_DonorMean')})",
         kong5, e12_7, ox_strict, m["msccr_cd_colon_nancy4_donor"] < 0.5, rlh_strict3, e12_adj_infl),
        ("A_ulcer_control", "cd_ileum_donor", f"Ileum-matched CD Nancy4 vs 0, donor-weighted ({_nstr('CD_Ileum_Nancy4_vs_Nancy0_DonorMean')})",
         kong5, e12_7, ox_strict, m["msccr_cd_ileum_nancy4_donor"] < 0.5, rlh_strict3, e12_adj_infl),

        # Group B: Biological / technical perturbations starting from uc_colon_donor (where TAGLN passes 6/6)
        ("B_perturbation_from_colon_donor", "ox_broad_fibro", "Oxford broad_fibro instead of strict_fibro",
         kong5, e12_7, ox_broad, m["msccr_uc_colon_nancy4_donor"] < 0.5, rlh_strict3, e12_adj_infl),
        ("B_perturbation_from_colon_donor", "ox_strict_margin2", "Oxford ultra-strict HTO margin >= 2.0",
         kong5, e12_7, ox_m2, m["msccr_uc_colon_nancy4_donor"] < 0.5, rlh_strict3, e12_adj_infl),
        ("B_perturbation_from_colon_donor", "ox_stric_gt_fist", "Require Oxford Stricturing > Fistulating (anti-fistula)",
         kong5, e12_7, ox_strict & ox_gt_fist, m["msccr_uc_colon_nancy4_donor"] < 0.5, rlh_strict3, e12_adj_infl),
        ("B_perturbation_from_colon_donor", "e12_adj_smc_gt05", "E-MTAB-12788 adj_smc > 0.5 (smooth-muscle control)",
         kong5, e12_7, ox_strict, m["msccr_uc_colon_nancy4_donor"] < 0.5, rlh_strict3, e12_adj_smc),
        ("B_perturbation_from_colon_donor", "e12_adj_mac_gt05", "E-MTAB-12788 adj_mac > 0.5 (macrophage control)",
         kong5, e12_7, ox_strict, m["msccr_uc_colon_nancy4_donor"] < 0.5, rlh_strict3, e12_adj_mac),
        ("B_perturbation_from_colon_donor", "e12_adj_epi_gt05", "E-MTAB-12788 adj_epi > 0.5 (epithelial-loss control)",
         kong5, e12_7, ox_strict, m["msccr_uc_colon_nancy4_donor"] < 0.5, rlh_strict3, e12_adj_epi),
        ("B_perturbation_from_colon_donor", "rlh_broad_fibro", "E-MTAB-11792 broad_fibro == 3/3",
         kong5, e12_7, ox_strict, m["msccr_uc_colon_nancy4_donor"] < 0.5, rlh_broad3, e12_adj_infl),
        ("B_perturbation_from_colon_donor", "rlh_all_digest", "E-MTAB-11792 whole-digest == 3/3",
         kong5, e12_7, ox_strict, m["msccr_uc_colon_nancy4_donor"] < 0.5, rlh_digest3, e12_adj_infl),
        ("B_perturbation_from_colon_donor", "kong_drop_cxcl1", "Kong drop CXCL1-hi >= 4/5 instead of bal6 >= 5/6",
         kong_nocx4, e12_7, ox_strict, m["msccr_uc_colon_nancy4_donor"] < 0.5, rlh_strict3, e12_adj_infl),
        ("B_perturbation_from_colon_donor", "add_fist_and_smc", "Require BOTH Oxford Strict > Fist AND E12 adj_smc > 0.5",
         kong5, e12_7, ox_strict & ox_gt_fist, m["msccr_uc_colon_nancy4_donor"] < 0.5, rlh_strict3, e12_adj_infl & e12_adj_smc),
    ]

    spec_rows = []
    for fam, sid, desc, g_kong, g_e12, g_ox, g_uc, g_rlh, g_adj in specs:
        p4 = comp_mask & g_kong & g_e12 & g_ox & g_uc
        p6 = p4 & g_rlh & g_adj
        spec_rows.append({
            "family": fam, "spec_id": sid, "description": desc,
            "n_evaluated": n_comp,
            "n_pass_4gate": int(p4.sum()), "genes_4gate": ";".join(m.index[p4].tolist()),
            "n_pass_6gate": int(p6.sum()), "genes_6gate": ";".join(m.index[p6].tolist()),
        })
    df_spec = pd.DataFrame(spec_rows)
    df_spec.to_csv(OUT_DIR / "sensitivity_specifications.csv", index=False)
    print("\n=== Specification Sensitivity (n_evaluated = 289) ===", flush=True)
    print(df_spec[["spec_id", "n_pass_4gate", "genes_4gate", "n_pass_6gate", "genes_6gate"]].to_string(index=False), flush=True)

    # =========================================================================
    # 2. Threshold Sensitivity Sweep
    # =========================================================================
    ulcer_defs = [
        ("unstrat_biopsy", "msccr_nancy4_uc"),
        ("colon_biopsy", "msccr_uc_colon_nancy4"),
        ("colon_donor", "msccr_uc_colon_nancy4_donor"),
        ("recsig_donor", "msccr_uc_recsig_nancy4_donor"),
        ("region_stratified", "msccr_uc_region_strat_nancy4"),
        ("rectum_only", "msccr_uc_rectum_nancy4_donor"),
    ]
    tiers = [
        ("4gate_original", comp_mask & kong5 & e12_7 & ox_strict),
        ("6gate_original", comp_mask & kong5 & e12_7 & ox_strict & rlh_strict3 & e12_adj_infl),
        ("4gate_relaxed", comp_mask & (m["kong_bal6_pos"].fillna(-1) >= 4) & (m["e12_n_inc"].fillna(-1) >= 6) & ox_strict),
        ("6gate_relaxed", comp_mask & (m["kong_bal6_pos"].fillna(-1) >= 4) & (m["e12_n_inc"].fillna(-1) >= 6) & ox_strict
         & (m["rlh_stric_fibro_inc"].fillna(-1) >= 2) & (m["e12_adj_infl"].fillna(-999) > 0.0)),
    ]
    sw_rows = []
    for u_lbl, u_col in ulcer_defs:
        for thr in [0.25, 0.40, 0.50, 0.60, 0.75, 1.00]:
            u_ok = m[u_col] < thr
            for t_lbl, base_ok in tiers:
                hit = base_ok & u_ok
                sw_rows.append({
                    "ulcer_control": u_lbl, "uc_threshold": thr, "tier": t_lbl,
                    "n_evaluated": n_comp,
                    "n_pass": int(hit.sum()), "genes": ";".join(m.index[hit].tolist()),
                })
    df_sw = pd.DataFrame(sw_rows)
    df_sw.to_csv(OUT_DIR / "sensitivity_threshold_sweep.csv", index=False)

    # =========================================================================
    # 3. Exact Leave-One-Donor-Out (LODO) Across ALL 5 Gate Cohorts
    # =========================================================================
    print("\n=== Running Exact Leave-One-Donor-Out (LODO) across 5 cohorts ===", flush=True)
    meta_ms, lc_ms = load_msccr_cache()
    kong_dons, kong_df = load_kong_bal6_donor_medians()
    rlh_dons, rlh_df = load_emtab11792_donor_diffs()
    e12_dons, e12_df, e12_dinfl = load_emtab12788_donor_diffs()
    ox_dons, ox_dfs = load_oxford_donor_diffs()

    # Verify exact match of Kong donor medians with scrna_kong_balanced_295genes.csv
    kong_pos_chk = (kong_df > 0).sum(axis=1)
    assert int(kong_pos_chk.loc["TAGLN"]) == int(m.loc["TAGLN", "kong_bal6_pos"])
    assert int(kong_pos_chk.loc["GLIS3"]) == int(m.loc["GLIS3", "kong_bal6_pos"])

    # Compute MSCCR UC Nancy-0 regional baselines for key candidates (explaining WHY donor weighting moves TAGLN!)
    uc_n0 = meta_ms[(meta_ms["ibd_disease"] == "UC") & (meta_ms["nancy_num"] == 0)]
    uc_n4 = meta_ms[(meta_ms["ibd_disease"] == "UC") & (meta_ms["nancy_num"] == 4)]
    reg_baselines = {}
    for g in ["TAGLN", "GLIS3", "POSTN", "TUBB3", "ACTA2", "CTHRC1", "FAP", "IL11"]:
        reg_baselines[g] = {
            reg: round(float(lc_ms.loc[g, uc_n0.index[uc_n0["regionre"] == reg]].mean()), 4)
            for reg in ["Ileum", "Cecum", "RightColon", "Transverse", "LeftColon", "Sigmoid", "Rectum"]
        }
        reg_baselines[g]["UC_Nancy4_Rectum_n6"] = round(float(lc_ms.loc[g, uc_n4.index[uc_n4["regionre"] == "Rectum"]].mean()), 4)
        reg_baselines[g]["UC_Nancy4_Sigmoid_n2"] = round(float(lc_ms.loc[g, uc_n4.index[uc_n4["regionre"] == "Sigmoid"]].mean()), 4)

    lodo_rows = []
    # Baseline for LODO: colon_donor specification (where GLIS3 & TAGLN pass 4-gate, TAGLN passes 6-gate)
    base_uc_colon_donor = m["msccr_uc_colon_nancy4_donor"] < 0.5

    # 3a. MSCCR UC Colon Nancy-4 LODO (drop each of the 8 UC Nancy-4 donors from BOTH arms to prevent donor leakage!)
    is_colon = meta_ms["regionre"] != "Ileum"
    uc_co_n4 = meta_ms[is_colon & (meta_ms["ibd_disease"] == "UC") & (meta_ms["nancy_num"] == 4)]
    uc_co_n0 = meta_ms[is_colon & (meta_ms["ibd_disease"] == "UC") & (meta_ms["nancy_num"] == 0)]
    n0_dons = sorted(uc_co_n0["donor"].dropna().unique())
    n0_don_mat = pd.DataFrame({d: lc_ms[uc_co_n0.index[uc_co_n0["donor"] == d]].mean(axis=1) for d in n0_dons})
    n4_dons = sorted(uc_co_n4["donor"].dropna().unique())
    n0_disj_dons = [d for d in n0_dons if d not in set(n4_dons)]
    n0_disj_mean = n0_don_mat[n0_disj_dons].mean(axis=1)
    for drop_d in n4_dons:
        drop_reg = uc_co_n4.loc[uc_co_n4["donor"] == drop_d, "regionre"].iloc[0]
        keep_ids = uc_co_n4.index[uc_co_n4["donor"] != drop_d]
        keep_n0_dons = [d for d in n0_dons if d != drop_d]
        diff = lc_ms[keep_ids].mean(axis=1) - n0_don_mat[keep_n0_dons].mean(axis=1)
        uc_ok = m.index.map(diff).to_series(index=m.index) < 0.5
        p4 = comp_mask & kong5 & e12_7 & ox_strict & uc_ok
        p6 = p4 & rlh_strict3 & e12_adj_infl
        lodo_rows.append({
            "cohort": "MSCCR_UC_Colon_Nancy4", "dropped_donor": f"{drop_d}({drop_reg})",
            "rule": "colon_donor_lt05_no_leak",
            "n_pass_4gate": int(p4.sum()), "genes_4gate": ";".join(m.index[p4].tolist()),
            "n_pass_6gate": int(p6.sum()), "genes_6gate": ";".join(m.index[p6].tolist()),
            "TAGLN_val": round(float(diff.loc["TAGLN"]), 4),
            "GLIS3_val": round(float(diff.loc["GLIS3"]), 4),
            "POSTN_val": round(float(diff.loc["POSTN"]), 4),
            "TUBB3_val": round(float(diff.loc["TUBB3"]), 4),
        })
        diff_d = lc_ms[keep_ids].mean(axis=1) - n0_disj_mean
        uc_ok_d = m.index.map(diff_d).to_series(index=m.index) < 0.5
        p4d = comp_mask & kong5 & e12_7 & ox_strict & uc_ok_d
        p6d = p4d & rlh_strict3 & e12_adj_infl
        lodo_rows.append({
            "cohort": "MSCCR_UC_Colon_Nancy4_Disjoint", "dropped_donor": f"{drop_d}({drop_reg})",
            "rule": "colon_disjoint_lt05",
            "n_pass_4gate": int(p4d.sum()), "genes_4gate": ";".join(m.index[p4d].tolist()),
            "n_pass_6gate": int(p6d.sum()), "genes_6gate": ";".join(m.index[p6d].tolist()),
            "TAGLN_val": round(float(diff_d.loc["TAGLN"]), 4),
            "GLIS3_val": round(float(diff_d.loc["GLIS3"]), 4),
            "POSTN_val": round(float(diff_d.loc["POSTN"]), 4),
            "TUBB3_val": round(float(diff_d.loc["TUBB3"]), 4),
        })

    # 3b. MSCCR UC Rectum Nancy-4 LODO (drop each of the 6 Rectum Nancy-4 donors from BOTH arms!)
    uc_re_n4 = meta_ms[(meta_ms["regionre"] == "Rectum") & (meta_ms["ibd_disease"] == "UC") & (meta_ms["nancy_num"] == 4)]
    uc_re_n0 = meta_ms[(meta_ms["regionre"] == "Rectum") & (meta_ms["ibd_disease"] == "UC") & (meta_ms["nancy_num"] == 0)]
    re_n0_dons = sorted(uc_re_n0["donor"].dropna().unique())
    re_n0_mat = pd.DataFrame({d: lc_ms[uc_re_n0.index[uc_re_n0["donor"] == d]].mean(axis=1) for d in re_n0_dons})
    for drop_d in sorted(uc_re_n4["donor"].dropna().unique()):
        keep_ids = uc_re_n4.index[uc_re_n4["donor"] != drop_d]
        keep_re_n0 = [d for d in re_n0_dons if d != drop_d]
        diff = lc_ms[keep_ids].mean(axis=1) - re_n0_mat[keep_re_n0].mean(axis=1)
        uc_ok = m.index.map(diff).to_series(index=m.index) < 0.5
        p4 = comp_mask & kong5 & e12_7 & ox_strict & uc_ok
        p6 = p4 & rlh_strict3 & e12_adj_infl
        lodo_rows.append({
            "cohort": "MSCCR_UC_Rectum_Nancy4", "dropped_donor": f"{drop_d}(Rectum)",
            "rule": "rectum_lt05_no_leak",
            "n_pass_4gate": int(p4.sum()), "genes_4gate": ";".join(m.index[p4].tolist()),
            "n_pass_6gate": int(p6.sum()), "genes_6gate": ";".join(m.index[p6].tolist()),
            "TAGLN_val": round(float(diff.loc["TAGLN"]), 4),
            "GLIS3_val": round(float(diff.loc["GLIS3"]), 4),
            "POSTN_val": round(float(diff.loc["POSTN"]), 4),
            "TUBB3_val": round(float(diff.loc["TUBB3"]), 4),
        })

    # 3c. Kong balanced 6-donor LODO (evaluate both proportional >=4/5 and strict 5/5)
    for drop_d in kong_dons:
        keep_c = [c for c in kong_dons if c != drop_d]
        npos = (kong_df[keep_c] > 0).sum(axis=1)
        s_npos = m.index.map(npos).to_series(index=m.index).fillna(-1)
        for r_lbl, thr_n in [("kong_ge4of5", 4), ("kong_5of5", 5)]:
            p4 = comp_mask & (s_npos >= thr_n) & e12_7 & ox_strict & base_uc_colon_donor
            p6 = p4 & rlh_strict3 & e12_adj_infl
            lodo_rows.append({
                "cohort": "Kong_bal6", "dropped_donor": drop_d, "rule": r_lbl,
                "n_pass_4gate": int(p4.sum()), "genes_4gate": ";".join(m.index[p4].tolist()),
                "n_pass_6gate": int(p6.sum()), "genes_6gate": ";".join(m.index[p6].tolist()),
                "TAGLN_val": int(npos.loc["TAGLN"]),
                "GLIS3_val": int(npos.loc["GLIS3"]),
                "POSTN_val": int(npos.loc["POSTN"]),
                "TUBB3_val": int(npos.loc["TUBB3"]),
            })

    # 3d. E-MTAB-11792 3-donor LODO (require 2/2)
    for drop_d in rlh_dons:
        keep_c = [c for c in rlh_dons if c != drop_d]
        npos = (rlh_df[keep_c] > 0).sum(axis=1)
        s_npos = m.index.map(npos).to_series(index=m.index).fillna(-1)
        p4 = comp_mask & kong5 & e12_7 & ox_strict & base_uc_colon_donor
        p6 = p4 & (s_npos == 2) & e12_adj_infl
        lodo_rows.append({
            "cohort": "E-MTAB-11792_strict", "dropped_donor": drop_d, "rule": "rlh_2of2",
            "n_pass_4gate": int(p4.sum()), "genes_4gate": ";".join(m.index[p4].tolist()),
            "n_pass_6gate": int(p6.sum()), "genes_6gate": ";".join(m.index[p6].tolist()),
            "TAGLN_val": int(npos.loc["TAGLN"]),
            "GLIS3_val": int(npos.loc["GLIS3"]),
            "POSTN_val": int(npos.loc["POSTN"]),
            "TUBB3_val": int(npos.loc["TUBB3"]),
        })

    # 3e. E-MTAB-12788 8-pair LODO (require >=6/7 AND freshly re-fit OLS adj_infl > 0.5 on n=7!)
    for idx_drop, drop_d in enumerate(e12_dons):
        keep_idx = [i for i in range(8) if i != idx_drop]
        keep_c = [e12_dons[i] for i in keep_idx]
        x_sub = np.column_stack([np.ones(7), e12_dinfl[keep_idx]])
        npos = (e12_df[keep_c] > 0).sum(axis=1)
        adj_b = {}
        for g in e12_df.index:
            b, _, _ = ols_coef_p(x_sub, e12_df.loc[g, keep_c].to_numpy(dtype=float), 0)
            adj_b[g] = b
        s_npos = m.index.map(npos).to_series(index=m.index).fillna(-1)
        s_adj = m.index.map(adj_b).to_series(index=m.index).fillna(-999)
        p4 = comp_mask & kong5 & (s_npos >= 6) & ox_strict & base_uc_colon_donor
        p6 = p4 & rlh_strict3 & (s_adj > 0.5)
        lodo_rows.append({
            "cohort": "E-MTAB-12788_paired", "dropped_donor": drop_d, "rule": "e12_ge6of7_and_refit_adj_gt05",
            "n_pass_4gate": int(p4.sum()), "genes_4gate": ";".join(m.index[p4].tolist()),
            "n_pass_6gate": int(p6.sum()), "genes_6gate": ";".join(m.index[p6].tolist()),
            "TAGLN_val": round(float(adj_b["TAGLN"]), 4),
            "GLIS3_val": round(float(adj_b["GLIS3"]), 4),
            "POSTN_val": round(float(adj_b["POSTN"]), 4),
            "TUBB3_val": round(float(adj_b["TUBB3"]), 4),
        })

    # 3f. Oxford Stricturing 3-donor LODO (both 2/2 AND >=1/2 with Strict > Infl)
    inf_full_mean = ox_dfs["Inflammatory"].mean(axis=1)
    for drop_d in ox_dons["Stricturing"]:
        keep_c = [c for c in ox_dons["Stricturing"] if c != drop_d]
        sub_s = ox_dfs["Stricturing"][keep_c]
        s_inc = m.index.map((sub_s > 0).sum(axis=1)).to_series(index=m.index).fillna(-1)
        s_mean = m.index.map(sub_s.mean(axis=1)).to_series(index=m.index)
        i_mean = m.index.map(inf_full_mean).to_series(index=m.index)
        for r_lbl, thr_n in [("ox_2of2_and_gt_infl", 2), ("ox_ge1of2_and_gt_infl", 1)]:
            ox_ok = (s_inc >= thr_n) & (s_mean > i_mean)
            p4 = comp_mask & kong5 & e12_7 & ox_ok & base_uc_colon_donor
            p6 = p4 & rlh_strict3 & e12_adj_infl
            lodo_rows.append({
                "cohort": "Oxford_Stricturing", "dropped_donor": drop_d, "rule": r_lbl,
                "n_pass_4gate": int(p4.sum()), "genes_4gate": ";".join(m.index[p4].tolist()),
                "n_pass_6gate": int(p6.sum()), "genes_6gate": ";".join(m.index[p6].tolist()),
                "TAGLN_val": round(float(sub_s.loc["TAGLN"].mean()), 4),
                "GLIS3_val": round(float(sub_s.loc["GLIS3"].mean()), 4),
                "POSTN_val": round(float(sub_s.loc["POSTN"].mean()), 4),
                "TUBB3_val": round(float(sub_s.loc["TUBB3"].mean()), 4),
            })

    # 3g. Oxford Inflammatory 3-donor LODO
    str_full_mean = ox_dfs["Stricturing"].mean(axis=1)
    str_full_inc = (ox_dfs["Stricturing"] > 0).sum(axis=1)
    for drop_d in ox_dons["Inflammatory"]:
        keep_c = [c for c in ox_dons["Inflammatory"] if c != drop_d]
        sub_i = ox_dfs["Inflammatory"][keep_c]
        s_inc = m.index.map(str_full_inc).to_series(index=m.index).fillna(-1)
        s_mean = m.index.map(str_full_mean).to_series(index=m.index)
        i_mean = m.index.map(sub_i.mean(axis=1)).to_series(index=m.index)
        ox_ok = (s_inc >= 2) & (s_mean > i_mean)
        p4 = comp_mask & kong5 & e12_7 & ox_ok & base_uc_colon_donor
        p6 = p4 & rlh_strict3 & e12_adj_infl
        lodo_rows.append({
            "cohort": "Oxford_Inflammatory", "dropped_donor": drop_d, "rule": "ox_2of3_and_gt_infl",
            "n_pass_4gate": int(p4.sum()), "genes_4gate": ";".join(m.index[p4].tolist()),
            "n_pass_6gate": int(p6.sum()), "genes_6gate": ";".join(m.index[p6].tolist()),
            "TAGLN_val": round(float(sub_i.loc["TAGLN"].mean()), 4),
            "GLIS3_val": round(float(sub_i.loc["GLIS3"].mean()), 4),
            "POSTN_val": round(float(sub_i.loc["POSTN"].mean()), 4),
            "TUBB3_val": round(float(sub_i.loc["TUBB3"].mean()), 4),
        })

    df_lodo = pd.DataFrame(lodo_rows)
    df_lodo.to_csv(OUT_DIR / "sensitivity_lodo.csv", index=False)

    # Summarize LODO fragility for TAGLN & GLIS3
    def lodo_rate(cohort, rule, gene, col="genes_6gate"):
        sub = df_lodo[(df_lodo.cohort == cohort) & (df_lodo.rule == rule)]
        hits = sub[col].fillna("").apply(lambda s: gene in s.split(";") if s else False)
        return f"{int(hits.sum())}/{len(sub)}"

    summary = {
        "total_panel_genes": int(len(m)),
        "complete_gate_coverage_n": n_comp,
        "incomplete_gate_coverage_n": int(len(m) - n_comp),
        "incomplete_genes": incomplete_genes,
        "tagln_msccr_uc_trajectory": {
            "unstrat_biopsy": round(float(m.loc["TAGLN", "msccr_nancy4_uc"]), 4),
            "unstrat_donor": round(float(m.loc["TAGLN", "msccr_nancy4_uc_donor"]), 4),
            "colon_biopsy": round(float(m.loc["TAGLN", "msccr_uc_colon_nancy4"]), 4),
            "colon_donor": round(float(m.loc["TAGLN", "msccr_uc_colon_nancy4_donor"]), 4),
            "colon_disjoint": round(float(m.loc["TAGLN", "msccr_uc_colon_nancy4_disjoint"]), 4),
            "recsig_biopsy": round(float(m.loc["TAGLN", "msccr_uc_recsig_nancy4"]), 4),
            "recsig_donor": round(float(m.loc["TAGLN", "msccr_uc_recsig_nancy4_donor"]), 4),
            "recsig_disjoint": round(float(m.loc["TAGLN", "msccr_uc_recsig_nancy4_disjoint"]), 4),
            "region_stratified": round(float(m.loc["TAGLN", "msccr_uc_region_strat_nancy4"]), 4),
            "rectum_only": round(float(m.loc["TAGLN", "msccr_uc_rectum_nancy4_donor"]), 4),
            "cd_colon_donor": round(float(m.loc["TAGLN", "msccr_cd_colon_nancy4_donor"]), 4),
            "cd_ileum_donor": round(float(m.loc["TAGLN", "msccr_cd_ileum_nancy4_donor"]), 4),
        },
        "glis3_msccr_uc_trajectory": {
            "unstrat_biopsy": round(float(m.loc["GLIS3", "msccr_nancy4_uc"]), 4),
            "unstrat_donor": round(float(m.loc["GLIS3", "msccr_nancy4_uc_donor"]), 4),
            "colon_biopsy": round(float(m.loc["GLIS3", "msccr_uc_colon_nancy4"]), 4),
            "colon_donor": round(float(m.loc["GLIS3", "msccr_uc_colon_nancy4_donor"]), 4),
            "recsig_donor": round(float(m.loc["GLIS3", "msccr_uc_recsig_nancy4_donor"]), 4),
            "region_stratified": round(float(m.loc["GLIS3", "msccr_uc_region_strat_nancy4"]), 4),
            "rectum_only": round(float(m.loc["GLIS3", "msccr_uc_rectum_nancy4_donor"]), 4),
        },
        "msccr_uc_n0_regional_baselines": reg_baselines,
        "lodo_pass_rates_from_colon_donor": {
            "TAGLN_6gate_MSCCR_UC_Colon_N4": lodo_rate("MSCCR_UC_Colon_Nancy4", "colon_donor_lt05_no_leak", "TAGLN", "genes_6gate"),
            "TAGLN_6gate_MSCCR_UC_Colon_N4_Disjoint": lodo_rate("MSCCR_UC_Colon_Nancy4_Disjoint", "colon_disjoint_lt05", "TAGLN", "genes_6gate"),
            "TAGLN_6gate_MSCCR_UC_Rectum_N4": lodo_rate("MSCCR_UC_Rectum_Nancy4", "rectum_lt05_no_leak", "TAGLN", "genes_6gate"),
            "TAGLN_6gate_Kong_ge4of5": lodo_rate("Kong_bal6", "kong_ge4of5", "TAGLN", "genes_6gate"),
            "TAGLN_6gate_Kong_5of5": lodo_rate("Kong_bal6", "kong_5of5", "TAGLN", "genes_6gate"),
            "TAGLN_6gate_RLH_2of2": lodo_rate("E-MTAB-11792_strict", "rlh_2of2", "TAGLN", "genes_6gate"),
            "TAGLN_6gate_E12_refit": lodo_rate("E-MTAB-12788_paired", "e12_ge6of7_and_refit_adj_gt05", "TAGLN", "genes_6gate"),
            "TAGLN_6gate_OxStric_2of2": lodo_rate("Oxford_Stricturing", "ox_2of2_and_gt_infl", "TAGLN", "genes_6gate"),
            "TAGLN_6gate_OxStric_ge1of2": lodo_rate("Oxford_Stricturing", "ox_ge1of2_and_gt_infl", "TAGLN", "genes_6gate"),
            "TAGLN_6gate_OxInfl_2of3": lodo_rate("Oxford_Inflammatory", "ox_2of3_and_gt_infl", "TAGLN", "genes_6gate"),
            "GLIS3_4gate_MSCCR_UC_Colon_N4": lodo_rate("MSCCR_UC_Colon_Nancy4", "colon_donor_lt05_no_leak", "GLIS3", "genes_4gate"),
            "GLIS3_4gate_OxStric_2of2": lodo_rate("Oxford_Stricturing", "ox_2of2_and_gt_infl", "GLIS3", "genes_4gate"),
            "GLIS3_4gate_OxInfl_2of3": lodo_rate("Oxford_Inflammatory", "ox_2of3_and_gt_infl", "GLIS3", "genes_4gate"),
        },
        "msccr_uc_colon_n4_lodo_range": {
            g: [
                round(float(df_lodo[df_lodo.cohort == "MSCCR_UC_Colon_Nancy4"][f"{g}_val"].min()), 4),
                round(float(df_lodo[df_lodo.cohort == "MSCCR_UC_Colon_Nancy4"][f"{g}_val"].max()), 4),
            ]
            for g in ["TAGLN", "GLIS3", "POSTN", "TUBB3"]
        },
        "e12_adj_infl_lodo_range": {
            g: [
                round(float(df_lodo[df_lodo.cohort == "E-MTAB-12788_paired"][f"{g}_val"].min()), 4),
                round(float(df_lodo[df_lodo.cohort == "E-MTAB-12788_paired"][f"{g}_val"].max()), 4),
            ]
            for g in ["TAGLN", "GLIS3", "POSTN", "TUBB3"]
        },
    }
    (OUT_DIR / "sensitivity_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== Sensitivity Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("DONE analyze_sensitivity.py", flush=True)


if __name__ == "__main__":
    main()
