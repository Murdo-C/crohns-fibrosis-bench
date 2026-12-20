"""Compile unified 296-gene master benchmark table across all open cohorts, controls, CRISPR, and eQTLs.

Preserves original primary thresholds verbatim alongside donor-weighted, donor-disjoint, and
anatomically matched sensitivity flags, and tracks exact complete-gate coverage (294/296; 2 incomplete).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gene_panel import all_panel_genes, gene_to_group
from paths import OUT_DIR

PANEL = all_panel_genes()
G2GRP = gene_to_group()


def collect_cols(gene_series: pd.Series, cols_out: dict, path: Path, filter_fn, cols_map: dict):
    if not path.exists():
        print(f"  [SKIP missing] {path.name}", flush=True)
        return
    sub = pd.read_csv(path)
    if filter_fn is not None:
        sub = filter_fn(sub)
    sub = sub.drop_duplicates("gene").set_index("gene")
    for src, dst in cols_map.items():
        cols_out[dst] = gene_series.map(sub[src]) if src in sub.columns else np.nan


def main():
    genes = pd.Series(PANEL, name="gene")
    cols = {"gene": genes, "group": pd.Series([G2GRP[g] for g in PANEL])}

    # 1. Kong scRNA (seed discovery cohort; NOT independent of Kong Visium!)
    collect_cols(genes, cols, OUT_DIR / "scrna_kong_paired_295genes.csv",
                 lambda d: d[(d.subset == "all_fibro") & (d.min_cells == 20)], {
                     "mean_diff": "kong_sc7_mean", "n_inc": "kong_sc7_inc", "wilcox_p": "kong_sc7_p",
                     "adj_il1b_intercept": "kong_sc7_adj_il1b", "adj_myeloid_intercept": "kong_sc7_adj_myeloid",
                 })
    collect_cols(genes, cols, OUT_DIR / "scrna_kong_balanced_295genes.csv",
                 lambda d: d[d["mode"] == "bal_match_subtypes"], {
                     "median_mean_diff": "kong_bal6_med", "donors_pos_median": "kong_bal6_pos",
                 })
    collect_cols(genes, cols, OUT_DIR / "scrna_kong_balanced_295genes.csv",
                 lambda d: d[d["mode"] == "bal_drop_CXCL1"], {
                     "median_mean_diff": "kong_noCX5_med", "donors_pos_median": "kong_noCX5_pos",
                 })

    # 2. Independent full-thickness surgical scRNA: E-MTAB-11792 (RLH/QMUL)
    collect_cols(genes, cols, OUT_DIR / "scrna_emtab11792_paired.csv",
                 lambda d: d[d["mode"] == "strict_fibro"], {
                     "paired_mean_diff": "rlh_stric_fibro_mean", "n_inc": "rlh_stric_fibro_inc",
                     "n_paired": "rlh_stric_fibro_n", "all4v4_mean_diff": "rlh_stric_all4v4",
                 })
    collect_cols(genes, cols, OUT_DIR / "scrna_emtab11792_paired.csv",
                 lambda d: d[d["mode"] == "broad_fibro"], {
                     "paired_mean_diff": "rlh_broad_fibro_mean", "n_inc": "rlh_broad_fibro_inc",
                 })
    collect_cols(genes, cols, OUT_DIR / "scrna_emtab11792_paired.csv",
                 lambda d: d[d["mode"] == "all_cells_digest"], {
                     "paired_mean_diff": "rlh_digest_mean", "n_inc": "rlh_digest_inc",
                 })

    # 3. Independent intra-run HTO-multiplexed stromal scRNA: Oxford GSE284230
    for phen, pfx in [("Stricturing", "ox_stric"), ("Inflammatory", "ox_infl"), ("Fistulating", "ox_fist")]:
        collect_cols(genes, cols, OUT_DIR / "scrna_oxford_gse284230_paired.csv",
                     lambda d, p=phen: d[(d["mode"] == "strict_fibro") & (d.phenotype == p)], {
                         "mean_diff": f"{pfx}_strict_mean", "n_inc": f"{pfx}_strict_inc",
                         "inv_minus_hc": f"{pfx}_inv_vs_hc",
                     })
        collect_cols(genes, cols, OUT_DIR / "scrna_oxford_gse284230_paired.csv",
                     lambda d, p=phen: d[(d["mode"] == "broad_fibro") & (d.phenotype == p)], {
                         "mean_diff": f"{pfx}_broad_mean", "n_inc": f"{pfx}_broad_inc",
                     })
        collect_cols(genes, cols, OUT_DIR / "scrna_oxford_gse284230_paired.csv",
                     lambda d, p=phen: d[(d["mode"] == "strict_fibro_margin2") & (d.phenotype == p)], {
                         "mean_diff": f"{pfx}_m2_mean", "n_inc": f"{pfx}_m2_inc",
                     })

    # 4. Independent paired bulk RNA-seq: E-MTAB-12788 (Erlangen/Charite)
    collect_cols(genes, cols, OUT_DIR / "bulk_emtab12788_paired.csv", None, {
        "mean_diff": "e12_unadj_mean", "n_inc": "e12_n_inc", "wilcox_p": "e12_wilcox_p",
        "adj_infl_intercept": "e12_adj_infl", "adj_infl_se": "e12_adj_infl_se", "adj_infl_p": "e12_adj_infl_p",
        "adj_epi_intercept": "e12_adj_epi",
        "adj_smc_intercept": "e12_adj_smc", "adj_mac_intercept": "e12_adj_mac",
    })

    # 5. Penetrating vs stricturing FFPE NanoString: GSE259353 (Porto)
    collect_cols(genes, cols, OUT_DIR / "bulk_gse259353_full.csv",
                 lambda d: d[d.scale == "deposited_norm"], {
                     "B2_minus_B3o_batch": "g25_B2_vs_B3o_batch", "B3s_minus_B3o_batch": "g25_B3s_vs_B3o_batch",
                     "B2_minus_B3s_batch": "g25_B2_vs_B3s_batch",
                     "B2_B3o_drop12_min": "g25_B2_B3o_d12_min", "B2_B3o_drop12_max": "g25_B2_B3o_d12_max",
                 })

    # 6. Cultured fibroblast / pure-mesenchymal cohorts: GSE192786 & GSE99816 + field-effect GSE66207
    collect_cols(genes, cols, OUT_DIR / "bulk_gse192786_audit.csv", None, {
        "fib_minus_nf_log2cpm": "g19_fib_vs_nf", "fib_minus_nf_adj_SM": "g19_fib_vs_nf_adjSM",
        "S_minus_M_adj_fib": "g19_S_vs_M",
    })
    collect_cols(genes, cols, OUT_DIR / "bulk_gse99816_fibroblasts.csv", None, {
        "sten_vs_noncd_diff": "g99_sten_vs_noncd", "sten_vs_ninf_diff": "g99_sten_vs_ninf",
        "sten_vs_inf_diff": "g99_sten_vs_inf",
    })
    collect_cols(genes, cols, OUT_DIR / "bulk_gse66207_noninflamed_behavior.csv", None, {
        "B2_vs_B1_diff": "g66_B2_vs_B1", "B2_vs_B3_diff": "g66_B2_vs_B3",
    })

    # 7. Anatomical layer localization (NOT double-counted as replication!): Kong Visium & Oxford Visium
    collect_cols(genes, cols, OUT_DIR / "spatial_kong_visium_layers_296genes.csv", None, {
        "LP_F_minus_A": "kvis_LP_F_vs_A", "Muscle_F_minus_A": "kvis_Muscle_F_vs_A",
        "Hist_Ulcer_Infl_F": "kvis_ulcer_F", "Hist_Chronic_EarlyStric_F_no110201": "kvis_chronic_F",
        "Hist_Chronic_vs_Normal_F": "kvis_chronic_vs_normal_F",
        "Ulcer_minus_ChronicEarlyStric": "kvis_ulcer_minus_chronic",
        "Ulcer_minus_ChronicVsNormal": "kvis_ulcer_minus_chronvsnorm",
        "Cluster_Inflammatory_F": "kvis_cluster_infl", "Cluster_Muscle_F": "kvis_cluster_muscle",
        "Cluster_Adipose_F": "kvis_cluster_adipose",
    })
    collect_cols(genes, cols, OUT_DIR / "spatial_oxford_visium_6slides_296genes.csv", None, {
        "All_Stricturing": "ovis_stric", "All_Fistulating": "ovis_fist",
        "All_Inflammatory": "ovis_infl", "All_Healthy": "ovis_hc",
        "Ulcer_minus_Muscle": "ovis_ulcer_minus_muscle",
    })

    # 8. Open mucosal ulceration & inflammatory controls (biopsy-weighted, donor-weighted, & anatomically matched)
    for ctr, dst in [
        ("CD_Ileum_I_vs_NonI", "msccr_cdi_u"),
        ("UC_Colon_I_vs_NonI", "msccr_uc_u"),
        ("CD_Nancy4_ulcer_vs_Nancy0", "msccr_nancy4_cd"),
        ("UC_Nancy4_ulcer_vs_Nancy0", "msccr_nancy4_uc"),
        ("UC_Nancy4_ulcer_vs_Nancy0_DonorMean", "msccr_nancy4_uc_donor"),
        ("UC_Nancy4_ulcer_vs_Nancy0_DonorDisjoint", "msccr_nancy4_uc_disjoint"),
        ("CD_Ileum_Nancy4_vs_Nancy0", "msccr_cd_ileum_nancy4"),
        ("CD_Ileum_Nancy4_vs_Nancy0_DonorMean", "msccr_cd_ileum_nancy4_donor"),
        ("CD_Ileum_Nancy4_vs_Nancy0_DonorDisjoint", "msccr_cd_ileum_nancy4_disjoint"),
        ("CD_Colon_Nancy4_vs_Nancy0", "msccr_cd_colon_nancy4"),
        ("CD_Colon_Nancy4_vs_Nancy0_DonorMean", "msccr_cd_colon_nancy4_donor"),
        ("CD_Colon_Nancy4_vs_Nancy0_DonorDisjoint", "msccr_cd_colon_nancy4_disjoint"),
        ("UC_Colon_Nancy4_vs_Nancy0", "msccr_uc_colon_nancy4"),
        ("UC_Colon_Nancy4_vs_Nancy0_DonorMean", "msccr_uc_colon_nancy4_donor"),
        ("UC_Colon_Nancy4_vs_Nancy0_DonorDisjoint", "msccr_uc_colon_nancy4_disjoint"),
        ("UC_RectumSigmoid_Nancy4_vs_Nancy0", "msccr_uc_recsig_nancy4"),
        ("UC_RectumSigmoid_Nancy4_vs_Nancy0_DonorMean", "msccr_uc_recsig_nancy4_donor"),
        ("UC_RectumSigmoid_Nancy4_vs_Nancy0_DonorDisjoint", "msccr_uc_recsig_nancy4_disjoint"),
        ("UC_RegionStratified_Nancy4_vs_Nancy0", "msccr_uc_region_strat_nancy4"),
        ("UC_Rectum_Nancy4_vs_Nancy0", "msccr_uc_rectum_nancy4"),
        ("UC_Rectum_Nancy4_vs_Nancy0_DonorMean", "msccr_uc_rectum_nancy4_donor"),
        ("UC_Rectum_Nancy4_vs_Nancy0_DonorDisjoint", "msccr_uc_rectum_nancy4_disjoint"),
    ]:
        collect_cols(genes, cols, OUT_DIR / "controls_msccr_gse193677.csv",
                     lambda d, c=ctr: d[d.contrast == c], {"mean_diff_unadj": dst})
    collect_cols(genes, cols, OUT_DIR / "controls_msccr_gse193677.csv",
                 lambda d: d[d.contrast == "CD_Ileum_I_vs_NonI"], {"adj_infl_beta": "msccr_cdi_adj_infl"})
    for ctr, dst in [
        ("TAURUS_CD_Inf_vs_NonInf", "taurus_cd_inf"),
        ("TAURUS_UC_Inf_vs_NonInf", "taurus_uc_inf"),
        ("TAURUS_CD_rho_InflScore", "taurus_cd_rho"),
        ("GSE112366_rho_MSCCR_severity", "uniti2_ileum_rho"),
        ("GSE207022_rho_MSCCR_severity", "uniti2_rectum_rho"),
        ("E-MTAB-7914_rho_MSCCR_severity", "emtab7914_cd_rho"),
    ]:
        collect_cols(genes, cols, OUT_DIR / "controls_cached_cohorts.csv",
                     lambda d, c=ctr: d[d.contrast == c], {"effect_unadj": dst})
    for ctr, dst in [
        ("GSE234736_CD_All_Inf_vs_Uninf", "g23_cd_inf"),
        ("GSE234736_UC_All_Inf_vs_Uninf", "g23_uc_inf"),
        ("GSE16879_CDi_Pre_vs_Ctrl", "g16_cdi_vs_ctrl"),
        ("GSE16879_UC_Pre_vs_Ctrl", "g16_uc_vs_ctrl"),
    ]:
        collect_cols(genes, cols, OUT_DIR / "controls_gse234736_gse16879.csv",
                     lambda d, c=ctr: d[d.contrast == c], {"effect_unadj": dst})

    # 9. Stage 3: GLIS3 bidirectional CRISPR screen & IBDVerse fibroblast eQTLs
    collect_cols(genes, cols, OUT_DIR / "stage3_glis3_crispr_panel.csv", None, {
        "ko_p": "crispr_ko_p", "ko_fdr_all": "crispr_ko_fdr_all", "ko_mean_logfc": "crispr_ko_logfc",
        "act_p": "crispr_act_p", "act_fdr_all": "crispr_act_fdr_all", "act_mean_logfc": "crispr_act_logfc",
    })
    collect_cols(genes, cols, OUT_DIR / "stage3_ibdverse_eqtls_panel.csv", None, {
        "QTD000806_p_beta": "eqtl_cpm_pbeta", "QTD000806_bh_all": "eqtl_cpm_bh_all",
        "QTD000814_p_beta": "eqtl_adamdec1_pbeta", "QTD000816_p_beta": "eqtl_adgrl3_pbeta",
    })

    m = pd.DataFrame(cols)

    # Exact gate-coverage tracking (289/296 complete; 7 incomplete)
    req4 = ["kong_bal6_pos", "e12_n_inc", "ox_stric_strict_inc", "ox_stric_strict_mean", "ox_infl_strict_mean", "msccr_uc_colon_nancy4"]
    req6 = req4 + ["rlh_stric_fibro_inc", "e12_adj_infl"]
    miss_labels = []
    for _, row in m.iterrows():
        miss = []
        if pd.isna(row["kong_bal6_pos"]):
            miss.append("Kong_scRNA")
        if pd.isna(row["e12_n_inc"]) or pd.isna(row["e12_adj_infl"]):
            miss.append("E-MTAB-12788")
        if pd.isna(row["ox_stric_strict_inc"]) or pd.isna(row["ox_infl_strict_mean"]):
            miss.append("Oxford_GSE284230")
        if pd.isna(row["rlh_stric_fibro_inc"]):
            miss.append("E-MTAB-11792")
        if pd.isna(row["msccr_uc_colon_nancy4"]):
            miss.append("MSCCR_GSE193677")
        miss_labels.append(";".join(miss))

    flags = {}
    flags["complete_4gate_coverage"] = m[req4].notna().all(axis=1)
    flags["complete_6gate_coverage"] = m[req6].notna().all(axis=1)
    flags["missing_gate_cohorts"] = miss_labels

    # Original pre-specified gate flags (preserved verbatim!) + donor-weighted & rectum-only counterparts
    flags["replicated_kong_bal6_ge5"] = m["kong_bal6_pos"].fillna(-1) >= 5
    flags["replicated_e12_ge7of8"] = m["e12_n_inc"].fillna(-1) >= 7
    flags["survives_e12_infl_adj_gt05"] = m["e12_adj_infl"].fillna(-999) > 0.5
    flags["replicated_ox_stric_gt_infl"] = (
        (m["ox_stric_strict_inc"].fillna(-1) >= 2)
        & (m["ox_stric_strict_mean"] > m["ox_infl_strict_mean"])
    )
    flags["replicated_rlh_ge2of3"] = m["rlh_stric_fibro_inc"].fillna(-1) >= 2
    flags["replicated_rlh_3of3"] = m["rlh_stric_fibro_inc"].fillna(-1) == 3

    flags["low_uc_ulcer_lt05_unstrat"] = m["msccr_nancy4_uc"] < 0.5
    flags["low_uc_ulcer_lt05_colon"] = m["msccr_uc_colon_nancy4"] < 0.5
    flags["low_uc_ulcer_lt05_colon_donor"] = m["msccr_uc_colon_nancy4_donor"] < 0.5
    flags["low_uc_ulcer_lt05_colon_disjoint"] = m["msccr_uc_colon_nancy4_disjoint"] < 0.5
    flags["low_uc_ulcer_lt05_rectum"] = m["msccr_uc_rectum_nancy4_donor"] < 0.5

    base3 = flags["complete_4gate_coverage"] & flags["replicated_kong_bal6_ge5"] & flags["replicated_e12_ge7of8"] & flags["replicated_ox_stric_gt_infl"]
    flags["passes_all_strict_gates_unstrat"] = base3 & flags["low_uc_ulcer_lt05_unstrat"]
    flags["passes_all_strict_gates_colon_matched"] = base3 & flags["low_uc_ulcer_lt05_colon"]
    flags["passes_all_strict_gates_colon_donor"] = base3 & flags["low_uc_ulcer_lt05_colon_donor"]
    flags["passes_all_strict_gates_colon_disjoint"] = base3 & flags["low_uc_ulcer_lt05_colon_disjoint"]
    flags["passes_all_strict_gates_rectum"] = base3 & flags["low_uc_ulcer_lt05_rectum"]

    extra2 = flags["complete_6gate_coverage"] & flags["replicated_rlh_3of3"] & flags["survives_e12_infl_adj_gt05"]
    flags["passes_all_strict_gates_plus_rlh_adj"] = flags["passes_all_strict_gates_colon_matched"] & extra2
    flags["passes_all_strict_gates_plus_rlh_adj_colon_donor"] = flags["passes_all_strict_gates_colon_donor"] & extra2
    flags["passes_all_strict_gates_plus_rlh_adj_colon_disjoint"] = flags["passes_all_strict_gates_colon_disjoint"] & extra2
    flags["passes_all_strict_gates_plus_rlh_adj_rectum"] = flags["passes_all_strict_gates_rectum"] & extra2

    m = pd.concat([m, pd.DataFrame(flags)], axis=1)

    out_p = OUT_DIR / "master_296gene_benchmark.csv"
    m.to_csv(out_p, index=False, float_format="%.6g")
    n_comp = int(m["complete_6gate_coverage"].sum())
    print(f"SAVED {out_p} ({m.shape[0]} rows x {m.shape[1]} cols; complete gate coverage = {n_comp}/{len(m)})", flush=True)
    for col in [
        "passes_all_strict_gates_unstrat",
        "passes_all_strict_gates_colon_matched",
        "passes_all_strict_gates_colon_donor",
        "passes_all_strict_gates_rectum",
        "passes_all_strict_gates_plus_rlh_adj",
        "passes_all_strict_gates_plus_rlh_adj_colon_donor",
        "passes_all_strict_gates_plus_rlh_adj_rectum",
    ]:
        gs = m.loc[m[col], "gene"].tolist()
        print(f"  {col}: {len(gs)}/{n_comp} | genes: {gs}", flush=True)


if __name__ == "__main__":
    main()
