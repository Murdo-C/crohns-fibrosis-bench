"""Supplement controls_cached_cohorts.csv with GSE234736 (CD/UC Inf vs Uninf) and GSE16879 (CDi/CDc/UC Pre vs Ctrl)."""
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gene_panel import all_panel_genes, gene_to_group
from analyze_bulk_and_controls import (
    RAW_W5, OUT_DIR, INFL_GENES, composite_score, ols_coef_p, bh_fdr,
    parse_series_matrix, load_gpl_mapping, collapse_probes_to_genes, load_gse234736,
)

PANEL = all_panel_genes()
G2GRP = gene_to_group()

def main():
    out = []
    # 1. GSE234736 (Benaroya: Crohns Disease & Ulcerative Colitis, Inflamed? yes vs no)
    m23, x23 = load_gse234736()
    x23.index = x23.index.astype(str).str.upper()
    for dx_lbl, dx_pat in [("CD", "Crohn"), ("UC", "Ulcerative")]:
        bm = m23["dx"].astype(str).str.contains(dx_pat, case=False)
        # Check baseline/pre-tx AND all samples (separate!)
        for sub_lbl, extra in [("All", pd.Series(True, index=m23.index)), ("Pre", m23["Vedo Tx"].astype(str).str.strip().str.lower().str.match(r"^(?:pre|baseline|naive|no|0)$"))]:
            ia = m23.index[bm & extra & (m23["Inflamed?"].astype(str).str.lower() == "yes")]
            ib = m23.index[bm & extra & (m23["Inflamed?"].astype(str).str.lower() == "no")]
            if len(ia) < 3 or len(ib) < 3:
                continue
            sub = ia.union(ib)
            y_grp = np.array([1.0 if s in ia else 0.0 for s in sub])
            infl = composite_score(x23[sub], INFL_GENES).to_numpy()
            for g in PANEL:
                if g not in x23.index:
                    continue
                a, b = x23.loc[g, ia].to_numpy(), x23.loc[g, ib].to_numpy()
                ba, _, pa = ols_coef_p(np.column_stack([np.ones(len(sub)), y_grp, infl]), x23.loc[g, sub].to_numpy(), 1)
                out.append({
                    "cohort": "GSE234736", "contrast": f"GSE234736_{dx_lbl}_{sub_lbl}_Inf_vs_Uninf",
                    "gene": g, "group": G2GRP[g], "n_a": len(ia), "n_b": len(ib),
                    "effect_unadj": float(a.mean() - b.mean()), "unadj_p": float(mannwhitneyu(a, b).pvalue),
                    "adj_infl_beta": ba, "adj_infl_p": pa, "metric": "mean_diff_log2",
                })

    # 2. GSE16879 (KU Leuven: CDi, CDc, UC before first IFX vs tissue-matched Control)
    m16, x16 = parse_series_matrix(str(RAW_W5 / "GSE16879_series_matrix.txt.gz"))
    g16 = collapse_probes_to_genes(x16, load_gpl_mapping("GPL570"), method="max_iqr")
    g16.index = g16.index.astype(str).str.upper()
    if g16.values.max() > 100:
        # GSE16879 series matrix is linear RMA/MAS5 intensity scale -> log2 transform
        g16 = np.log2(np.maximum(g16, 1.0))
    pre = m16["before_or_after_first_infliximab_treatment"].astype(str).str.contains("Before", case=False)
    for cname, pa, pb in [
        ("GSE16879_CDi_Pre_vs_Ctrl", pre & (m16["disease"] == "CD") & (m16["tissue"] == "Ileum"), (m16["disease"] == "Control") & (m16["tissue"] == "Ileum")),
        ("GSE16879_CDc_Pre_vs_Ctrl", pre & (m16["disease"] == "CD") & (m16["tissue"] == "Colon"), (m16["disease"] == "Control") & (m16["tissue"] == "Colon")),
        ("GSE16879_UC_Pre_vs_Ctrl", pre & (m16["disease"] == "UC") & (m16["tissue"] == "Colon"), (m16["disease"] == "Control") & (m16["tissue"] == "Colon")),
        ("GSE16879_CDi_Post_vs_Pre_NR", (~pre) & (m16["disease"] == "CD") & (m16["tissue"] == "Ileum") & (m16["response_to_infliximab"] == "No"), pre & (m16["disease"] == "CD") & (m16["tissue"] == "Ileum") & (m16["response_to_infliximab"] == "No")),
    ]:
        ia = m16.loc[pa, "geo_accession"].tolist()
        ib = m16.loc[pb, "geo_accession"].tolist()
        if len(ia) < 3 or len(ib) < 3:
            continue
        sub = ia + ib
        y_grp = np.array([1.0] * len(ia) + [0.0] * len(ib))
        infl = composite_score(g16[sub], INFL_GENES).to_numpy()
        for g in PANEL:
            if g not in g16.index:
                continue
            a, b = g16.loc[g, ia].to_numpy(), g16.loc[g, ib].to_numpy()
            ba, _, p_adj = ols_coef_p(np.column_stack([np.ones(len(sub)), y_grp, infl]), g16.loc[g, sub].to_numpy(), 1)
            out.append({
                "cohort": "GSE16879", "contrast": cname, "gene": g, "group": G2GRP[g],
                "n_a": len(ia), "n_b": len(ib), "effect_unadj": float(a.mean() - b.mean()),
                "unadj_p": float(mannwhitneyu(a, b).pvalue), "adj_infl_beta": ba, "adj_infl_p": p_adj,
                "metric": "mean_diff_log2",
            })

    extra_df = pd.DataFrame(out)
    extra_df.to_csv(OUT_DIR / "controls_gse234736_gse16879.csv", index=False)
    print("Saved extra controls:", extra_df["contrast"].value_counts().to_dict(), flush=True)
    # Print pilot 8 summary
    sub = extra_df[extra_df["gene"].isin(["CTHRC1", "GLIS3", "TWIST1", "POSTN", "IL11", "FAP", "COL1A1", "PDGFRA"])]
    piv = sub.pivot(index="gene", columns="contrast", values="effect_unadj")
    print(piv.round(2).to_string())

if __name__ == "__main__":
    main()
