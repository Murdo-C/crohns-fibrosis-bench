"""Stage 1 & Stage 2: Harmonized 296-gene bulk stricturing/fibrosis replication & mucosal ulceration/inflammation controls.

Cohorts:
  Stricturing / Fibrosis / Behavior bulk & cultured cohorts:
    1. E-MTAB-12788 (8 paired Stenose vs Normal intestinal biopsies, Erlangen/Charite, PMID 37207229)
    2. GSE259353    (36 FFPE ileal surgical NanoString: 12 B2, 12 B3s, 12 B3o; Porto, PMID 38700484)
    3. GSE192786    (40 pure-mesenchymal/fibroblast-like profile samples; San Raffaele)
    4. GSE99816     (21 cultured ileal fibroblasts -> collapsed to unique patient x stage)
    5. GSE66207     (33 macroscopically non-inflamed colon: B2 n=6 vs B1 n=6, B3 n=8, Ctrl n=13)
  Open Mucosal Ulceration / Non-Stricturing Inflammatory Controls (zero re-download, ExtUSB cache):
    6. MSCCR GSE193677 (2,490 biopsies: CD.I vs CD.NonI ileum/colon, UC.I vs UC.NonI, Nancy 4 ulcer vs 0, paired!)
    7. TAURUS Zenodo 14007626 (216 scRNA pseudobulks: CD/UC Inflamed vs Non_Inflamed, paired, R vs NR)
    8. GSE234736    (Benaroya CD & UC inflamed vs uninflamed biopsies)
    9. GSE112366    (UNITI-2 Ileum: Spearman rho vs ileal SES-CD & MSCCR severity score)
   10. GSE207022    (UNITI-2 Rectum: Spearman rho vs MSCCR severity score)
   11. E-MTAB-7914  (KU Leuven CD: Spearman rho vs MSCCR severity score)
   12. GSE16879     (KU Leuven CDc, CDi, UC inflamed vs healthy controls)

Guardrail: ALWAYS report BOTH unadjusted AND inflammation/ulceration/epithelial/smooth-muscle-adjusted effects!
"""
import gzip
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, t as student_t, wilcoxon

import re

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gene_panel import all_panel_genes, gene_to_group
from paths import CACHE_DIR, OUT_DIR, PROC_W5, RAW_FIB, RAW_W5
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def normalize_gene_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.index = df.index.astype(str).str.strip().str.upper()
    if df.index.duplicated().any():
        df = df.groupby(level=0).mean()
    return df


def parse_series_matrix(path: str):
    meta, char_rows = {}, []
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                expr = pd.read_csv(f, sep="\t", index_col=0, comment="!")
                break
            if not line.startswith("!Sample_"):
                continue
            parts = line.rstrip("\n").split("\t")
            key = parts[0].replace("!Sample_", "")
            vals = [p.strip('"') for p in parts[1:]]
            if key == "characteristics_ch1":
                char_rows.append(vals)
            elif key not in meta:
                meta[key] = vals
    df_meta = pd.DataFrame(meta)
    for idx, row in enumerate(char_rows):
        parsed_keys, parsed_vals = [], []
        for v in row:
            if ":" in v:
                k, val = v.split(":", 1)
                parsed_keys.append(k.strip().lower().replace(" ", "_"))
                parsed_vals.append(val.strip())
            else:
                parsed_keys.append(f"char_{idx}")
                parsed_vals.append(v.strip())
        uniq_keys = [k for k in dict.fromkeys(parsed_keys) if k]
        col_name = uniq_keys[0] if len(uniq_keys) == 1 else f"char_{idx}"
        if col_name in df_meta.columns:
            col_name = f"{col_name}_{idx}"
        df_meta[col_name] = parsed_vals
    expr.index = expr.index.astype(str).str.strip('"')
    expr.columns = [str(c).strip('"') for c in expr.columns]
    return df_meta, expr.astype(float)


def load_gpl_mapping(gpl_name: str) -> dict:
    probe_to_syms = {}
    with gzip.open(f"{RAW_W5}/{gpl_name}.annot.gz", "rt", errors="replace") as f:
        in_tbl, sym_idx = False, -1
        for line in f:
            if line.startswith("!platform_table_begin"):
                sym_idx = f.readline().rstrip("\n").split("\t").index("Gene symbol")
                in_tbl = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if in_tbl:
                parts = line.rstrip("\n").split("\t")
                if len(parts) <= sym_idx:
                    continue
                pid, raw_sym = parts[0].strip(), parts[sym_idx].strip()
                if not raw_sym or raw_sym == "---":
                    continue
                syms = [s.strip() for s in raw_sym.split("///") if s.strip() and s.strip() != "---"]
                if syms:
                    probe_to_syms[pid] = syms
    return probe_to_syms


def collapse_probes_to_genes(expr_df: pd.DataFrame, probe_to_syms: dict, method: str = "max_iqr") -> pd.DataFrame:
    vals = expr_df.values
    probe_pos = {pid: i for i, pid in enumerate(expr_df.index)}
    iqrs = np.nanpercentile(vals, 75, axis=1) - np.nanpercentile(vals, 25, axis=1)
    sym_unique, sym_all = {}, {}
    for pid, syms in probe_to_syms.items():
        pos = probe_pos.get(pid)
        if pos is None:
            continue
        is_uniq = len(syms) == 1
        for s in syms:
            sym_all.setdefault(s, []).append(pos)
            if is_uniq:
                sym_unique.setdefault(s, []).append(pos)
    syms_out, rows_out = [], []
    for sym, all_pos in sym_all.items():
        pos_list = sym_unique.get(sym, all_pos)
        syms_out.append(sym)
        if len(pos_list) == 1:
            rows_out.append(vals[pos_list[0]])
        else:
            best_pos = max(pos_list, key=lambda p: iqrs[p])
            rows_out.append(vals[best_pos])
    return normalize_gene_index(pd.DataFrame(np.vstack(rows_out), index=syms_out, columns=expr_df.columns))


def load_msccr_ridge_weights() -> dict:
    return {t: pd.read_csv(f"{PROC_W5}/msccr_{t.lower()}_ridge_weights.csv", index_col=0)["weight"] for t in ["Ileum", "Colon"]}


def score_msccr_ridge(gene_mat: pd.DataFrame, weights: pd.Series) -> pd.Series:
    mat = normalize_gene_index(gene_mat)
    common = mat.index.intersection(weights.index)
    sub = mat.loc[common]
    z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1, ddof=1).replace(0, np.nan), axis=0).dropna()
    s = pd.Series(z.T.values @ weights.loc[z.index].values, index=mat.columns)
    return (s - s.mean()) / s.std(ddof=1) if s.std(ddof=1) > 0 else s


def load_gse234736():
    s2_raw = pd.read_csv(f"{RAW_W5}/GSE234736_Supplementary_Table_2.csv.gz", header=None, low_memory=False)
    dx_vals = [re.sub(r"\.\d+$", "", str(x)) for x in s2_raw.iloc[0, 2:].values]
    meta = pd.DataFrame({"dx": dx_vals})
    for r in range(1, 15):
        meta[str(s2_raw.iloc[r, 1]).strip()] = s2_raw.iloc[r, 2:].values
    lib_ids = s2_raw.iloc[15, 2:].values.astype(str)
    meta["lib_id"] = lib_ids
    meta = meta.set_index("lib_id")
    expr = s2_raw.iloc[16:, 1:].copy()
    expr.columns = ["gene_symbol"] + list(lib_ids)
    expr = expr[expr["gene_symbol"].notna()].copy()
    for c in lib_ids:
        expr[c] = expr[c].astype(float)
    if expr["gene_symbol"].duplicated().any():
        expr["_iqr"] = expr[lib_ids].quantile(0.75, axis=1) - expr[lib_ids].quantile(0.25, axis=1)
        expr = expr.sort_values("_iqr", ascending=False).drop_duplicates("gene_symbol").drop(columns=["_iqr"])
    return meta, normalize_gene_index(expr.set_index("gene_symbol")[lib_ids])

PANEL = all_panel_genes()
G2GRP = gene_to_group()

# Pre-specified adjustment composite definitions (strictly from gene_panel.py control groups)
INFL_GENES = ["S100A8", "S100A9", "CXCL8", "IL1B"]
EPI_GENES = ["EPCAM", "KRT20", "VIL1"]
SMC_GENES = ["MYH11", "DES", "CNN1"]
MAC_GENES = ["CD68", "CSF1R", "C1QA", "SPP1"]


def bh_fdr(pvals) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    out = np.full_like(pvals, np.nan)
    ok = np.isfinite(pvals)
    if not ok.any():
        return out
    p = pvals[ok]
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    res = np.empty(n)
    res[order] = q
    out[ok] = res
    return out


def ols_coef_p(X: np.ndarray, y: np.ndarray, coef_idx: int):
    """Return (beta, se, p_two_sided) for coef_idx in OLS X @ beta = y."""
    n, k = X.shape
    if n <= k or np.linalg.matrix_rank(X) < k or np.nanstd(y) == 0:
        return np.nan, np.nan, np.nan
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    df = n - k
    s2 = float(resid @ resid) / df
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return float(beta[coef_idx]), np.nan, np.nan
    se = float(np.sqrt(max(cov[coef_idx, coef_idx], 0.0)))
    if se == 0:
        return float(beta[coef_idx]), 0.0, np.nan
    tstat = float(beta[coef_idx]) / se
    pval = float(2.0 * student_t.sf(abs(tstat), df))
    return float(beta[coef_idx]), se, pval


def composite_score(mat: pd.DataFrame, genes: list) -> pd.Series:
    """Mean z-score across available control genes (columns = samples)."""
    avail = [g for g in genes if g in mat.index and mat.loc[g].std(ddof=1) > 0]
    if not avail:
        return pd.Series(np.nan, index=mat.columns)
    sub = mat.loc[avail]
    z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1, ddof=1), axis=0)
    return z.mean(axis=0)


def parse_geo_meta(path: Path) -> pd.DataFrame:
    rows = {}
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_title"):
                rows["title"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_geo_accession"):
                rows["gsm"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                key = vals[0].split(":", 1)[0].strip() if ":" in vals[0] else "char"
                if key in rows:
                    key += f"_{len(rows)}"
                rows[key] = [v.split(":", 1)[1].strip() if ":" in v else v for v in vals]
    return pd.DataFrame(rows)


SYMBOL_ALIASES = {"CTGF": "CCN2"}
# Verified Ensembl GRCh37.75 (MSCCR) gene IDs whose Ensembl ID changed in GRCh38 (E-MTAB-12788)
GRCH37_OVERRIDES = {
    "ENSG00000110347": "MMP12",
    "ENSG00000006075": "CCL3",
    "ENSG00000129277": "CCL4",
    "ENSG00000120586": "MRC1",
}
# Antisense lncRNA (RP11-267N12.3) mis-labeled as RGS5 in GSE192786; keep only protein-coding ENSG00000143248
EXCLUDED_EIDS = {"ENSG00000232995"}


def build_ens2sym() -> dict:
    df = pd.read_csv(RAW_FIB / "gse192786/GSE192786_normalized_counts.tsv.gz", sep="\t", usecols=["Geneid", "Gene"])
    df = df.dropna(subset=["Geneid", "Gene"])
    e2s = {}
    for raw_id, raw_sym in zip(df["Geneid"].astype(str), df["Gene"].astype(str)):
        eid = raw_id.split(".")[0]
        if eid in EXCLUDED_EIDS:
            continue
        sym = str(raw_sym).strip()
        if not sym or sym.lower() == "nan":
            continue
        e2s[eid] = SYMBOL_ALIASES.get(sym, sym)
    e2s.update(GRCH37_OVERRIDES)
    return e2s


def analyze_emtab12788(ens2sym: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=== 1. E-MTAB-12788 (8 paired Stenose vs Normal) ===", flush=True)
    raw = pd.read_csv(RAW_FIB / "e-mtab-12788/SubRead_counts.txt", sep="\t", comment="#")
    raw["Gene"] = raw.index.astype(str).str.split(".").str[0].map(ens2sym)
    scols = [c for c in raw.columns if c != "Gene"]
    libs = raw[scols].sum(axis=0)
    raw_sym = raw[raw["Gene"].notna()].groupby("Gene")[scols].sum()
    logcpm = np.log2(1.0 + raw_sym.div(libs, axis=1) * 1e6)

    # Paired deltas P1..P8 (Stenose - Normal)
    pairs = [f"P{i}" for i in range(1, 9)]
    delta = pd.DataFrame({p: logcpm[f"{p}_Stenose"] - logcpm[f"{p}_Normal"] for p in pairs})

    def dscore(genes):
        avail = [g for g in genes if g in delta.index]
        # Paired score on standardized sample-level composite difference!
        return composite_score(logcpm, avail).loc[[f"{p}_Stenose" for p in pairs]].to_numpy() - \
               composite_score(logcpm, avail).loc[[f"{p}_Normal" for p in pairs]].to_numpy()

    d_infl = dscore(INFL_GENES)
    d_epi = dscore(EPI_GENES)
    d_smc = dscore(SMC_GENES)
    d_mac = dscore(MAC_GENES)

    rows = []
    b_cols = []
    # Check leverage at x=0 (intercept extrapolation warning when d_infl > 0 for all 8 pairs!)
    x_infl = d_infl
    X_infl = np.column_stack([np.ones(8), x_infl])
    h_x0_infl = float(np.array([1.0, 0.0]) @ np.linalg.inv(X_infl.T @ X_infl) @ np.array([1.0, 0.0]))
    for g in PANEL:
        if g not in delta.index:
            continue
        dv = delta.loc[g].to_numpy(dtype=float)
        inc = int((dv > 0).sum())
        dec = int((dv < 0).sum())
        tie = int((dv == 0).sum())
        try:
            wp = float(wilcoxon(dv).pvalue) if np.any(dv != 0) else 1.0
        except Exception:
            wp = np.nan
        loo = (dv.sum() - dv) / (len(dv) - 1)
        b_infl, se_infl, p_infl = ols_coef_p(X_infl, dv, 0)
        b_epi, se_epi, p_epi = ols_coef_p(np.column_stack([np.ones(8), d_epi]), dv, 0)
        b_smc, se_smc, p_smc = ols_coef_p(np.column_stack([np.ones(8), d_smc]), dv, 0)
        b_mac, se_mac, p_mac = ols_coef_p(np.column_stack([np.ones(8), d_mac]), dv, 0)
        r_infl = float(np.corrcoef(dv, d_infl)[0, 1]) if dv.std() > 0 else np.nan
        r_smc = float(np.corrcoef(dv, d_smc)[0, 1]) if dv.std() > 0 else np.nan
        rows.append({
            "cohort": "E-MTAB-12788",
            "gene": g, "group": G2GRP[g],
            "n_pairs": 8,
            "mean_diff": float(dv.mean()),
            "median_diff": float(np.median(dv)),
            "n_inc": inc, "n_dec": dec, "n_tie": tie,
            "wilcox_p": wp,
            "loo_min": float(loo.min()), "loo_max": float(loo.max()),
            "adj_infl_intercept": b_infl, "adj_infl_se": se_infl, "adj_infl_p": p_infl, "adj_infl_h_x0": h_x0_infl,
            "adj_epi_intercept": b_epi, "adj_epi_se": se_epi, "adj_epi_p": p_epi,
            "adj_smc_intercept": b_smc, "adj_smc_se": se_smc, "adj_smc_p": p_smc,
            "adj_mac_intercept": b_mac, "adj_mac_se": se_mac, "adj_mac_p": p_mac,
            "r_with_d_infl": r_infl, "r_with_d_smc": r_smc,
            "median_cpm_normal": float((2**logcpm.loc[g, [f"{p}_Normal" for p in pairs]] - 1).median()),
            "median_cpm_stenose": float((2**logcpm.loc[g, [f"{p}_Stenose" for p in pairs]] - 1).median()),
        })
    df = pd.DataFrame(rows)
    df["wilcox_fdr"] = bh_fdr(df["wilcox_p"])
    df["adj_infl_fdr"] = bh_fdr(df["adj_infl_p"])
    df["adj_epi_fdr"] = bh_fdr(df["adj_epi_p"])
    df["adj_smc_fdr"] = bh_fdr(df["adj_smc_p"])
    df["adj_mac_fdr"] = bh_fdr(df["adj_mac_p"])
    df.to_csv(OUT_DIR / "bulk_emtab12788_paired.csv", index=False)
    print(f"  Saved {len(df)} genes. h(x=0)={h_x0_infl:.3f}, r(d_infl,d_mac)={np.corrcoef(d_infl,d_mac)[0,1]:.3f}, r(d_infl,d_epi)={np.corrcoef(d_infl,d_epi)[0,1]:.3f}", flush=True)
    return df, logcpm


def analyze_gse259353() -> pd.DataFrame:
    print("=== 2. GSE259353 (36 NanoString B2 / B3s / B3o) ===", flush=True)
    meta = parse_geo_meta(RAW_FIB / "gse259353/GSE259353_series_matrix.txt.gz")
    meta["sid"] = meta["title"].str.split().str[0]
    meta["age_num"] = pd.to_numeric(meta["age"], errors="coerce")
    meta["is_male"] = (meta["gender"] == "Male").astype(float)
    meta = meta.set_index("sid")

    norm = pd.read_csv(RAW_FIB / "gse259353/GSE259353_counts_normalized.txt.gz", sep="\t")
    raw = pd.read_csv(RAW_FIB / "gse259353/GSE259353_counts.txt.gz", sep="\t")
    sids = [c for c in norm.columns if c.startswith("H")]
    meta = meta.loc[sids].copy()
    raw_sums = raw[sids].sum(axis=0).astype(float)
    meta["raw_sum"] = raw_sums
    meta["log_depth"] = np.log2(raw_sums)

    mat_norm = norm.set_index("Symbol")[sids].astype(float)
    mat_raw_cpm = np.log2(1.0 + raw.set_index("Symbol")[sids].astype(float).div(raw_sums, axis=1) * 1e6)

    # Identify top PCA outliers objectively
    Xpca = mat_norm.T.values - mat_norm.T.values.mean(0)
    U, S, _ = np.linalg.svd(Xpca, full_matrices=False)
    meta["PC1"], meta["PC2"] = U[:, 0] * S[0], U[:, 1] * S[1]
    meta["pca_z_dist"] = np.sqrt((meta["PC1"] / meta["PC1"].std())**2 + (meta["PC2"] / meta["PC2"].std())**2)
    meta.reset_index().to_csv(OUT_DIR / "gse259353_sample_qc.csv", index=False)

    # Pre-specified inflammation proxy from available panel genes (CXCL8, IL1B, IL6, TNF)
    infl_avail = [g for g in ["CXCL8", "IL1B", "IL6", "TNF"] if g in mat_norm.index]
    infl_norm = composite_score(mat_norm, infl_avail).to_numpy()
    infl_raw = composite_score(mat_raw_cpm, infl_avail).to_numpy()

    g_b2 = (meta["group"] == "B2").astype(float).to_numpy()
    g_b3s = (meta["group"] == "B3s").astype(float).to_numpy()
    b2 = (meta["batch"] == "2").astype(float).to_numpy()
    b3 = (meta["batch"] == "3").astype(float).to_numpy()
    age = (meta["age_num"].to_numpy() - meta["age_num"].mean()) / meta["age_num"].std()
    sex = meta["is_male"].to_numpy()
    ldep = (meta["log_depth"].to_numpy() - meta["log_depth"].mean()) / meta["log_depth"].std()

    # Check ALL 1- and 2-sample deletions across ALL 36 samples (666 combinations!)
    n = len(meta)
    drop_idx_sets = [(i,) for i in range(n)] + list(itertools.combinations(range(n), 2))

    # Also test ALL 760 genes to establish module-level direction (not just pilot genes!)
    rows = []
    for scale_name, mat, infl_vec in [("deposited_norm", mat_norm, infl_norm), ("raw_log2cpm", mat_raw_cpm, infl_raw)]:
        for g in mat.index:
            y = mat.loc[g].to_numpy(dtype=float)
            # Ref = B3o
            bu_b2, _, pu_b2 = ols_coef_p(np.column_stack([np.ones(n), g_b2, g_b3s]), y, 1)
            bu_b3s, _, pu_b3s = ols_coef_p(np.column_stack([np.ones(n), g_b2, g_b3s]), y, 2)
            bb_b2, _, pb_b2 = ols_coef_p(np.column_stack([np.ones(n), g_b2, g_b3s, b2, b3]), y, 1)
            bb_b3s, _, pb_b3s = ols_coef_p(np.column_stack([np.ones(n), g_b2, g_b3s, b2, b3]), y, 2)
            bf_b2, _, pf_b2 = ols_coef_p(np.column_stack([np.ones(n), g_b2, g_b3s, b2, b3, age, sex, ldep]), y, 1)
            bf_b3s, _, pf_b3s = ols_coef_p(np.column_stack([np.ones(n), g_b2, g_b3s, b2, b3, age, sex, ldep]), y, 2)
            bi_b2, _, pi_b2 = ols_coef_p(np.column_stack([np.ones(n), g_b2, g_b3s, b2, b3, infl_vec]), y, 1)
            bi_b3s, _, pi_b3s = ols_coef_p(np.column_stack([np.ones(n), g_b2, g_b3s, b2, b3, infl_vec]), y, 2)

            # Full 1- and 2-deletion range on batch-adjusted model ONLY for panel genes (fast!)
            d12_b2_min = d12_b2_max = d12_b3s_min = d12_b3s_max = np.nan
            if g in G2GRP and scale_name == "deposited_norm":
                X_full = np.column_stack([np.ones(n), g_b2, g_b3s, b2, b3])
                vals_b2, vals_b3s = [], []
                for drops in drop_idx_sets:
                    keep = np.ones(n, dtype=bool)
                    for d in drops:
                        keep[d] = False
                    beta = np.linalg.lstsq(X_full[keep], y[keep], rcond=None)[0]
                    vals_b2.append(beta[1])
                    vals_b3s.append(beta[2])
                d12_b2_min, d12_b2_max = float(np.min(vals_b2)), float(np.max(vals_b2))
                d12_b3s_min, d12_b3s_max = float(np.min(vals_b3s)), float(np.max(vals_b3s))

            # Ref = B3s for B2 - B3s
            g_b3o = (meta["group"] == "B3o").astype(float).to_numpy()
            bb_b2_vs_b3s, _, pb_b2_vs_b3s = ols_coef_p(np.column_stack([np.ones(n), g_b2, g_b3o, b2, b3]), y, 1)

            rows.append({
                "scale": scale_name, "gene": g, "in_panel": g in G2GRP,
                "group": G2GRP.get(g, "other_nanostring"),
                "B2_minus_B3o_unadj": bu_b2, "B2_minus_B3o_unadj_p": pu_b2,
                "B3s_minus_B3o_unadj": bu_b3s, "B3s_minus_B3o_unadj_p": pu_b3s,
                "B2_minus_B3o_batch": bb_b2, "B2_minus_B3o_batch_p": pb_b2,
                "B3s_minus_B3o_batch": bb_b3s, "B3s_minus_B3o_batch_p": pb_b3s,
                "B2_minus_B3o_full": bf_b2, "B2_minus_B3o_full_p": pf_b2,
                "B3s_minus_B3o_full": bf_b3s, "B3s_minus_B3o_full_p": pf_b3s,
                "B2_minus_B3o_batch_infl": bi_b2, "B2_minus_B3o_batch_infl_p": pi_b2,
                "B3s_minus_B3o_batch_infl": bi_b3s, "B3s_minus_B3o_batch_infl_p": pi_b3s,
                "B2_minus_B3s_batch": bb_b2_vs_b3s, "B2_minus_B3s_batch_p": pb_b2_vs_b3s,
                "B2_B3o_drop12_min": d12_b2_min, "B2_B3o_drop12_max": d12_b2_max,
                "B3s_B3o_drop12_min": d12_b3s_min, "B3s_B3o_drop12_max": d12_b3s_max,
            })
    df = pd.DataFrame(rows)
    for sc in ["deposited_norm", "raw_log2cpm"]:
        m = df["scale"] == sc
        df.loc[m, "B2_minus_B3o_batch_fdr"] = bh_fdr(df.loc[m, "B2_minus_B3o_batch_p"])
        df.loc[m, "B3s_minus_B3o_batch_fdr"] = bh_fdr(df.loc[m, "B3s_minus_B3o_batch_p"])
    df.to_csv(OUT_DIR / "bulk_gse259353_full.csv", index=False)
    # Summary: what fraction of ECM/fibroblast genes are negative in B2-B3o and B3s-B3o?
    sub = df[(df["scale"] == "deposited_norm") & (df["group"].isin(["pilot_core", "ecm_fibroblast"]))]
    print(f"  Pilot+ECM genes in GSE259353 (n={len(sub)}): B2-B3o_batch<0 = {(sub['B2_minus_B3o_batch']<0).sum()}/{len(sub)}, B3s-B3o_batch<0 = {(sub['B3s_minus_B3o_batch']<0).sum()}/{len(sub)}", flush=True)
    return df


def analyze_gse192786(ens2sym: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=== 3. GSE192786 (40 pure-mesenchymal/cultured-fibroblast-profile samples) ===", flush=True)
    meta = parse_geo_meta(RAW_FIB / "gse192786/GSE192786_series_matrix.txt.gz")
    meta["donor"] = meta["title"].str.extract(r"(ICH\d+)")
    meta["site"] = meta["title"].str.extract(r"ICH\d+([IC])")
    meta["suffix"] = meta["title"].str.extract(r"ICH\d+[IC]([MS])")
    meta = meta.set_index("title")

    raw = pd.read_csv(RAW_FIB / "gse192786/GSE192786_raw_counts.tsv.gz", sep="\t")
    norm = pd.read_csv(RAW_FIB / "gse192786/GSE192786_normalized_counts.tsv.gz", sep="\t")
    scols = [c for c in raw.columns if c.startswith("ICH")]
    libs = raw[scols].sum(axis=0)
    raw["Gene"] = raw["Geneid"].str.split(".").str[0].map(ens2sym)
    raw_sym = raw[raw["Gene"].notna()].groupby("Gene")[scols].sum()
    logcpm = np.log2(1.0 + raw_sym.div(libs, axis=1) * 1e6)
    norm["Gene"] = norm["Geneid"].str.split(".").str[0].map(ens2sym)
    lognorm = np.log2(1.0 + norm[norm["Gene"].notna()].groupby("Gene")[scols].mean().clip(lower=0))

    meta = meta.loc[scols].copy()
    is_fib = (meta["disease state"] == "fibrotic").astype(float).to_numpy()
    is_S = (meta["suffix"] == "S").astype(float).to_numpy()
    pairs = sorted(meta[meta.duplicated("donor", keep=False)]["donor"].unique())
    assert len(pairs) == 6

    # Reproducible PCA on top 2,000 most variable genes (raw log2(1+CPM))
    var_genes = logcpm.var(axis=1).sort_values(ascending=False).head(2000).index
    Xpca = logcpm.loc[var_genes].T.to_numpy()
    Xpca = Xpca - Xpca.mean(axis=0)
    Upca, Spca, _ = np.linalg.svd(Xpca, full_matrices=False)
    ve = (Spca**2) / (Spca**2).sum()
    pc1 = Upca[:, 0] * Spca[0]
    if np.mean(pc1[is_S == 1]) < np.mean(pc1[is_S == 0]):
        pc1 = -pc1
    s_minus_m = (logcpm[meta.index[is_S == 1]].mean(axis=1) - logcpm[meta.index[is_S == 0]].mean(axis=1)).sort_values(ascending=False)
    pca_summary = {
        "n_samples": int(len(scols)),
        "pc1_var_explained": round(float(ve[0]), 4),
        "pc2_var_explained": round(float(ve[1]), 4),
        "pc1_mean_M": round(float(pc1[is_S == 0].mean()), 3),
        "pc1_mean_S": round(float(pc1[is_S == 1].mean()), 3),
        "pc1_mean_fibrotic": round(float(pc1[is_fib == 1].mean()), 3),
        "pc1_mean_notfibrotic": round(float(pc1[is_fib == 0].mean()), 3),
        "top_15_S_up": {k: round(float(v), 3) for k, v in s_minus_m.head(15).items()},
        "top_15_M_up": {k: round(float(v), 3) for k, v in s_minus_m.tail(15).items()},
    }
    (OUT_DIR / "gse192786_pca_summary.json").write_text(json.dumps(pca_summary, indent=2))

    rows = []
    for g in PANEL:
        if g not in logcpm.index:
            continue
        y = logcpm.loc[g].to_numpy(dtype=float)
        yn = lognorm.loc[g].to_numpy(dtype=float) if g in lognorm.index else np.full(len(scols), np.nan)
        bu, _, pu = ols_coef_p(np.column_stack([np.ones(len(scols)), is_fib]), y, 1)
        ba, _, pa = ols_coef_p(np.column_stack([np.ones(len(scols)), is_fib, is_S]), y, 1)
        bs, _, ps = ols_coef_p(np.column_stack([np.ones(len(scols)), is_fib, is_S]), y, 2)
        bn, _, pn = ols_coef_p(np.column_stack([np.ones(len(scols)), is_fib]), yn, 1)
        dp = np.array([logcpm.loc[g, f"{p}IS"] - logcpm.loc[g, f"{p}IM"] for p in pairs])
        med_cpm = float((2**logcpm.loc[g] - 1).median())
        rows.append({
            "cohort": "GSE192786", "gene": g, "group": G2GRP[g],
            "median_cpm_all": med_cpm,
            "fib_minus_nf_log2cpm": bu, "fib_minus_nf_p": pu,
            "fib_minus_nf_adj_SM": ba, "fib_minus_nf_adj_SM_p": pa,
            "S_minus_M_adj_fib": bs, "S_minus_M_adj_fib_p": ps,
            "fib_minus_nf_deseq2_norm": bn, "fib_minus_nf_deseq2_p": pn,
            "paired6_S_minus_M_mean": float(dp.mean()),
            "paired6_S_minus_M_inc": int((dp > 0).sum()),
        })
    df = pd.DataFrame(rows)
    df["fib_minus_nf_fdr"] = bh_fdr(df["fib_minus_nf_p"])
    df["S_minus_M_fdr"] = bh_fdr(df["S_minus_M_adj_fib_p"])
    df.to_csv(OUT_DIR / "bulk_gse192786_audit.csv", index=False)
    print(f"  Saved {len(df)} genes; paired6={pairs}", flush=True)
    return df, logcpm


def analyze_gse99816(ens2sym: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=== 4. GSE99816 (21 cultured ileal fibroblasts -> collapsed to patient x stage) ===", flush=True)
    meta = parse_geo_meta(RAW_FIB / "gse99816/GSE99816_series_matrix.txt.gz")
    meta["patient"] = meta["title"].str.extract(r"patient\s+(\d+)")
    g99 = pd.read_csv(RAW_FIB / "gse99816/GSE99816_Normalized_Fibroblast_Expression_Data.csv.gz", index_col=0)
    g99.columns = meta["title"].values
    g99_clip = g99.clip(lower=0)
    g99_libs = g99_clip.sum(axis=0).replace(0, np.nan)
    g99_l = np.log2(1.0 + g99_clip.div(g99_libs, axis=1) * 1e6)
    g99_l.index = g99_l.index.str.split(".").str[0].map(ens2sym)
    g99_l = g99_l[g99_l.index.notna()].groupby(level=0).mean()

    meta["key"] = meta["patient"] + "|" + meta["disease stage"]
    tdf = g99_l.T.copy()
    tdf["patient"] = meta["patient"].values
    tdf["stage"] = meta["disease stage"].values
    pat = tdf.groupby(["patient", "stage"]).mean().reset_index()

    rows = []
    stages = {
        "sten_vs_noncd": ("stenotic", "Non_Crohn’s disease"),
        "sten_vs_ninf": ("stenotic", "non-inflamed"),
        "sten_vs_inf": ("stenotic", "inflamed"),
        "inf_vs_ninf": ("inflamed", "non-inflamed"),
    }
    for g in PANEL:
        if g not in pat.columns:
            continue
        r = {"cohort": "GSE99816_collapsed", "gene": g, "group": G2GRP[g]}
        for lbl, (s1, s2) in stages.items():
            a = pat[pat["stage"] == s1][g].to_numpy()
            b = pat[pat["stage"] == s2][g].to_numpy()
            r[f"{lbl}_diff"] = float(a.mean() - b.mean())
            r[f"{lbl}_p"] = float(mannwhitneyu(a, b).pvalue)
        r["median_log2_all"] = float(pat[g].median())
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "bulk_gse99816_fibroblasts.csv", index=False)
    print(f"  Saved {len(df)} genes; unique patient x stage counts={pat['stage'].value_counts().to_dict()}", flush=True)
    return df, g99_l


def analyze_gse66207() -> pd.DataFrame:
    print("=== 5. GSE66207 (33 non-inflamed colon B1/B2/B3/Ctrl) ===", flush=True)
    meta = parse_geo_meta(RAW_FIB / "gse66207/GSE66207_series_matrix.txt.gz")
    meta["sid"] = meta["title"].str.extract(r"RNA-Seq,\s*(\d+)")
    raw = pd.read_csv(RAW_FIB / "gse66207/GSE66207_ReadCounts_AllCD_AllControl_GEO.txt.gz", sep="\t", index_col=0)
    libs = raw.sum(axis=0)
    logcpm = np.log2(1.0 + raw.div(libs, axis=1) * 1e6)
    b2 = meta[meta["disease_stage"] == "B2/stricturing"]["sid"].tolist()
    b1 = meta[meta["disease_stage"].str.startswith("B1")]["sid"].tolist()
    b3 = meta[meta["disease_stage"].str.startswith("B3")]["sid"].tolist()
    ctrl = meta[meta["disease_stage"] == "NA"]["sid"].tolist()
    rows = []
    for g in PANEL:
        if g not in logcpm.index:
            continue
        r = {"cohort": "GSE66207_noninfl_colon", "gene": g, "group": G2GRP[g]}
        for lbl, grp_ids in [("B2_vs_B1", b1), ("B2_vs_B3", b3), ("B2_vs_Ctrl", ctrl)]:
            a = logcpm.loc[g, b2].to_numpy()
            b = logcpm.loc[g, grp_ids].to_numpy()
            r[f"{lbl}_diff"] = float(a.mean() - b.mean())
            r[f"{lbl}_p"] = float(mannwhitneyu(a, b).pvalue)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "bulk_gse66207_noninflamed_behavior.csv", index=False)
    print(f"  Saved {len(df)} genes (B2={len(b2)}, B1={len(b1)}, B3={len(b3)}, Ctrl={len(ctrl)})", flush=True)
    return df


def analyze_msccr(ens2sym: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=== 6. MSCCR GSE193677 (2,490 biopsies, histologic Nancy ulceration control) ===", flush=True)
    meta = parse_geo_meta(RAW_W5 / "GSE193677_series_matrix.txt.gz")
    meta["donor"] = meta["title"].str.extract(r"(MSCCR_reGRID_\d+)")
    meta["sample_key"] = meta["title"].str.split(",").str[0].str.strip()
    meta["nancy_num"] = pd.to_numeric(meta["nancyindex"], errors="coerce")
    sev_map = {"Inactive": 0.0, "Mild": 1.0, "Moderate": 2.0, "Severe": 3.0}
    meta["endo_sev"] = meta["ibd_endoseverity_4levels"].map(sev_map)
    meta = meta.set_index("sample_key")

    panel_set = set(PANEL)
    libs = None
    sample_names = None
    gene_rows = {}
    with gzip.open(RAW_W5 / "GSE193677_MSCCR_Biopsy_counts.txt.gz", "rt") as f:
        hdr = f.readline().rstrip("\n").split(" ")
        sample_names = [x.strip('"') for x in hdr]
        libs = np.zeros(len(sample_names), dtype=np.float64)
        for line in f:
            sp = line.find(" ")
            ens = line[:sp].strip('"').split(".")[0]
            vals = np.fromstring(line[sp + 1:], sep=" ", dtype=np.float64)
            libs += vals
            sym = ens2sym.get(ens)
            if sym in panel_set:
                if sym in gene_rows:
                    gene_rows[sym] += vals
                else:
                    gene_rows[sym] = vals
    print(f"  Streamed MSCCR: {len(sample_names)} samples, {len(gene_rows)}/{len(PANEL)} panel genes", flush=True)
    mat_raw = pd.DataFrame.from_dict(gene_rows, orient="index", columns=sample_names)
    logcpm = np.log2(1.0 + mat_raw.div(libs, axis=1) * 1e6)
    meta = meta.loc[sample_names].copy()

    # Save compact MSCCR panel cache for fast deterministic LODO sensitivity & clean-room replay
    np.savez_compressed(
        CACHE_DIR / "msccr_panel.npz",
        genes=np.array(logcpm.index.tolist(), dtype=str),
        samples=np.array(sample_names, dtype=str),
        logcpm=logcpm.to_numpy(dtype=np.float32),
    )
    meta[["donor", "ibd_disease", "diseasetypere", "regionre", "nancy_num", "endo_sev"]].reset_index().to_parquet(
        CACHE_DIR / "msccr_meta.parquet", index=False
    )

    # Compute pre-specified inflammation & epithelial composites separately inside Ileum and Colon
    is_ileum = meta["regionre"] == "Ileum"
    is_colon = ~is_ileum
    is_rectum = meta["regionre"] == "Rectum"
    is_recsig = meta["regionre"].isin(["Rectum", "Sigmoid"])

    def contrast_block(name, mask_a, mask_b, adj_within_mask=None):
        idx_a = meta.index[mask_a]
        idx_b = meta.index[mask_b]
        sub_idx = idx_a.union(idx_b)
        y_grp = np.array([1.0 if s in idx_a else 0.0 for s in sub_idx])
        infl = composite_score(logcpm[sub_idx], INFL_GENES).to_numpy()
        epi = composite_score(logcpm[sub_idx], EPI_GENES).to_numpy()
        out = []
        for g in logcpm.index:
            a = logcpm.loc[g, idx_a].to_numpy()
            b = logcpm.loc[g, idx_b].to_numpy()
            yv = logcpm.loc[g, sub_idx].to_numpy()
            ba, _, pa = ols_coef_p(np.column_stack([np.ones(len(sub_idx)), y_grp, infl]), yv, 1)
            be, _, pe = ols_coef_p(np.column_stack([np.ones(len(sub_idx)), y_grp, epi]), yv, 1)
            out.append({
                "cohort": "MSCCR_GSE193677", "contrast": name, "gene": g, "group": G2GRP[g],
                "n_a": len(idx_a), "n_b": len(idx_b),
                "mean_diff_unadj": float(a.mean() - b.mean()),
                "unadj_p": float(mannwhitneyu(a, b).pvalue),
                "adj_infl_beta": ba, "adj_infl_p": pa,
                "adj_epi_beta": be, "adj_epi_p": pe,
                "mean_cpm_a": float((2**a - 1).mean()),
                "mean_cpm_b": float((2**b - 1).mean()),
            })
        d = pd.DataFrame(out)
        d["unadj_fdr"] = bh_fdr(d["unadj_p"])
        d["adj_infl_fdr"] = bh_fdr(d["adj_infl_p"])
        return d

    blocks = [
        contrast_block("CD_Ileum_I_vs_NonI", is_ileum & (meta["diseasetypere"] == "CD.I"), is_ileum & (meta["diseasetypere"] == "CD.NonI")),
        contrast_block("CD_Ileum_I_vs_Ctrl", is_ileum & (meta["diseasetypere"] == "CD.I"), is_ileum & (meta["diseasetypere"] == "Control.NonI")),
        contrast_block("CD_Colon_I_vs_NonI", is_colon & (meta["diseasetypere"] == "CD.I"), is_colon & (meta["diseasetypere"] == "CD.NonI")),
        contrast_block("UC_Colon_I_vs_NonI", is_colon & (meta["diseasetypere"] == "UC.I"), is_colon & (meta["diseasetypere"] == "UC.NonI")),
        contrast_block("CD_Nancy4_ulcer_vs_Nancy0", (meta["ibd_disease"] == "CD") & (meta["nancy_num"] == 4), (meta["ibd_disease"] == "CD") & (meta["nancy_num"] == 0)),
        contrast_block("UC_Nancy4_ulcer_vs_Nancy0", (meta["ibd_disease"] == "UC") & (meta["nancy_num"] == 4), (meta["ibd_disease"] == "UC") & (meta["nancy_num"] == 0)),
        contrast_block("CD_Ileum_Nancy4_vs_Nancy0", is_ileum & (meta["ibd_disease"] == "CD") & (meta["nancy_num"] == 4), is_ileum & (meta["ibd_disease"] == "CD") & (meta["nancy_num"] == 0)),
        contrast_block("CD_Colon_Nancy4_vs_Nancy0", is_colon & (meta["ibd_disease"] == "CD") & (meta["nancy_num"] == 4), is_colon & (meta["ibd_disease"] == "CD") & (meta["nancy_num"] == 0)),
        contrast_block("UC_Colon_Nancy4_vs_Nancy0", is_colon & (meta["ibd_disease"] == "UC") & (meta["nancy_num"] == 4), is_colon & (meta["ibd_disease"] == "UC") & (meta["nancy_num"] == 0)),
        contrast_block("UC_RectumSigmoid_Nancy4_vs_Nancy0", is_recsig & (meta["ibd_disease"] == "UC") & (meta["nancy_num"] == 4), is_recsig & (meta["ibd_disease"] == "UC") & (meta["nancy_num"] == 0)),
        contrast_block("UC_Rectum_Nancy4_vs_Nancy0", is_rectum & (meta["ibd_disease"] == "UC") & (meta["nancy_num"] == 4), is_rectum & (meta["ibd_disease"] == "UC") & (meta["nancy_num"] == 0)),
        contrast_block("CD_Ileum_EndoSevere_vs_Inactive", is_ileum & (meta["ibd_disease"] == "CD") & (meta["endo_sev"] == 3), is_ileum & (meta["ibd_disease"] == "CD") & (meta["endo_sev"] == 0)),
        contrast_block("UC_Colon_EndoSevere_vs_Inactive", is_colon & (meta["ibd_disease"] == "UC") & (meta["endo_sev"] == 3), is_colon & (meta["ibd_disease"] == "UC") & (meta["endo_sev"] == 0)),
    ]

    # Donor-weighted Nancy-4 vs Nancy-0 contrasts (collapsing BOTH arms to 1 mean per donor;
    # exclude_overlap_from_b=True removes case donors from the Nancy-0 control arm to prevent donor leakage!)
    def donor_mean_block(name, mask_a, mask_b, exclude_overlap_from_b: bool = False):
        df_a = meta[mask_a]
        df_b = meta[mask_b]
        dons_a = sorted(df_a["donor"].dropna().unique())
        if exclude_overlap_from_b:
            dons_b = sorted(set(df_b["donor"].dropna().unique()) - set(dons_a))
        else:
            dons_b = sorted(df_b["donor"].dropna().unique())
        mat_a = pd.DataFrame({d: logcpm[df_a.index[df_a["donor"] == d]].mean(axis=1) for d in dons_a})
        mat_b = pd.DataFrame({d: logcpm[df_b.index[df_b["donor"] == d]].mean(axis=1) for d in dons_b})
        drows = []
        for g in logcpm.index:
            a = mat_a.loc[g].to_numpy(dtype=float)
            b = mat_b.loc[g].to_numpy(dtype=float)
            drows.append({
                "cohort": "MSCCR_GSE193677", "contrast": name,
                "gene": g, "group": G2GRP[g], "n_a": len(dons_a), "n_b": len(dons_b),
                "mean_diff_unadj": float(a.mean() - b.mean()), "unadj_p": float(mannwhitneyu(a, b).pvalue),
                "adj_infl_beta": np.nan, "adj_infl_p": np.nan, "adj_epi_beta": np.nan, "adj_epi_p": np.nan,
                "mean_cpm_a": float((2**a - 1).mean()), "mean_cpm_b": float((2**b - 1).mean()),
            })
        dd = pd.DataFrame(drows)
        dd["unadj_fdr"] = bh_fdr(dd["unadj_p"])
        dd["adj_infl_fdr"] = np.nan
        return dd

    for cname, mask_reg, dx_lbl, excl in [
        ("UC_Nancy4_ulcer_vs_Nancy0_DonorMean", pd.Series(True, index=meta.index), "UC", False),
        ("UC_Nancy4_ulcer_vs_Nancy0_DonorDisjoint", pd.Series(True, index=meta.index), "UC", True),
        ("UC_Colon_Nancy4_vs_Nancy0_DonorMean", is_colon, "UC", False),
        ("UC_Colon_Nancy4_vs_Nancy0_DonorDisjoint", is_colon, "UC", True),
        ("UC_RectumSigmoid_Nancy4_vs_Nancy0_DonorMean", is_recsig, "UC", False),
        ("UC_RectumSigmoid_Nancy4_vs_Nancy0_DonorDisjoint", is_recsig, "UC", True),
        ("UC_Rectum_Nancy4_vs_Nancy0_DonorMean", is_rectum, "UC", False),
        ("UC_Rectum_Nancy4_vs_Nancy0_DonorDisjoint", is_rectum, "UC", True),
        ("CD_Nancy4_ulcer_vs_Nancy0_DonorMean", pd.Series(True, index=meta.index), "CD", False),
        ("CD_Ileum_Nancy4_vs_Nancy0_DonorMean", is_ileum, "CD", False),
        ("CD_Ileum_Nancy4_vs_Nancy0_DonorDisjoint", is_ileum, "CD", True),
        ("CD_Colon_Nancy4_vs_Nancy0_DonorMean", is_colon, "CD", False),
        ("CD_Colon_Nancy4_vs_Nancy0_DonorDisjoint", is_colon, "CD", True),
        ("CD_Rectum_Nancy4_vs_Nancy0_DonorMean", is_rectum, "CD", False),
    ]:
        blocks.append(donor_mean_block(
            cname,
            mask_reg & (meta["ibd_disease"] == dx_lbl) & (meta["nancy_num"] == 4),
            mask_reg & (meta["ibd_disease"] == dx_lbl) & (meta["nancy_num"] == 0),
            exclude_overlap_from_b=excl,
        ))

    # Exact region-stratified UC Nancy 4 vs 0 (donor-weighted within each region!):
    # 6/8 * (Rectum N4 - Rectum N0_donor) + 2/8 * (Sigmoid N4 - Sigmoid N0_donor)
    is_sig = meta["regionre"] == "Sigmoid"
    r_n4_df = meta[is_rectum & (meta["ibd_disease"] == "UC") & (meta["nancy_num"] == 4)]
    r_n0_df = meta[is_rectum & (meta["ibd_disease"] == "UC") & (meta["nancy_num"] == 0)]
    s_n4_df = meta[is_sig & (meta["ibd_disease"] == "UC") & (meta["nancy_num"] == 4)]
    s_n0_df = meta[is_sig & (meta["ibd_disease"] == "UC") & (meta["nancy_num"] == 0)]
    def _dmat(df_sub):
        ds = sorted(df_sub["donor"].dropna().unique())
        return pd.DataFrame({d: logcpm[df_sub.index[df_sub["donor"] == d]].mean(axis=1) for d in ds})
    mr4, mr0, ms4, ms0 = _dmat(r_n4_df), _dmat(r_n0_df), _dmat(s_n4_df), _dmat(s_n0_df)
    w_r = mr4.shape[1] / (mr4.shape[1] + ms4.shape[1])
    w_s = ms4.shape[1] / (mr4.shape[1] + ms4.shape[1])
    n_b_strat = len(set(r_n0_df["donor"].dropna()) | set(s_n0_df["donor"].dropna()))
    strat_rows = []
    for g in logcpm.index:
        dr = float(mr4.loc[g].mean() - mr0.loc[g].mean())
        ds = float(ms4.loc[g].mean() - ms0.loc[g].mean())
        strat_rows.append({
            "cohort": "MSCCR_GSE193677", "contrast": "UC_RegionStratified_Nancy4_vs_Nancy0",
            "gene": g, "group": G2GRP[g], "n_a": mr4.shape[1] + ms4.shape[1], "n_b": n_b_strat,
            "mean_diff_unadj": float(w_r * dr + w_s * ds), "unadj_p": np.nan,
            "adj_infl_beta": np.nan, "adj_infl_p": np.nan, "adj_epi_beta": np.nan, "adj_epi_p": np.nan,
            "mean_cpm_a": np.nan, "mean_cpm_b": np.nan, "unadj_fdr": np.nan, "adj_infl_fdr": np.nan,
        })
    blocks.append(pd.DataFrame(strat_rows))

    # Also paired within-donor CD.I vs CD.NonI (colon/rectum; average multiple biopsies per donor x status!)
    co_cd_i = meta[is_colon & (meta["diseasetypere"] == "CD.I")]
    co_cd_n = meta[is_colon & (meta["diseasetypere"] == "CD.NonI")]
    common_d = sorted(set(co_cd_i["donor"]) & set(co_cd_n["donor"]))
    p_rows = []
    if len(common_d) >= 5:
        d_mat_a = pd.DataFrame({d: logcpm[co_cd_i.index[co_cd_i["donor"] == d]].mean(axis=1) for d in common_d})
        d_mat_b = pd.DataFrame({d: logcpm[co_cd_n.index[co_cd_n["donor"] == d]].mean(axis=1) for d in common_d})
        diffs_co = d_mat_a - d_mat_b
        # Standardize INFL_GENES strictly within colon CD samples
        co_cd_idx = co_cd_i.index.union(co_cd_n.index)
        d_infl = composite_score(logcpm[co_cd_idx], INFL_GENES)
        di_vec = np.array([
            d_infl[co_cd_i.index[co_cd_i["donor"] == d]].mean() - d_infl[co_cd_n.index[co_cd_n["donor"] == d]].mean()
            for d in common_d
        ])
        for g in logcpm.index:
            dv = diffs_co.loc[g].to_numpy()
            bi, _, pi = ols_coef_p(np.column_stack([np.ones(len(dv)), di_vec]), dv, 0)
            p_rows.append({
                "cohort": "MSCCR_GSE193677", "contrast": "CD_Colon_Paired_I_vs_NonI", "gene": g, "group": G2GRP[g],
                "n_a": len(common_d), "n_b": len(common_d),
                "mean_diff_unadj": float(dv.mean()), "unadj_p": float(wilcoxon(dv).pvalue) if np.any(dv != 0) else 1.0,
                "adj_infl_beta": bi, "adj_infl_p": pi,
                "adj_epi_beta": np.nan, "adj_epi_p": np.nan,
                "mean_cpm_a": np.nan, "mean_cpm_b": np.nan,
            })
        dp = pd.DataFrame(p_rows)
        dp["unadj_fdr"] = bh_fdr(dp["unadj_p"])
        dp["adj_infl_fdr"] = bh_fdr(dp["adj_infl_p"])
        blocks.append(dp)
    res = pd.concat(blocks, ignore_index=True)
    res.to_csv(OUT_DIR / "controls_msccr_gse193677.csv", index=False)
    print(f"  Saved {len(res)} rows across {len(blocks)} MSCCR contrasts (paired colon CD donors={len(common_d)})", flush=True)
    return res, logcpm


def analyze_other_controls() -> pd.DataFrame:
    print("=== 7. Cached Controls: TAURUS, GSE234736, GSE112366, GSE207022, E-MTAB-7914, GSE16879 ===", flush=True)
    out = []

    # 7a. TAURUS (216 scRNA pseudobulks)
    tau_m = pd.read_csv(PROC_W5 / "taurus_all216_meta.csv")
    tau_x = pd.read_pickle(PROC_W5 / "taurus_all216_qc_log2cpm.pkl")  # genes x sample_id (or sample_id x genes)
    if tau_x.shape[0] == len(tau_m):
        tau_x = tau_x.T
    tau_m = tau_m.set_index("sample_id").loc[tau_x.columns]
    tau_x.index = tau_x.index.astype(str).str.upper()

    for cname, mask_a, mask_b in [
        ("TAURUS_CD_Inf_vs_NonInf", (tau_m["Disease"] == "CD") & (tau_m["Inflammation"] == "Inflamed"), (tau_m["Disease"] == "CD") & (tau_m["Inflammation"] == "Non_Inflamed")),
        ("TAURUS_UC_Inf_vs_NonInf", (tau_m["Disease"] == "UC") & (tau_m["Inflammation"] == "Inflamed"), (tau_m["Disease"] == "UC") & (tau_m["Inflammation"] == "Non_Inflamed")),
        ("TAURUS_CD_Inf_vs_Healthy", (tau_m["Disease"] == "CD") & (tau_m["Inflammation"] == "Inflamed"), (tau_m["Disease"] == "Healthy")),
        ("TAURUS_CD_Pre_Inf_R_vs_NR", (tau_m["Disease"] == "CD") & (tau_m["Treatment"] == "Pre") & (tau_m["Inflammation"] == "Inflamed") & (tau_m["Remission_status"] == "Remission"),
                                      (tau_m["Disease"] == "CD") & (tau_m["Treatment"] == "Pre") & (tau_m["Inflammation"] == "Inflamed") & (tau_m["Remission_status"] == "Non_Remission")),
    ]:
        ia, ib = tau_m.index[mask_a], tau_m.index[mask_b]
        if len(ia) < 2 or len(ib) < 2:
            continue
        sub = ia.union(ib)
        y_grp = np.array([1.0 if s in ia else 0.0 for s in sub])
        infl = composite_score(tau_x[sub], INFL_GENES).to_numpy()
        for g in PANEL:
            if g not in tau_x.index:
                continue
            a, b = tau_x.loc[g, ia].to_numpy(), tau_x.loc[g, ib].to_numpy()
            yv = tau_x.loc[g, sub].to_numpy()
            ba, _, pa = ols_coef_p(np.column_stack([np.ones(len(sub)), y_grp, infl]), yv, 1)
            out.append({
                "cohort": "TAURUS", "contrast": cname, "gene": g, "group": G2GRP[g],
                "n_a": len(ia), "n_b": len(ib),
                "effect_unadj": float(a.mean() - b.mean()), "unadj_p": float(mannwhitneyu(a, b).pvalue),
                "adj_infl_beta": ba, "adj_infl_p": pa, "metric": "mean_diff_log2cpm",
            })

    # TAURUS Spearman vs Inflammation_score in CD
    cd_s = tau_m.index[(tau_m["Disease"] == "CD") & tau_m["Inflammation_score"].notna()]
    isc = tau_m.loc[cd_s, "Inflammation_score"].to_numpy(dtype=float)
    for g in PANEL:
        if g not in tau_x.index:
            continue
        r, p = spearmanr(tau_x.loc[g, cd_s].to_numpy(), isc)
        out.append({
            "cohort": "TAURUS", "contrast": "TAURUS_CD_rho_InflScore", "gene": g, "group": G2GRP[g],
            "n_a": len(cd_s), "n_b": 0, "effect_unadj": float(r), "unadj_p": float(p),
            "adj_infl_beta": np.nan, "adj_infl_p": np.nan, "metric": "spearman_rho",
        })

    # 7b. UNITI-2 GSE112366 (Ileum) & GSE207022 (Rectum) & E-MTAB-7914 (KU Leuven CD) vs frozen MSCCR severity weights
    w_msccr = load_msccr_ridge_weights()
    for gse, tissue, pkl_path in [
        ("GSE112366", "Ileum", None),
        ("GSE207022", "Colon", None),
        ("E-MTAB-7914", "Ileum", PROC_W5 / "emtab7914_cd_log2cpm.pkl"),
    ]:
        if pkl_path is None:
            m_g, x_raw = parse_series_matrix(str(RAW_W5 / f"{gse}_series_matrix.txt.gz"))
            gpl = "GPL13158" if gse in ("GSE112366", "GSE207022") else "GPL570"
            p2s = load_gpl_mapping(gpl)
            gmat = collapse_probes_to_genes(x_raw, p2s, method="max_iqr")
            gmat.index = gmat.index.astype(str).str.upper()
            # Filter to baseline Wk0 if present
            if "time_point" in m_g.columns:
                wk0 = m_g["geo_accession"][m_g["time_point"].str.contains("0|WK0|baseline|pre", case=False, na=False)].tolist()
                if len(wk0) >= 20:
                    gmat = gmat[gmat.columns.intersection(wk0)]
        else:
            gmat = pd.read_pickle(pkl_path)
            if gmat.shape[0] < 500:
                gmat = gmat.T
            gmat.index = gmat.index.astype(str).str.upper()
        sev = score_msccr_ridge(gmat, w_msccr[tissue])
        for g in PANEL:
            if g not in gmat.index:
                continue
            r, p = spearmanr(gmat.loc[g, sev.index].to_numpy(), sev.to_numpy())
            out.append({
                "cohort": gse, "contrast": f"{gse}_rho_MSCCR_severity", "gene": g, "group": G2GRP[g],
                "n_a": len(sev), "n_b": 0, "effect_unadj": float(r), "unadj_p": float(p),
                "adj_infl_beta": np.nan, "adj_infl_p": np.nan, "metric": "spearman_rho",
            })

    # Note: GSE234736 and GSE16879 (with proper linear->log2 transform) are computed in analyze_controls_extra.py.
    df = pd.DataFrame(out)
    df.to_csv(OUT_DIR / "controls_cached_cohorts.csv", index=False)
    print(f"  Saved {len(df)} rows across cached controls: {df['contrast'].value_counts().to_dict()}", flush=True)
    return df


def save_lineage_purity(lc_12788, lc_192786, lc_99816, lc_msccr):
    """Compare lineage markers across GSE192786 vs GSE99816 (known cultured fibroblasts) vs E-MTAB-12788 vs MSCCR."""
    markers = ["FN1", "COL1A1", "COL6A1", "SERPINE1", "VIM", "DCN", "PDGFRA", "FAP", "CTHRC1", "GLIS3", "TWIST1", "POSTN", "IL11",
               "EPCAM", "KRT8", "MUC2", "VIL1", "PTPRC", "CD3E", "CD19", "CD68", "S100A8", "PECAM1", "MYH11", "DES"]
    rows = []
    for name, mat, is_log2_plus1 in [
        ("E-MTAB-12788_Normal", lc_12788[[f"P{i}_Normal" for i in range(1, 9)]], True),
        ("E-MTAB-12788_Stenose", lc_12788[[f"P{i}_Stenose" for i in range(1, 9)]], True),
        ("GSE192786_all40", lc_192786, True),
        ("GSE99816_cultured_fibro", lc_99816, True),
        ("MSCCR_all2490_biopsy", lc_msccr, True),
    ]:
        for g in markers:
            if g not in mat.index:
                continue
            vals = (2**mat.loc[g].to_numpy() - 1) if is_log2_plus1 else mat.loc[g].to_numpy()
            rows.append({
                "cohort": name, "gene": g,
                "median_cpm_or_norm": float(np.median(vals)),
                "iqr_low": float(np.quantile(vals, 0.25)),
                "iqr_high": float(np.quantile(vals, 0.75)),
            })
    pd.DataFrame(rows).to_csv(OUT_DIR / "lineage_purity_comparison.csv", index=False)


def main():
    ens2sym = build_ens2sym()
    e12, lc_12788 = analyze_emtab12788(ens2sym)
    g25 = analyze_gse259353()
    g19, lc_192786 = analyze_gse192786(ens2sym)
    g99, lc_99816 = analyze_gse99816(ens2sym)
    g66 = analyze_gse66207()
    msccr, lc_msccr = analyze_msccr(ens2sym)
    oth = analyze_other_controls()
    save_lineage_purity(lc_12788, lc_192786, lc_99816, lc_msccr)
    print("DONE analyze_bulk_and_controls.py", flush=True)


if __name__ == "__main__":
    main()
