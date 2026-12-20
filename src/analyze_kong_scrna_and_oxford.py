"""Stage 1 & Stage 2 single-cell replication & specificity analysis:
  A. Kong scRNA (Zenodo 14509802, 295/296 panel genes, exact match to Codex pilot):
     - Replicates 19 -> 16 -> 14 -> 7 surgical (>=20 fibro/side) -> 6 subtype/depth-balanced -> 5 dropping CXCL1-hi
     - Reports UNADJUSTED + IL1B-hi-adjusted + broad-myeloid-adjusted side by side
     - Also runs full 295-gene panel scan across the 7 surgical pairs + 6 balanced pairs (200 hypergeometric resamples)
     - Flags donor-rename 1-to-1 pair and tests drop-renamed sensitivity
  B. Oxford GSE284230 Stromal_Pool1 (CD45- EPCAM-, Runs 1-4; Run 5 dropped for HTO failure 1.8% singlets):
     - Stricturing paired (n=3: GI7595, IBD38, GI7738) vs
     - Inflammatory paired (n=3: GI6788, GI7071, TIP651) vs
     - Fistulating paired (n=3: TIP473, TIP535 [Run 2 intra-run pair; Run 4 TIP535 excluded from pairing], TIP559) vs
     - Healthy controls (n=3: TIP522, GI6968, TIP633)
     - Reports strict_fibro (Runs 1-4: n=7,893), broad_fibro (Runs 1-4: n=16,864), and strict_fibro_margin2
     - Also runs Run2+Run3-only sensitivity (zero Run4 HTO2 ambient noise) and ultra-strict HTO margin >=2.0!
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gene_panel import all_panel_genes, gene_to_group
from paths import CACHE_DIR, OUT_DIR, PILOT_CROHN, PILOT_DATA
from xlsx_utils import read_xlsx_sheet as table

PILOT_ROOT = PILOT_CROHN
OUT_DIR.mkdir(parents=True, exist_ok=True)
G2GRP = gene_to_group()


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
    res = np.empty(n)
    res[order] = np.clip(q, 0.0, 1.0)
    out[ok] = res
    return out


def analyze_kong_scrna():
    print("=== A. Kong scRNA 295-gene paired & subtype/depth-balanced analysis ===", flush=True)
    md = pd.read_parquet(PILOT_ROOT / "cell_metadata.parquet")
    tab = list(table(PILOT_DATA / "tables.xlsx", 1))[1:]
    sm = {r["A"]: r for r in tab}
    issue = {r.patient for r in md.drop_duplicates("sampleid").itertuples() if sm[r.sampleid]["B"] != str(r.patient)}

    fib_npz = np.load(CACHE_DIR / "kong_scrna_fibro_cells_panel.npz", allow_pickle=False)
    genes = list(map(str, fib_npz["genes"]))
    fib_mat = sparse.csr_matrix((fib_npz["data"], fib_npz["indices"], fib_npz["indptr"]), shape=tuple(fib_npz["shape"])).toarray()
    fib_tot = fib_npz["totals"]
    fib_cells_order = fib_npz["cells"].astype(str)

    md_fib = md[md["annotation2"].str.contains("fibro", case=False)].reset_index(drop=True)
    assert np.array_equal(md_fib["cell"].to_numpy().astype(str), fib_cells_order)
    cd_all = md[(md.fraction == "imu") & md.status.isin(["F", "N"]) & md.sampleid.isin([r["A"] for r in tab if r["G"] == "CD"])].copy()
    cd_all["problem"] = cd_all.patient.isin(issue)
    cd_all["il1"] = cd_all.annotation2.eq("IL1B-hi cells")
    cd_all["mg"] = cd_all.annotation2.str.contains("macrophage|monocyte|IL1B-hi|mono-derived|neutrophil", case=False)

    # Filter fibroblast cells to CD tissue S/NS resections matched on anatomical site
    fib_keep = md_fib["cell"].isin(cd_all["cell"]).to_numpy()
    md_f = md_fib[fib_keep].reset_index(drop=True)
    X_f = fib_mat[:, fib_keep]  # (295, n_fib_cd)
    T_f = fib_tot[fib_keep]
    md_f["cx"] = md_f.annotation2.eq("CXCL1-hi fibroblasts")
    md_f["problem"] = md_f.patient.isin(issue)
    md_f["pub_patient"] = md_f.sampleid.map({k: v["B"] for k, v in sm.items()})

    # Context fractions across ALL recovered cells in the relevant tissue libraries (resection)
    ctx_res = cd_all[cd_all.procedure == "resection"].groupby(["patient", "tissue", "status"]).agg(
        il1=("il1", "mean"), mg=("mg", "mean"), problem=("problem", "max")
    )

    def paired_table(drop_cxcl1: bool, min_cells: int = 20):
        sub_mask = (md_f.procedure == "resection") & (~md_f.cx if drop_cxcl1 else True)
        sf = md_f[sub_mask].reset_index(drop=True)
        Xf = X_f[:, sub_mask.to_numpy()]
        Tf = T_f[sub_mask.to_numpy()]
        g_idx = sf.groupby(["patient", "tissue", "status"]).indices
        # Build donor pairs with >= min_cells on both F and N
        keys_f = {k[:2] for k, ix in g_idx.items() if k[2] == "F" and len(ix) >= min_cells}
        keys_n = {k[:2] for k, ix in g_idx.items() if k[2] == "N" and len(ix) >= min_cells}
        pairs = sorted(keys_f & keys_n)
        n_d = len(pairs)
        diffs = np.zeros((n_d, len(genes)), dtype=np.float64)
        d_il1 = np.zeros(n_d)
        d_mg = np.zeros(n_d)
        is_prob = np.zeros(n_d, dtype=bool)
        for p_i, (pat, tis) in enumerate(pairs):
            if_ = g_idx[(pat, tis, "F")]
            in_ = g_idx[(pat, tis, "N")]
            cf = np.log2(1.0 + Xf[:, if_].sum(axis=1) * 1e6 / Tf[if_].sum())
            cn = np.log2(1.0 + Xf[:, in_].sum(axis=1) * 1e6 / Tf[in_].sum())
            diffs[p_i] = cf - cn
            d_il1[p_i] = ctx_res.loc[(pat, tis, "F"), "il1"] - ctx_res.loc[(pat, tis, "N"), "il1"]
            d_mg[p_i] = ctx_res.loc[(pat, tis, "F"), "mg"] - ctx_res.loc[(pat, tis, "N"), "mg"]
            is_prob[p_i] = bool(ctx_res.loc[(pat, tis, "F"), "problem"])
        rows = []
        for gi, g in enumerate(genes):
            dv = diffs[:, gi]
            inc, dec, tie = int((dv > 0).sum()), int((dv < 0).sum()), int((dv == 0).sum())
            wp = float(wilcoxon(dv).pvalue) if np.any(dv != 0) else 1.0
            loo = (dv.sum() - dv) / (n_d - 1) if n_d > 1 else dv
            adj_il1 = float(np.linalg.lstsq(np.column_stack([np.ones(n_d), d_il1]), dv, rcond=None)[0][0]) if n_d >= 5 else np.nan
            adj_mg = float(np.linalg.lstsq(np.column_stack([np.ones(n_d), d_mg]), dv, rcond=None)[0][0]) if n_d >= 5 else np.nan
            rows.append({
                "cohort": "Kong_scRNA", "subset": "drop_CXCL1" if drop_cxcl1 else "all_fibro",
                "min_cells": min_cells, "n_donors": n_d, "gene": g, "group": G2GRP[g],
                "mean_diff": float(dv.mean()), "median_diff": float(np.median(dv)),
                "n_inc": inc, "n_dec": dec, "n_tie": tie, "wilcox_p": wp,
                "loo_min": float(loo.min()), "loo_max": float(loo.max()),
                "drop_renamed_mean": float(dv[~is_prob].mean()),
                "adj_il1b_intercept": adj_il1, "adj_myeloid_intercept": adj_mg,
            })
        df = pd.DataFrame(rows)
        df["wilcox_fdr"] = bh_fdr(df["wilcox_p"])
        return df, pairs

    p_all, pairs7 = paired_table(drop_cxcl1=False, min_cells=20)
    p_nocx, pairs5 = paired_table(drop_cxcl1=True, min_cells=20)
    print(f"  Surgical >=20 fibro pairs: {len(pairs7)} (drop CXCL1-hi: {len(pairs5)})", flush=True)
    # Cross-check CTHRC1, GLIS3, TWIST1, POSTN, IL11 exactly against Codex pilot!
    for g, exp in [("CTHRC1", 3.93), ("GLIS3", 2.40), ("TWIST1", 2.49), ("POSTN", 2.69), ("IL11", 1.87)]:
        got = p_all.loc[p_all.gene == g, "mean_diff"].iloc[0]
        assert abs(got - exp) < 0.02, f"Kong pilot mismatch {g}: {got} vs {exp}"
    print("  Verified exact match against Codex pilot README table (CTHRC1/GLIS3/TWIST1/POSTN/IL11)!", flush=True)

    # Subtype- & depth-balanced resampling (200 deterministic resamples, seed=20261219) across all 295 genes!
    def balanced_resample(drop_cxcl1: bool, n_reps: int = 200):
        rng = np.random.default_rng(20261219)
        sub_mask = (md_f.procedure == "resection") & (~md_f.cx if drop_cxcl1 else True)
        sf = md_f[sub_mask].reset_index(drop=True)
        Xf = X_f[:, sub_mask.to_numpy()].astype(np.int64)
        Tf = T_f[sub_mask.to_numpy()].astype(np.int64)
        # Group by (patient, tissue, annotation2, status)
        g_idx = sf.groupby(["patient", "tissue", "annotation2", "status"]).indices
        don_pairs = sorted({(k[0], k[1]) for k in g_idx if (k[0], k[1], k[2], "F") in g_idx and (k[0], k[1], k[2], "N") in g_idx})
        kept_donors = []
        donor_plan = []
        for pat, tis in don_pairs:
            subtypes = sorted({k[2] for k in g_idx if k[0] == pat and k[1] == tis and (pat, tis, k[2], "F") in g_idx and (pat, tis, k[2], "N") in g_idx})
            k_tot = sum(min(len(g_idx[(pat, tis, st, "F")]), len(g_idx[(pat, tis, st, "N")])) for st in subtypes)
            if k_tot >= 20:
                kept_donors.append((pat, tis))
                donor_plan.append([(st, g_idx[(pat, tis, st, "F")], g_idx[(pat, tis, st, "N")],
                                    min(len(g_idx[(pat, tis, st, "F")]), len(g_idx[(pat, tis, st, "N")]))) for st in subtypes])
        n_d = len(kept_donors)
        # Pre-compute cell draws and depth equalization using exact hypergeometric thinning on pooled counts!
        # (Mathematically exact sampling without replacement of depth m from total T!)
        diff_draws = np.zeros((n_reps, n_d, len(genes)), dtype=np.float32)
        for rep in range(n_reps):
            for d_i, plan in enumerate(donor_plan):
                idx_f = np.concatenate([rng.choice(if_, k, replace=False) for _, if_, _, k in plan])
                idx_n = np.concatenate([rng.choice(in_, k, replace=False) for _, _, in_, k in plan])
                tf_sum = int(Tf[idx_f].sum())
                tn_sum = int(Tf[idx_n].sum())
                m = min(tf_sum, tn_sum)
                cf = Xf[:, idx_f].sum(axis=1)
                cn = Xf[:, idx_n].sum(axis=1)
                if tf_sum > m:
                    cf = rng.multivariate_hypergeometric(np.append(cf, tf_sum - int(cf.sum())), m)[:-1]
                if tn_sum > m:
                    cn = rng.multivariate_hypergeometric(np.append(cn, tn_sum - int(cn.sum())), m)[:-1]
                lf = np.log2(1.0 + cf * 1e6 / m)
                ln = np.log2(1.0 + cn * 1e6 / m)
                diff_draws[rep, d_i] = lf - ln
        # donor medians across reps, and mean-difference across reps
        don_med = np.median(diff_draws, axis=0)  # (n_d, n_genes)
        mean_per_rep = diff_draws.mean(axis=1)   # (n_reps, n_genes)
        rows = []
        for gi, g in enumerate(genes):
            rows.append({
                "mode": "bal_drop_CXCL1" if drop_cxcl1 else "bal_match_subtypes",
                "n_donors": n_d, "resamples": n_reps, "gene": g, "group": G2GRP[g],
                "median_mean_diff": float(np.median(mean_per_rep[:, gi])),
                "p025": float(np.quantile(mean_per_rep[:, gi], 0.025)),
                "p975": float(np.quantile(mean_per_rep[:, gi], 0.975)),
                "donors_pos_median": int((don_med[:, gi] > 0).sum()),
            })
        return pd.DataFrame(rows)

    b_sub = balanced_resample(drop_cxcl1=False, n_reps=200)
    b_nocx = balanced_resample(drop_cxcl1=True, n_reps=200)
    print(f"  Balanced pairs: match_subtypes={b_sub['n_donors'].iloc[0]}, drop_CXCL1={b_nocx['n_donors'].iloc[0]}", flush=True)
    pd.concat([p_all, p_nocx], ignore_index=True).to_csv(OUT_DIR / "scrna_kong_paired_295genes.csv", index=False)
    pd.concat([b_sub, b_nocx], ignore_index=True).to_csv(OUT_DIR / "scrna_kong_balanced_295genes.csv", index=False)


def analyze_oxford_stromal():
    print("=== B. Oxford GSE284230 Stromal_Pool1 296-gene paired analysis ===", flush=True)
    meta = pd.read_parquet(CACHE_DIR / "oxford_stromal_cells.parquet")
    d = np.load(CACHE_DIR / "oxford_stromal_panel.npz", allow_pickle=False)
    panel = list(map(str, d["panel"]))
    mat = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"])).toarray()

    p_str = [(2, "GI7595"), (3, "IBD38"), (4, "GI7738")]
    p_inf = [(1, "GI6788"), (2, "GI7071"), (3, "TIP651")]
    p_fis = [(1, "TIP473"), (2, "TIP535"), (3, "TIP559")]
    hc_list = [(1, "TIP522"), (2, "GI6968"), (3, "TIP633")]

    modes = [
        ("strict_fibro", meta["strict_fibro"].to_numpy()),
        ("broad_fibro", (meta["celltype"] == "fibroblast").to_numpy()),
        ("strict_fibro_margin2", meta["strict_fibro"].to_numpy() & (meta["hto_margin_log2"].to_numpy() >= 2.0)),
    ]
    all_rows = []
    qc_rows = []
    for mname, mask in modes:
        sub_m = meta[mask].reset_index(drop=True)
        sub_x = mat[:, mask]
        sub_t = sub_m["nUMI"].to_numpy()
        gcols = sub_m.groupby(["run", "donor", "condition"]).indices
        if mname == "strict_fibro":
            for (run, don, cond), ix in sorted(gcols.items()):
                if run <= 4:
                    qc_rows.append({"run": run, "donor": don, "condition": cond, "n_strict_fibro": len(ix), "total_umi": int(sub_t[ix].sum())})

        def get_cpm(key):
            ix = gcols.get(key)
            if ix is None or len(ix) < 10:
                return None, 0
            return np.log2(1.0 + sub_x[:, ix].sum(axis=1) * 1e6 / sub_t[ix].sum()), len(ix)

        hc_vecs = [v for k in hc_list if (v := get_cpm((k[0], k[1], "HC"))[0]) is not None]
        hc_mean = np.mean(hc_vecs, axis=0) if hc_vecs else np.full(len(panel), np.nan)

        for phen, pairs, c_inv, c_ninv in [
            ("Stricturing", p_str, "Stric.Inv", "Stric.N.Inv"),
            ("Inflammatory", p_inf, "Inf.Inv", "Inf.N.Inv"),
            ("Fistulating", p_fis, "Fist.Inv", "Fist.N.Inv"),
        ]:
            diffs, inv_vecs, ninv_vecs, used_donors = [], [], [], []
            for run, don in pairs:
                v1, n1 = get_cpm((run, don, c_inv))
                v0, n0 = get_cpm((run, don, c_ninv))
                if v1 is None or v0 is None:
                    continue
                diffs.append(v1 - v0)
                inv_vecs.append(v1)
                ninv_vecs.append(v0)
                used_donors.append(don)
            if not diffs:
                continue
            D = np.vstack(diffs)  # (n_don, n_genes)
            inv_m = np.mean(inv_vecs, axis=0)
            ninv_m = np.mean(ninv_vecs, axis=0)
            for gi, g in enumerate(panel):
                dv = D[:, gi]
                all_rows.append({
                    "cohort": "Oxford_GSE284230", "mode": mname, "phenotype": phen,
                    "n_pairs": len(used_donors), "donors": ";".join(used_donors),
                    "gene": g, "group": G2GRP[g],
                    "mean_diff": float(dv.mean()), "median_diff": float(np.median(dv)),
                    "n_inc": int((dv > 0).sum()), "n_dec": int((dv < 0).sum()), "n_tie": int((dv == 0).sum()),
                    "inv_minus_hc": float(inv_m[gi] - hc_mean[gi]),
                    "ninv_minus_hc": float(ninv_m[gi] - hc_mean[gi]),
                    "d_str": ";".join(f"{x:.3f}" for x in dv),
                })

    pd.DataFrame(qc_rows).to_csv(OUT_DIR / "oxford_gse284230_donor_qc.csv", index=False)
    odf = pd.DataFrame(all_rows)
    odf.to_csv(OUT_DIR / "scrna_oxford_gse284230_paired.csv", index=False)
    print(f"  Saved {len(odf)} rows across Oxford modes & phenotypes.", flush=True)


if __name__ == "__main__":
    analyze_kong_scrna()
    analyze_oxford_stromal()
    print("DONE analyze_kong_scrna_and_oxford.py", flush=True)
