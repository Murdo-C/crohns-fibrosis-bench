"""Stage 1 independent full-thickness surgical scRNA replication: E-MTAB-11792 (RLH / QMUL, PMID 38069679).

100% independent of Kong (MGH), Oxford (GSE284230/GSE283945), and Erlangen/Charite (E-MTAB-12788).
Design (from E-MTAB-11792.sdrf.txt):
  3 paired full-thickness surgical ileal donors (stricturing SCD vs non-stricturing NSCD):
    - 19RLH037 (age 40, male, dx age 23)
    - 20RLH009 (age 27, male, dx age 11)
    - 21RLH-4521 (age 21, male, dx age 18)
  Plus 2 unpaired:
    - 20RLH018_SCD (age 51, male, dx age 48)
    - 20RLH019_NSCD (files named 21RLH019_NSCD.*, age 34, male, dx age 4)

Performs:
  1. Cell QC (>=500 RNA UMIs, >=250 genes, <=25% MT).
  2. Conservative lineage classification using locked 296-gene panel (fibroblast vs SMC vs pericyte
     vs endothelial vs immune vs epithelial vs glia), flagging strict_fibro (low immune/epi/endo/smc bleed).
  3. Paired SCD vs NSCD pseudobulk log2(1+CPM) across the 3 paired surgical donors (plus unpaired pooled
     SCD [n=4] vs NSCD [n=4] sensitivity) in:
     - strict_fibro (primary cell-intrinsic replication!)
     - broad_fibro
     - all_cells (whole-digest tissue comparison, showing myeloid/ulcer shift alongside!)
     - strict_fibro excluding inflammatory CXCL1-hi/IL1B-high fibroblasts (when >=20 cells/side remain)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gene_panel import all_panel_genes, gene_to_group
from paths import CACHE_DIR, OUT_DIR, RAW_FIB

RAW_DIR = RAW_FIB / "e-mtab-11792"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

PANEL = all_panel_genes()
G2GRP = gene_to_group()

LIBRARIES = [
    ("19rlh037_SCD", "19RLH037", "SCD", True),
    ("19rlh037_NSCD", "19RLH037", "NSCD", True),
    ("20RLH009_SCD", "20RLH009", "SCD", True),
    ("20RLH009_NSCD", "20RLH009", "NSCD", True),
    ("21RLH-4521_SCD", "21RLH-4521", "SCD", True),
    ("21RLH-4521_NSCD", "21RLH-4521", "NSCD", True),
    ("20RLH018_SCD", "20RLH018", "SCD", False),
    ("21RLH019_NSCD", "20RLH019", "NSCD", False),
]


def load_library(prefix: str, donor: str, cond: str, is_paired: bool):
    bar_p = RAW_DIR / f"{prefix}.barcodes.tsv"
    feat_p = RAW_DIR / f"{prefix}.features.tsv"
    mtx_p = RAW_DIR / f"{prefix}.matrix.mtx"
    assert bar_p.exists() and feat_p.exists() and mtx_p.exists(), f"Missing {prefix}"

    barcodes = [ln.strip() for ln in bar_p.read_text().splitlines() if ln.strip()]
    feat_lines = [ln.split("\t") for ln in feat_p.read_text().splitlines() if ln.strip()]
    n_feat = len(feat_lines)
    pmap = {g: i for i, g in enumerate(PANEL)}
    mt_mask = np.zeros(n_feat, dtype=bool)
    f2p = np.full(n_feat, -1, dtype=np.int32)
    seen = set()
    symbol_aliases = {"CTGF": "CCN2"}
    for i, fl in enumerate(feat_lines):
        sym = fl[1].strip() if len(fl) > 1 else fl[0].strip()
        sym = symbol_aliases.get(sym, sym)
        if sym.startswith("MT-"):
            mt_mask[i] = True
        if sym in pmap and sym not in seen:
            f2p[i] = pmap[sym]
            seen.add(sym)

    coo = mmread(str(mtx_p)).tocsc()
    assert coo.shape == (n_feat, len(barcodes)), f"{prefix}: {coo.shape} vs ({n_feat},{len(barcodes)})"
    n_umi = np.asarray(coo.sum(axis=0)).ravel()
    n_gene = np.asarray((coo > 0).sum(axis=0)).ravel()
    mt_umi = np.asarray(coo[np.flatnonzero(mt_mask), :].sum(axis=0)).ravel()
    mt_frac = mt_umi / np.maximum(n_umi, 1)

    keep = (n_umi >= 500) & (n_gene >= 250) & (mt_frac <= 0.25)
    k_idx = np.flatnonzero(keep)

    prows = np.flatnonzero(f2p >= 0)
    ppidx = f2p[prows]
    sub = coo[prows, :][:, k_idx].toarray().astype(np.float32)
    pmat = np.zeros((len(PANEL), len(k_idx)), dtype=np.float32)
    pmat[ppidx, :] = sub

    meta = pd.DataFrame({
        "library": prefix, "donor": donor, "condition": cond, "is_paired": is_paired,
        "barcode": [barcodes[i] for i in k_idx],
        "nUMI": n_umi[k_idx], "nGene": n_gene[k_idx], "mt_frac": mt_frac[k_idx],
    })
    print(f"  {prefix} ({donor} {cond}): {len(k_idx)}/{len(barcodes)} QC cells, {len(seen)}/{len(PANEL)} genes, medUMI={np.median(n_umi[k_idx]):.0f}", flush=True)
    return meta, sparse.csr_matrix(pmat)


def annotate_cells(meta: pd.DataFrame, mat_csr: sparse.csr_matrix) -> pd.DataFrame:
    pidx = {g: i for i, g in enumerate(PANEL)}
    tot = np.maximum(meta["nUMI"].to_numpy(), 1)

    def gsum(glist):
        rows = [pidx[g] for g in glist if g in pidx]
        arr = np.asarray(mat_csr[rows, :].sum(axis=0)).ravel()
        return np.log2(1.0 + arr * 1e4 / tot)

    s_fib = gsum(["DCN", "LUM", "PDGFRA", "COL1A1", "COL1A2", "COL3A1", "FAP", "CXCL14", "ADAMDEC1", "PI16"])
    s_smc = gsum(["MYH11", "DES", "ACTG2", "CNN1", "MYLK", "LMOD1"])
    s_peri = gsum(["RGS5", "MCAM", "PDGFRB"])
    s_endo = gsum(["PECAM1", "VWF", "CDH5", "ACKR1", "PLVAP", "PROX1", "LYVE1"])
    s_imm = gsum(["PTPRC", "CD3D", "CD3E", "CD68", "CD14", "LYZ", "MS4A1", "MZB1", "IGHA1", "S100A8"])
    s_epi = gsum(["EPCAM", "CDH1", "KRT8", "KRT18", "VIL1", "MUC2", "FABP1"])
    s_glia = gsum(["S100B", "SOX10", "PLP1"])
    # Flag CXCL1/CXCL8-hi inflammatory fibroblasts (matching Kong CXCL1-hi sensitivity concept!)
    s_cxcl = gsum(["CXCL1", "CXCL2", "CXCL3", "CXCL8", "IL1B"])

    scores = np.vstack([s_fib, s_smc, s_peri, s_endo, s_imm, s_epi, s_glia])
    labels = ["fibroblast", "smooth_muscle", "pericyte", "endothelial", "immune", "epithelial", "glia"]
    best = np.argmax(scores, axis=0)
    top_s = scores[best, np.arange(len(meta))]
    meta["celltype"] = [labels[i] if top_s[k] >= 2.0 else "low_signal" for k, i in enumerate(best)]
    meta["score_fibro"] = s_fib
    meta["score_smc"] = s_smc
    meta["score_imm"] = s_imm
    meta["score_epi"] = s_epi
    meta["score_endo"] = s_endo
    meta["cxcl_hi"] = s_cxcl >= 4.0
    meta["strict_fibro"] = (
        (meta["celltype"] == "fibroblast")
        & (s_imm < 2.0) & (s_epi < 2.0) & (s_endo < 2.5) & (s_smc < 3.0)
    )
    return meta


def main():
    print("=== Extracting E-MTAB-11792 (8 full-thickness surgical ileal libraries) ===", flush=True)
    metas, mats = [], []
    for lib in LIBRARIES:
        m, x = load_library(*lib)
        metas.append(m)
        mats.append(x)
    obs = pd.concat(metas, ignore_index=True)
    mat_csr = sparse.hstack(mats, format="csr")
    obs = annotate_cells(obs, mat_csr)

    print("\nCell type counts overall:", obs["celltype"].value_counts().to_dict(), flush=True)
    print("Strict fibroblasts total:", int(obs["strict_fibro"].sum()), flush=True)
    qc = obs.groupby(["donor", "condition", "is_paired"]).agg(
        total_cells=("barcode", "size"),
        broad_fibro=("celltype", lambda s: int((s == "fibroblast").sum())),
        strict_fibro=("strict_fibro", "sum"),
        smc=("celltype", lambda s: int((s == "smooth_muscle").sum())),
        immune=("celltype", lambda s: int((s == "immune").sum())),
        epi=("celltype", lambda s: int((s == "epithelial").sum())),
        pan_immune_frac=("score_imm", lambda s: float((s >= 3.0).mean())),
    ).reset_index()
    print("\nE-MTAB-11792 donor QC:\n", qc.to_string(index=False), flush=True)
    qc.to_csv(OUT_DIR / "emtab11792_donor_qc.csv", index=False)

    obs.to_parquet(CACHE_DIR / "emtab11792_cells.parquet", index=False)
    np.savez_compressed(
        CACHE_DIR / "emtab11792_panel.npz",
        panel=np.array(PANEL, dtype=str),
        data=mat_csr.data, indices=mat_csr.indices, indptr=mat_csr.indptr,
        shape=np.array(mat_csr.shape), totals=obs["nUMI"].to_numpy(),
    )

    X = mat_csr.toarray()
    tot = obs["nUMI"].to_numpy()
    paired_donors = ["19RLH037", "20RLH009", "21RLH-4521"]

    rows = []
    for mode_name, mask in [
        ("strict_fibro", obs["strict_fibro"].to_numpy()),
        ("broad_fibro", (obs["celltype"] == "fibroblast").to_numpy()),
        ("strict_fibro_drop_CXCLhi", (obs["strict_fibro"] & (~obs["cxcl_hi"])).to_numpy()),
        ("all_cells_digest", np.ones(len(obs), dtype=bool)),
    ]:
        sub_o = obs[mask].reset_index(drop=True)
        sub_x = X[:, mask]
        sub_t = tot[mask]
        gcols = sub_o.groupby(["donor", "condition"]).indices

        def get_cpm(don, cond):
            ix = gcols.get((don, cond))
            if ix is None or len(ix) < 10:
                return None, 0
            return np.log2(1.0 + sub_x[:, ix].sum(axis=1) * 1e6 / sub_t[ix].sum()), len(ix)

        # Paired 3 donors
        diffs, used_p = [], []
        for d in paired_donors:
            v1, n1 = get_cpm(d, "SCD")
            v0, n0 = get_cpm(d, "NSCD")
            if v1 is not None and v0 is not None:
                diffs.append(v1 - v0)
                used_p.append(d)
        # All 4 SCD vs 4 NSCD (including unpaired 20RLH018_SCD and 20RLH019_NSCD)
        scd_all = [v for d in paired_donors + ["20RLH018"] if (v := get_cpm(d, "SCD")[0]) is not None]
        nscd_all = [v for d in paired_donors + ["20RLH019"] if (v := get_cpm(d, "NSCD")[0]) is not None]
        if not diffs:
            continue
        D = np.vstack(diffs)
        all_diff = np.mean(scd_all, axis=0) - np.mean(nscd_all, axis=0) if (scd_all and nscd_all) else np.full(len(PANEL), np.nan)
        for gi, g in enumerate(PANEL):
            dv = D[:, gi]
            rows.append({
                "cohort": "E-MTAB-11792", "mode": mode_name,
                "n_paired": len(used_p), "paired_donors": ";".join(used_p),
                "n_scd_all": len(scd_all), "n_nscd_all": len(nscd_all),
                "gene": g, "group": G2GRP[g],
                "paired_mean_diff": float(dv.mean()),
                "paired_median_diff": float(np.median(dv)),
                "n_inc": int((dv > 0).sum()), "n_dec": int((dv < 0).sum()), "n_tie": int((dv == 0).sum()),
                "all4v4_mean_diff": float(all_diff[gi]),
                "d_str": ";".join(f"{x:.3f}" for x in dv),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "scrna_emtab11792_paired.csv", index=False)
    print("\n=== E-MTAB-11792 key markers (SCD - NSCD, 3 paired full-thickness resections) ===")
    piv = out_df[out_df.gene.isin(["CTHRC1", "GLIS3", "TWIST1", "POSTN", "IL11", "FAP", "COL1A1", "PDGFRA", "ACTA2", "TAGLN", "MYH11", "DES", "LRRC15", "MMP13", "MMP3", "IL24", "THBS2", "S100A8", "IL1B", "CXCL8", "EPCAM"])]
    for m in ["strict_fibro", "broad_fibro", "all_cells_digest"]:
        sub = piv[piv["mode"] == m]
        if len(sub):
            print(f"\n--- {m} ---")
            print(sub[["gene", "paired_mean_diff", "n_inc", "n_paired", "all4v4_mean_diff", "d_str"]].round(2).to_string(index=False))
    print("DONE analyze_emtab11792.py", flush=True)


if __name__ == "__main__":
    main()
