"""Stage 2 independent spatial localization: Oxford GSE283945 Visium (6 slides).

NOTE: These 6 donors (GI7595, GI7738, TIP535, TIP559, GI6966, GI6968) OVERLAP Oxford scRNA
(GSE284230 Stromal_Pool1). Therefore Oxford Visium is used strictly for anatomical layer &
phenotype-niche localization across Stricturing vs Fistulating vs Inflammatory vs Healthy,
NOT counted as an additional independent donor cohort on top of GSE284230.
100% independent of Kong (MGH), E-MTAB-12788 (Erlangen/Charite), and E-MTAB-11792 (RLH/QMUL).
"""
import gzip
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gene_panel import all_panel_genes, gene_to_group
from paths import CACHE_DIR, OUT_DIR, RAW_FIB

RAW_DIR = RAW_FIB / "gse283945_visium"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PANEL = all_panel_genes()
G2GRP = gene_to_group()

SLIDES = [
    ("GSM8674652_GI_7595_STRICTURING.zip", "GI7595", "Stricturing"),
    ("GSM8674653_GI_7738_JR_STRICTURING.zip", "GI7738", "Stricturing"),
    ("GSM8674656_TIP_535_FISTULATING.zip", "TIP535", "Fistulating"),
    ("GSM8674657_TIP_559_FISTULATING_1.zip", "TIP559", "Fistulating"),
    ("GSM8674649_GI_6966_INFLAMMATORY.zip", "GI6966", "Inflammatory"),
    ("GSM8674650_GI_6968_HEALTHY.zip", "GI6968", "Healthy"),
]


def load_slide(zip_name: str, donor: str, phenotype: str):
    zp = RAW_DIR / zip_name
    bar_b = feat_b = mtx_b = pos_b = None
    with zipfile.ZipFile(zp) as z:
        for nm in z.namelist():
            if nm.endswith("raw_feature_bc_matrix/barcodes.tsv.gz"):
                bar_b = gzip.decompress(z.read(nm))
            elif nm.endswith("raw_feature_bc_matrix/features.tsv.gz"):
                feat_b = gzip.decompress(z.read(nm))
            elif nm.endswith("raw_feature_bc_matrix/matrix.mtx.gz"):
                mtx_b = gzip.decompress(z.read(nm))
            elif nm.endswith("tissue_positions_list.csv"):
                pos_b = z.read(nm)
    assert bar_b and feat_b and mtx_b and pos_b
    barcodes = [ln.strip() for ln in bar_b.decode().splitlines() if ln.strip()]
    pos_df = pd.read_csv(io.BytesIO(pos_b), header=None, names=["barcode", "in_tissue", "row", "col", "px_row", "px_col"])
    in_tis = set(pos_df.loc[pos_df["in_tissue"] == 1, "barcode"])

    feat_lines = [ln.split("\t") for ln in feat_b.decode().splitlines() if ln.strip()]
    pmap = {g: i for i, g in enumerate(PANEL)}
    f2p = np.full(len(feat_lines), -1, dtype=np.int32)
    seen = set()
    for i, fl in enumerate(feat_lines):
        sym = fl[1].strip() if len(fl) > 1 else fl[0].strip()
        if sym in pmap and sym not in seen:
            f2p[i] = pmap[sym]
            seen.add(sym)

    coo = mmread(io.BytesIO(mtx_b)).tocsc()
    n_umi = np.asarray(coo.sum(axis=0)).ravel()
    keep = np.array([(b in in_tis) and (n_umi[i] >= 200) for i, b in enumerate(barcodes)], dtype=bool)
    k_idx = np.flatnonzero(keep)

    prows = np.flatnonzero(f2p >= 0)
    ppidx = f2p[prows]
    sub = coo[prows, :][:, k_idx].toarray().astype(np.float32)
    pmat = np.zeros((len(PANEL), len(k_idx)), dtype=np.float32)
    pmat[ppidx, :] = sub

    meta = pd.DataFrame({
        "donor": donor, "phenotype": phenotype, "barcode": [barcodes[i] for i in k_idx],
        "nUMI": n_umi[k_idx],
    })
    print(f"  {donor} ({phenotype}): {len(k_idx)} in-tissue QC spots, {len(seen)}/{len(PANEL)} genes, meanUMI={n_umi[k_idx].mean():.0f}", flush=True)
    return meta, sparse.csr_matrix(pmat)


def main():
    metas, mats = [], []
    for zn, don, phen in SLIDES:
        m, x = load_slide(zn, don, phen)
        metas.append(m)
        mats.append(x)
    obs = pd.concat(metas, ignore_index=True)
    mat = sparse.hstack(mats, format="csr").toarray()
    tot = obs["nUMI"].to_numpy()
    pidx = {g: i for i, g in enumerate(PANEL)}

    # Marker-based spot niche assignment (independent of phenotype labels!)
    def glog(glist):
        rows = [pidx[g] for g in glist if g in pidx]
        return np.log2(1.0 + mat[rows, :].sum(axis=0) * 1e4 / np.maximum(tot, 1))

    s_epi = glog(["EPCAM", "KRT8", "KRT18", "MUC2", "FABP1"])
    s_mus = glog(["MYH11", "DES", "ACTG2", "CNN1"])
    s_ulc = glog(["S100A8", "S100A9", "CXCL8", "IL1B", "CSF3R"])
    s_ecm = glog(["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM"])

    # Assign dominant anatomical niche per spot using absolute marker quantiles
    obs["s_epi"], obs["s_mus"], obs["s_ulc"], obs["s_ecm"] = s_epi, s_mus, s_ulc, s_ecm
    obs["niche"] = np.where(
        (s_ulc >= np.quantile(s_ulc, 0.85)) & (s_ulc > s_epi * 0.6), "Ulcer_Neutro_High",
        np.where((s_mus >= np.quantile(s_mus, 0.70)) & (s_mus > s_epi), "Muscle_Rich",
        np.where(s_epi >= np.quantile(s_epi, 0.60), "Epithelial_Rich", "Submucosa_Stroma"))
    )
    print("\nNiche counts by phenotype:\n", pd.crosstab(obs["phenotype"], obs["niche"]).to_string(), flush=True)

    # Pooled log2(1+CPM) by phenotype AND by (niche) across all 6 slides
    def pool_cpm(mask):
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return np.full(len(PANEL), np.nan)
        return np.log2(1.0 + mat[:, idx].sum(axis=1) * 1e6 / tot[idx].sum())

    cols = {"gene": PANEL, "group": [G2GRP[g] for g in PANEL]}
    for phen in ["Stricturing", "Fistulating", "Inflammatory", "Healthy"]:
        cols[f"All_{phen}"] = pool_cpm((obs.phenotype == phen).to_numpy())
        for don in obs.loc[obs.phenotype == phen, "donor"].unique():
            cols[f"Slide_{don}_{phen}"] = pool_cpm((obs.donor == don).to_numpy())
    for nch in ["Ulcer_Neutro_High", "Muscle_Rich", "Epithelial_Rich", "Submucosa_Stroma"]:
        cols[f"Niche_{nch}"] = pool_cpm((obs.niche == nch).to_numpy())
        cols[f"StricNiche_{nch}"] = pool_cpm(((obs.phenotype == "Stricturing") & (obs.niche == nch)).to_numpy())

    df = pd.DataFrame(cols)
    df["Stric_minus_Healthy"] = df["All_Stricturing"] - df["All_Healthy"]
    df["Fist_minus_Healthy"] = df["All_Fistulating"] - df["All_Healthy"]
    df["Infl_minus_Healthy"] = df["All_Inflammatory"] - df["All_Healthy"]
    df["Ulcer_minus_Muscle"] = df["Niche_Ulcer_Neutro_High"] - df["Niche_Muscle_Rich"]
    df.to_csv(OUT_DIR / "spatial_oxford_visium_6slides_296genes.csv", index=False)

    # Clean compact cache & delete raw zips to keep ExtUSB tidy
    obs.to_parquet(CACHE_DIR / "oxford_visium_spots.parquet", index=False)
    for zn, _, _ in SLIDES:
        (RAW_DIR / zn).unlink(missing_ok=True)

    chk = df[df.gene.isin(["CTHRC1", "GLIS3", "TWIST1", "POSTN", "IL11", "FAP", "COL1A1", "PDGFRA", "ACTA2", "MYH11", "DES", "IL24", "MMP13", "LRRC15", "S100A8", "EPCAM"])]
    pcols = ["gene", "All_Stricturing", "All_Fistulating", "All_Inflammatory", "All_Healthy", "Niche_Ulcer_Neutro_High", "Niche_Submucosa_Stroma", "Niche_Muscle_Rich", "Ulcer_minus_Muscle"]
    print("\n=== Oxford GSE283945 Visium (6 slides, independent of Kong) ===")
    print(chk[pcols].round(2).to_string(index=False))
    print("DONE analyze_oxford_visium.py", flush=True)


if __name__ == "__main__":
    main()
