"""Stage 2: Kong Visium anatomical layer localization (Zenodo 14509802, 20 slides, 58,815 spots).

STRICT GUARDRAILS:
  1. DONOR OVERLAP: 6/8 paired spatial donors (4/7 surgical >=20 fibro pairs; 3/6 balanced pairs)
     overlap Kong's scRNA-seq cohort. Used strictly for ANATOMICAL LAYER LOCALIZATION, NOT
     as independent replication!
  2. AUTHOR METADATA DEFECTS DOCUMENTED & FIXED:
     - V10S15-055_B (Slide meta: 143371.F, 1111 spots, mean nUMI 8556.019802) is typo'd
       '144371.F' in Supp Table 6_Spot metadata. Re-fetched and merged cleanly.
     - V10S15-054_A (Slide meta: 110201.F, Fibrotic, 4019 spots, mean nUMI 7914.711371) and
       V10S15-054_B (Slide meta: 110201.A, Adjacent, 2472 spots, mean nUMI 5113.440534) have
       EXACTLY SWAPPED Shorthand_IDs & Diagnosis labels in Supp Table 6_Spot metadata!
       We re-fetch those 2 slides to recover exact barcode-level nUMI matching, flag 110201
       explicitly, and run paired layer comparisons EXCLUDING 110201 as primary (plus sensitivity).
"""
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gene_panel import all_panel_genes, gene_to_group
from extract_kong_visium import load_kong_metadata, parse_mtx_panel
from paths import CACHE_DIR, OUT_DIR, PILOT_DATA, RAW_FIB

RAW_DIR = RAW_FIB / "kong_visium"
ZENODO_META = PILOT_DATA / "kong"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PANEL = all_panel_genes()
G2GRP = gene_to_group()


def fetch_fix_3_slides(df_sl, df_sp):
    """Re-fetch V10S15-055_B (144371.F typo) and V10S15-054_A/B (110201 swap) for 58,815/58,815 exact recovery."""
    zmeta = json.loads(ZENODO_META.read_text())
    wanted = {"V10S15-055_B.tar.gz", "V10S15-054_A.tar.gz", "V10S15-054_B.tar.gz"}
    slide_to_short = dict(zip(df_sl["Visium Slide ID"], df_sl["Shorthand_ID"]))
    slide_to_cat = dict(zip(df_sl["Visium Slide ID"], df_sl["General Categorization"]))
    slide_to_lbl = dict(zip(df_sl["Visium Slide ID"], df_sl["Disease Label"]))
    slide_to_pat = dict(zip(df_sl["Visium Slide ID"], df_sl["Patient_ID"]))
    panel_map = {g: i for i, g in enumerate(PANEL)}

    fixed_meta, fixed_mat = [], []
    # Also fix Spot metadata copy (never touch original xlsx!)
    sp_fix = df_sp.copy()
    sp_fix.loc[sp_fix["Shorthand_ID"] == "144371.F", "Shorthand_ID"] = "143371.F"
    # Swap 110201.A <-> 110201.F in Spot metadata to match Slide metadata exact spot counts & mean nUMI
    m_a = sp_fix["Shorthand_ID"] == "110201.A"
    m_f = sp_fix["Shorthand_ID"] == "110201.F"
    sp_fix.loc[m_a, "Shorthand_ID"] = "110201.F_TMP"
    sp_fix.loc[m_f, "Shorthand_ID"] = "110201.A"
    sp_fix.loc[sp_fix["Shorthand_ID"] == "110201.F_TMP", "Shorthand_ID"] = "110201.F"

    for f in zmeta["files"]:
        if f["key"] not in wanted:
            continue
        sid = f["key"].replace(".tar.gz", "")
        dest = RAW_DIR / f["key"]
        with requests.get(f["links"]["self"], stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dest, "wb") as out:
                for ch in r.iter_content(262144):
                    out.write(ch)
        mtx_b = genes_b = bar_b = None
        with tarfile.open(dest, "r:gz") as tf:
            for m in tf.getmembers():
                nm = m.name.split("/")[-1]
                if nm.endswith("matrix.mtx"):
                    mtx_b = tf.extractfile(m).read()
                elif nm.endswith("genes.csv"):
                    genes_b = tf.extractfile(m).read()
                elif nm.endswith("barcodes.csv"):
                    bar_b = tf.extractfile(m).read()
        barcodes, mat, totals, n_genes_det, matched = parse_mtx_panel(mtx_b, genes_b, bar_b, panel_map)
        bc = [b.split("-")[0] for b in barcodes]
        short = slide_to_short[sid]
        sub_df = pd.DataFrame({
            "slide_id": sid, "Shorthand_ID": short, "Patient_ID": slide_to_pat[sid],
            "Disease_Label": slide_to_lbl[sid], "Histology": slide_to_cat[sid],
            "Barcode": bc, "nUMI_mtx": totals, "nGene_mtx": n_genes_det,
        })
        sub_m = sub_df.merge(sp_fix[["Barcode", "Shorthand_ID", "Region", "Cluster", "nUMI", "nGene"]], on=["Shorthand_ID", "Barcode"], how="inner")
        exact = (sub_m["nUMI_mtx"] == sub_m["nUMI"]).mean()
        print(f"  FIXED {sid} -> {short}: {len(sub_m)}/{len(bc)} matched, exact nUMI match = {exact:.4%}", flush=True)
        assert len(sub_m) == len(bc) and exact == 1.0, f"Fix failed on {sid}: {len(sub_m)} vs {len(bc)}, exact={exact}"
        fixed_meta.append(sub_m)
        fixed_mat.append(sparse.csr_matrix(mat))
        dest.unlink(missing_ok=True)
    return fixed_meta, fixed_mat


def main():
    refetch = "--refetch" in sys.argv[1:]
    rep_obs_p = CACHE_DIR / "kong_visium_spots_repaired.parquet"
    rep_npz_p = CACHE_DIR / "kong_visium_panel_repaired.npz"
    if (not refetch) and rep_obs_p.exists() and rep_npz_p.exists():
        obs_clean = pd.read_parquet(rep_obs_p)
        d = np.load(rep_npz_p, allow_pickle=False)
        mat_clean = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"]))
        exact_all = (obs_clean["nUMI_mtx"] == obs_clean["nUMI"]).mean()
        print(f"LOADED REPAIRED Kong Visium cache: {len(obs_clean)} spots, exact nUMI match: {exact_all:.6%}", flush=True)
        assert len(obs_clean) == 58815 and exact_all == 1.0
    else:
        df_sl, df_sp = load_kong_metadata()
        obs = pd.read_parquet(CACHE_DIR / "kong_visium_spots.parquet")
        d = np.load(CACHE_DIR / "kong_visium_panel.npz", allow_pickle=False)
        mat = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"]))

        # Replace the 3 affected slides (V10S15-055_B, V10S15-054_A, V10S15-054_B) with exact 100%-nUMI-matched versions
        fix_meta, fix_mat = fetch_fix_3_slides(df_sl, df_sp)
        bad_slides = {"V10S15-055_B", "V10S15-054_A", "V10S15-054_B"}
        keep_mask = ~obs["slide_id"].isin(bad_slides).to_numpy()
        obs_clean = pd.concat([obs[keep_mask]] + fix_meta, ignore_index=True)
        mat_clean = sparse.hstack([mat[:, keep_mask]] + fix_mat, format="csr")
        exact_all = (obs_clean["nUMI_mtx"] == obs_clean["nUMI"]).mean()
        print(f"REPAIRED Kong Visium total spots: {len(obs_clean)} (expected 58815), exact nUMI match: {exact_all:.6%}", flush=True)
        assert len(obs_clean) == 58815 and exact_all == 1.0

        # Save repaired cache
        obs_clean.to_parquet(rep_obs_p, index=False)
        np.savez_compressed(
            rep_npz_p,
            panel=np.array(PANEL, dtype=str),
            data=mat_clean.data, indices=mat_clean.indices, indptr=mat_clean.indptr,
            shape=np.array(mat_clean.shape), totals=obs_clean["nUMI_mtx"].to_numpy(),
        )

    # Flag donor overlap with Kong scRNA explicitly
    sc_overlap = {"110201", "110748", "112584", "117351", "143371", "144119"}
    obs_clean["overlaps_kong_scrna"] = obs_clean["Patient_ID"].isin(sc_overlap)
    obs_clean["is_110201_swap_flagged"] = obs_clean["Patient_ID"] == "110201"
    # Use EXACT verbatim Kong Slide metadata General Categorization strings (never substring-merge distinct labels!)
    exact_hist_map = {
        "Ulcer, inflammatory": "Ulcer_Inflammatory",
        "Inflammatory": "Inflammatory_NonUlcer",
        "Normal vs inflammatory": "Normal_vs_Inflammatory",
        "Chronic changes, early stricture": "Chronic_EarlyStricture",
        "Chronic changes vs normal": "Chronic_vs_Normal",
        "Normal": "Normal_Histology",
    }
    obs_clean["hist_bucket"] = obs_clean["Histology"].map(exact_hist_map)
    assert obs_clean["hist_bucket"].notna().all(), f"Unmapped Histology labels: {obs_clean.loc[obs_clean['hist_bucket'].isna(), 'Histology'].unique()}"

    X = mat_clean.toarray()
    tot = obs_clean["nUMI_mtx"].to_numpy()

    def pooled_cpm(mask):
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return np.full(len(PANEL), np.nan), 0
        return np.log2(1.0 + X[:, idx].sum(axis=1) * 1e6 / tot[idx].sum()), len(idx)

    # 1. Anatomical region x disease label (Fibrotic vs Adjacent) -- excluding 110201 author swap as primary
    # 2. Exact verbatim histologic buckets (separating 143371 'Chronic changes, early stricture' from 120359 'Chronic changes vs normal'!)
    # 3. Cluster localization (all Fibrotic slides)
    # 4. Spatial-only 2-donor check (106392, 120359)
    slices = {
        "Epi_Fibrotic_no110201": (obs_clean.Region == "Epithelial") & (obs_clean.Disease_Label == "Fibrotic") & (~obs_clean.is_110201_swap_flagged),
        "Epi_Adjacent_no110201": (obs_clean.Region == "Epithelial") & (obs_clean.Disease_Label == "Adjacent") & (~obs_clean.is_110201_swap_flagged),
        "LP_Fibrotic_no110201": (obs_clean.Region == "LP") & (obs_clean.Disease_Label == "Fibrotic") & (~obs_clean.is_110201_swap_flagged),
        "LP_Adjacent_no110201": (obs_clean.Region == "LP") & (obs_clean.Disease_Label == "Adjacent") & (~obs_clean.is_110201_swap_flagged),
        "Muscle_Fibrotic_no110201": (obs_clean.Region == "Muscle") & (obs_clean.Disease_Label == "Fibrotic") & (~obs_clean.is_110201_swap_flagged),
        "Muscle_Adjacent_no110201": (obs_clean.Region == "Muscle") & (obs_clean.Disease_Label == "Adjacent") & (~obs_clean.is_110201_swap_flagged),
        "Immune_Fibrotic_no110201": (obs_clean.Region == "Immune") & (obs_clean.Disease_Label == "Fibrotic") & (~obs_clean.is_110201_swap_flagged),
        "Hist_Ulcer_Infl_F": (obs_clean.hist_bucket == "Ulcer_Inflammatory") & (obs_clean.Disease_Label == "Fibrotic"),
        "Hist_Infl_NonUlcer_F": (obs_clean.hist_bucket == "Inflammatory_NonUlcer") & (obs_clean.Disease_Label == "Fibrotic"),
        "Hist_Normal_vs_Infl_F": (obs_clean.hist_bucket == "Normal_vs_Inflammatory") & (obs_clean.Disease_Label == "Fibrotic"),
        "Hist_Chronic_EarlyStric_F_no110201": (obs_clean.hist_bucket == "Chronic_EarlyStricture") & (obs_clean.Disease_Label == "Fibrotic") & (~obs_clean.is_110201_swap_flagged),
        "Hist_Chronic_vs_Normal_F": (obs_clean.hist_bucket == "Chronic_vs_Normal") & (obs_clean.Disease_Label == "Fibrotic"),
        "Hist_Normal_Adj_no110201": (obs_clean.hist_bucket == "Normal_Histology") & (obs_clean.Disease_Label == "Adjacent") & (~obs_clean.is_110201_swap_flagged),
        "Hist_Normal_Fib_no110201": (obs_clean.hist_bucket == "Normal_Histology") & (obs_clean.Disease_Label == "Fibrotic") & (~obs_clean.is_110201_swap_flagged),
        "Cluster_Inflammatory_F": (obs_clean.Cluster == "Inflammatory") & (obs_clean.Disease_Label == "Fibrotic"),
        "Cluster_Myeloid_F": (obs_clean.Cluster == "Myeloid") & (obs_clean.Disease_Label == "Fibrotic"),
        "Cluster_Adipose_F": (obs_clean.Cluster == "Adipose") & (obs_clean.Disease_Label == "Fibrotic"),
        "Cluster_BloodVessel_F": (obs_clean.Cluster == "Blood vessel") & (obs_clean.Disease_Label == "Fibrotic"),
        "Cluster_Endothelium_F": (obs_clean.Cluster == "Endothelium") & (obs_clean.Disease_Label == "Fibrotic"),
        "Cluster_Muscle_F": (obs_clean.Cluster == "Muscle") & (obs_clean.Disease_Label == "Fibrotic"),
        "Cluster_ICC_F": (obs_clean.Cluster == "ICC") & (obs_clean.Disease_Label == "Fibrotic"),
        "Cluster_MatureEpi_F": (obs_clean.Cluster == "Mature") & (obs_clean.Disease_Label == "Fibrotic"),
        "Slide_110201_A_swapCheck": obs_clean.slide_id == "V10S15-054_A",
        "Slide_110201_B_swapCheck": obs_clean.slide_id == "V10S15-054_B",
        "SpatialOnly2_Fibrotic": (~obs_clean.overlaps_kong_scrna) & (obs_clean.Disease_Label == "Fibrotic"),
        "SpatialOnly2_Adjacent": (~obs_clean.overlaps_kong_scrna) & (obs_clean.Disease_Label == "Adjacent"),
    }

    data = {"gene": PANEL, "group": [G2GRP[g] for g in PANEL]}
    counts_meta = {}
    for k, m in slices.items():
        vec, n_sp = pooled_cpm(m.to_numpy())
        data[k] = vec
        counts_meta[k] = n_sp
    df_out = pd.DataFrame(data)
    df_out["Ulcer_minus_ChronicEarlyStric"] = df_out["Hist_Ulcer_Infl_F"] - df_out["Hist_Chronic_EarlyStric_F_no110201"]
    df_out["Ulcer_minus_ChronicVsNormal"] = df_out["Hist_Ulcer_Infl_F"] - df_out["Hist_Chronic_vs_Normal_F"]
    df_out["InflCl_minus_MuscleCl"] = df_out["Cluster_Inflammatory_F"] - df_out["Cluster_Muscle_F"]
    df_out["LP_F_minus_A"] = df_out["LP_Fibrotic_no110201"] - df_out["LP_Adjacent_no110201"]
    df_out["Muscle_F_minus_A"] = df_out["Muscle_Fibrotic_no110201"] - df_out["Muscle_Adjacent_no110201"]
    df_out.to_csv(OUT_DIR / "spatial_kong_visium_layers_296genes.csv", index=False)
    (OUT_DIR / "spatial_kong_visium_spot_counts.json").write_text(json.dumps(counts_meta, indent=2))

    # Print diagnostic summary for pilot 8 + key markers
    chk = df_out[df_out.gene.isin(["CTHRC1", "GLIS3", "TWIST1", "POSTN", "IL11", "FAP", "COL1A1", "PDGFRA", "ACTA2", "MYH11", "DES", "IL24", "MMP13", "LRRC15", "S100A8", "EPCAM"])]
    cols = ["gene", "LP_F_minus_A", "Muscle_F_minus_A", "Hist_Ulcer_Infl_F", "Hist_Chronic_EarlyStric_F_no110201", "Ulcer_minus_ChronicEarlyStric", "Cluster_Inflammatory_F", "Cluster_Muscle_F", "Cluster_Adipose_F", "Slide_110201_A_swapCheck", "Slide_110201_B_swapCheck"]
    print(chk[cols].round(2).to_string(index=False))
    print("DONE analyze_kong_visium_layers.py", flush=True)


if __name__ == "__main__":
    main()
