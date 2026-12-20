"""Extract & strictly demultiplex Oxford GSE284230 Stromal_Pool1 (Runs 1-5) CD45- EPCAM- scRNA-seq.

Design (verified from GSE284230 series matrix):
  Run 1: Inf.Inv/N.Inv (GI6788), Fist.Inv/N.Inv (TIP473), Healthy (TIP522)
  Run 2: Stric.Inv/N.Inv (GI7595), Inf.Inv/N.Inv (GI7071), Fist.Inv/N.Inv (TIP535), Healthy (GI6968)
  Run 3: Stric.Inv/N.Inv (IBD38), Inf.Inv/N.Inv (TIP651), Fist.Inv/N.Inv (TIP559), Healthy (TIP633)
  Run 4: Stric.Inv/N.Inv (GI7738), Fist.Inv (TIP535), Fist.Inv (GI6239)
  Run 5: Stric.Inv (TIP652), Stric.Inv (GI7833), Inf.Inv (TIP420), Healthy (TIP525)

Because Stromal_Pool1 uses CellRanger raw_feature_bc_matrix with HTO Antibody Capture features,
we:
  1. Filter droplets with >=300 RNA UMIs, >=200 detected RNA genes, and <=20% mitochondrial fraction.
  2. Demultiplex HTO tags strictly per run using empty-droplet background scaling:
     a singlet must have top_raw >= 10 counts, top_adj >= 2.5x empty-droplet median,
     AND log2((top_adj+1)/(sec_adj+1)) >= 1.2 (>=2.3x margin over 2nd HTO). Doublets/negatives EXCLUDED.
  3. Extract our exact locked 296-gene pre-specified panel + exact RNA UMI totals + MT fraction.
  4. Classify stromal cells conservatively (fibroblasts vs endothelial vs pericyte/SMC vs immune vs epi vs glia).
"""
import gzip
import io
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gene_panel import all_panel_genes
from paths import CACHE_DIR, PILOT_DATA, RAW_FIB

RAW_DIR = RAW_FIB / "gse284230_stromal"
SERIES_GZ = PILOT_DATA / "gse284230.gz"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
PANEL = all_panel_genes()


def parse_run_hto_map():
    """Parse multiplexed sample metadata for STR_RUN1..5_GEX from GSE284230 series matrix."""
    rows = {}
    with gzip.open(SERIES_GZ, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_title"):
                rows["title"] = [x.strip('"') for x in line.rstrip().split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip('"') for x in line.rstrip().split("\t")[1:]]
                k = vals[0].split(":", 1)[0].strip()
                rows[k] = [v.split(":", 1)[1].strip() if ":" in v else v for v in vals]
    df = pd.DataFrame(rows)
    out = {}
    for r in range(1, 6):
        sub = df[df["title"] == f"STR_RUN{r}_GEX"]
        assert len(sub) == 1, f"Missing STR_RUN{r}_GEX"
        txt = sub["multiplexed sample"].iloc[0]
        mapping = {}
        # Pattern: HTO5: Stric.Inv, GI 7595
        for m in re.finditer(r"(HTO\d+)\s*:\s*([^,]+),\s*([^,]+?)(?=,\s*HTO\d+|$)", txt):
            hto = m.group(1).strip()
            cond = m.group(2).strip().replace(" ", "")
            donor = re.sub(r"\s+", "", m.group(3).strip())
            if hto in mapping:
                assert mapping[hto] == (cond, donor), f"Conflict {r} {hto}: {mapping[hto]} vs {(cond, donor)}"
            mapping[hto] = (cond, donor)
        out[r] = mapping
    return out


def process_run(run_num: int, hto_map: dict):
    tar_p = RAW_DIR / f"GSE284230_Stromal_Pool1_Run{run_num}.tar.gz"
    bar_b = feat_b = mtx_b = fref_b = None
    with tarfile.open(tar_p, "r:gz") as tf:
        for m in tf.getmembers():
            nm = m.name
            if nm.endswith("raw_feature_bc_matrix/barcodes.tsv.gz"):
                bar_b = gzip.decompress(tf.extractfile(m).read())
            elif nm.endswith("raw_feature_bc_matrix/features.tsv.gz"):
                feat_b = gzip.decompress(tf.extractfile(m).read())
            elif nm.endswith("raw_feature_bc_matrix/matrix.mtx.gz"):
                mtx_b = gzip.decompress(tf.extractfile(m).read())
            elif nm.endswith("outs/feature_reference.csv"):
                fref_b = tf.extractfile(m).read()
    assert bar_b and feat_b and mtx_b, f"Run{run_num} missing files"
    if fref_b:
        fref_txt = fref_b.decode("utf-8", errors="replace").splitlines()
        print(f"Run{run_num} feature_reference ({len(fref_txt)-1} tags): {fref_txt[1:]}", flush=True)

    barcodes = [ln.strip() for ln in bar_b.decode().splitlines() if ln.strip()]
    feat_lines = [ln.split("\t") for ln in feat_b.decode().splitlines() if ln.strip()]
    n_feat = len(feat_lines)
    panel_map = {g: i for i, g in enumerate(PANEL)}

    rna_mask = np.zeros(n_feat, dtype=bool)
    mt_mask = np.zeros(n_feat, dtype=bool)
    hto_rows = {}
    feat_to_panel = np.full(n_feat, -1, dtype=np.int32)
    matched_syms = set()
    for i, fl in enumerate(feat_lines):
        fid = fl[0].strip()
        sym = fl[1].strip() if len(fl) > 1 else fid
        ftype = fl[2].strip() if len(fl) > 2 else "Gene Expression"
        if ftype == "Gene Expression":
            rna_mask[i] = True
            if sym.startswith("MT-"):
                mt_mask[i] = True
            if sym in panel_map and sym not in matched_syms:
                feat_to_panel[i] = panel_map[sym]
                matched_syms.add(sym)
        elif "Antibody" in ftype or "HTO" in sym.upper() or "HTO" in fid.upper():
            # Normalize tag ID to HTO<digits>
            hm = re.search(r"HTO[_-]?(\d+)", fid + " " + sym, re.IGNORECASE)
            if hm:
                hto_rows[f"HTO{hm.group(1)}"] = i
            else:
                hto_rows[sym] = i

    print(f"Run{run_num}: {n_feat} feats, {int(rna_mask.sum())} RNA, {len(barcodes)} raw droplets, HTOs={sorted(hto_rows.keys())}", flush=True)

    # Read MTX fast via scipy.io.mmread
    from scipy.io import mmread
    coo = mmread(io.BytesIO(mtx_b)).tocsc()
    assert coo.shape == (n_feat, len(barcodes))

    # First pass: RNA UMI & detected genes per droplet
    rna_idx = np.flatnonzero(rna_mask)
    rna_mat = coo[rna_idx, :]
    n_umi = np.asarray(rna_mat.sum(axis=0)).ravel()
    n_gene = np.asarray((rna_mat > 0).sum(axis=0)).ravel()
    mt_umi = np.asarray(coo[np.flatnonzero(mt_mask), :].sum(axis=0)).ravel()

    keep = (n_umi >= 500) & (n_gene >= 250) & (mt_umi / np.maximum(n_umi, 1) <= 0.25)
    keep_idx = np.flatnonzero(keep)
    print(f"  QC-passing cells (>=500 UMI, >=250 genes, <=25% MT): {len(keep_idx)}", flush=True)

    # Extract HTO matrix on QC-passing cells (only HTOs listed in hto_map!)
    use_htos = [h for h in sorted(hto_map.keys()) if h in hto_rows]
    if not use_htos:
        print(f"  WARNING: HTO names mismatch! expected={sorted(hto_map.keys())}, found={sorted(hto_rows.keys())}", flush=True)
        use_htos = sorted(hto_rows.keys())
    hto_mat = np.vstack([
        np.asarray(coo[hto_rows[h], keep_idx].toarray()).ravel() for h in use_htos
    ]).astype(np.float64)  # (n_hto, n_cells)

    # Check ambient/background per HTO using low-UMI empty droplets (n_umi between 5 and 50)
    empty = (n_umi >= 5) & (n_umi <= 50)
    if empty.sum() >= 500:
        emp_idx = np.flatnonzero(empty)
        emp_hto = np.vstack([
            np.asarray(coo[hto_rows[h], emp_idx].toarray()).ravel() for h in use_htos
        ]).astype(np.float64)
        # Scale by median+1 to normalize antibody binding efficiency differences
        bg_med = np.median(emp_hto, axis=1)
        bg_q99 = np.quantile(emp_hto, 0.99, axis=1)
    else:
        bg_med = np.median(hto_mat, axis=1)
        bg_q99 = np.quantile(hto_mat, 0.15, axis=1)
    print("  HTO bg_med:", dict(zip(use_htos, np.round(bg_med, 1).tolist())), "bg_q99:", dict(zip(use_htos, np.round(bg_q99, 1).tolist())), flush=True)

    # CLR normalization per HTO row (standard Seurat HTODemux spirit: subtract background floor via log1p(x/(scale)))
    # Use log-ratio vs per-HTO positive baseline (95th pct of empty or median of cells if empty tiny)
    log_h = np.log1p(hto_mat)
    # Center each HTO by its own background (using empty q95 + 1 pseudocount? Or z-score across cells via CLR)
    geom = np.exp(np.mean(log_h, axis=0, keepdims=True))
    clr = np.log1p(hto_mat / np.maximum(geom, 1e-6))
    # Also compute background-adjusted fold above empty-droplet q95
    bg_scale = np.maximum(bg_med, 1.0)[:, None]
    adj_h = hto_mat / bg_scale

    order = np.argsort(adj_h, axis=0)
    top_i = order[-1, :]
    sec_i = order[-2, :] if len(use_htos) >= 2 else top_i
    top_raw = hto_mat[top_i, np.arange(len(keep_idx))]
    sec_raw = hto_mat[sec_i, np.arange(len(keep_idx))] if len(use_htos) >= 2 else np.zeros(len(keep_idx))
    top_adj = adj_h[top_i, np.arange(len(keep_idx))]
    sec_adj = adj_h[sec_i, np.arange(len(keep_idx))] if len(use_htos) >= 2 else np.zeros(len(keep_idx))
    margin = np.log2((top_adj + 1.0) / (sec_adj + 1.0))

    # Strict singlet criterion: top raw >= 10, top >= 2.5x empty median (top_adj >= 2.5), margin >= 1.2 (>=2.3x over 2nd HTO)
    singlet = (top_raw >= 10) & (top_adj >= 2.5) & (margin >= 1.2)
    print(f"  Strict HTO singlets: {int(singlet.sum())}/{len(keep_idx)} ({singlet.mean():.1%})", flush=True)

    # Extract panel counts on QC-passing singlets
    s_cell_idx = keep_idx[singlet]
    s_top_i = top_i[singlet]
    panel_rows = np.flatnonzero(feat_to_panel >= 0)
    panel_pidx = feat_to_panel[panel_rows]
    sub = coo[panel_rows, :][:, s_cell_idx].toarray().astype(np.float32)
    panel_mat = np.zeros((len(PANEL), len(s_cell_idx)), dtype=np.float32)
    panel_mat[panel_pidx, :] = sub

    assigned_hto = [use_htos[i] for i in s_top_i]
    conds = [hto_map.get(h, ("UNKNOWN", "UNKNOWN"))[0] for h in assigned_hto]
    donors = [hto_map.get(h, ("UNKNOWN", "UNKNOWN"))[1] for h in assigned_hto]

    meta = pd.DataFrame({
        "run": run_num,
        "barcode": [barcodes[i] for i in s_cell_idx],
        "hto": assigned_hto,
        "condition": conds,
        "donor": donors,
        "nUMI": n_umi[s_cell_idx],
        "nGene": n_gene[s_cell_idx],
        "mt_frac": mt_umi[s_cell_idx] / np.maximum(n_umi[s_cell_idx], 1),
        "hto_top_raw": top_raw[singlet],
        "hto_sec_raw": sec_raw[singlet],
        "hto_margin_log2": margin[singlet],
    })
    print("  Counts by (donor, condition):", meta.groupby(["donor", "condition"]).size().to_dict(), flush=True)
    return meta, sparse.csr_matrix(panel_mat)


def annotate_stromal_cells(meta: pd.DataFrame, mat_csr: sparse.csr_matrix):
    """Conservative lineage scoring on 296-gene panel (CPM-scaled)."""
    p_idx = {g: i for i, g in enumerate(PANEL)}
    tot = meta["nUMI"].to_numpy()[:, None]

    def gsum(glist):
        rows = [p_idx[g] for g in glist if g in p_idx]
        arr = np.asarray(mat_csr[rows, :].sum(axis=0)).ravel()
        return np.log2(1.0 + arr * 1e4 / np.maximum(meta["nUMI"].to_numpy(), 1))

    s_fib = gsum(["DCN", "LUM", "PDGFRA", "COL1A1", "COL1A2", "COL3A1", "FAP", "CXCL14", "ADAMDEC1", "PI16"])
    s_smc = gsum(["MYH11", "DES", "ACTG2", "CNN1", "MYLK", "LMOD1"])
    s_peri = gsum(["RGS5", "MCAM", "PDGFRB"])
    s_endo = gsum(["PECAM1", "VWF", "CDH5", "ACKR1", "PLVAP", "PROX1", "LYVE1"])
    s_imm = gsum(["PTPRC", "CD3D", "CD3E", "CD68", "CD14", "LYZ", "MS4A1", "MZB1", "IGHA1", "S100A8"])
    s_epi = gsum(["EPCAM", "CDH1", "KRT8", "KRT18", "VIL1", "MUC2", "FABP1"])
    s_glia = gsum(["S100B", "SOX10", "PLP1"])

    scores = np.vstack([s_fib, s_smc, s_peri, s_endo, s_imm, s_epi, s_glia])
    labels = ["fibroblast", "smooth_muscle", "pericyte", "endothelial", "immune", "epithelial", "glia"]
    best = np.argmax(scores, axis=0)
    top_s = scores[best, np.arange(len(meta))]
    celltype = [labels[i] if top_s[k] >= 2.0 else "low_signal" for k, i in enumerate(best)]
    # Sub-flag inflammatory/CXCL1-hi vs CTHRC1/FAP vs homeostatic ADAMDEC1/PI16 fibroblasts
    meta["score_fibro"] = s_fib
    meta["score_smc"] = s_smc
    meta["score_pericyte"] = s_peri
    meta["score_endo"] = s_endo
    meta["score_immune"] = s_imm
    meta["score_epi"] = s_epi
    meta["score_glia"] = s_glia
    meta["celltype"] = celltype
    # Strict pure fibroblast flag: fibroblast winner AND low immune/epi/endo/smc bleed
    meta["strict_fibro"] = (
        (meta["celltype"] == "fibroblast")
        & (s_imm < 2.0)
        & (s_epi < 2.0)
        & (s_endo < 2.5)
        & (s_smc < 3.0)
    )
    return meta


def main():
    hto_maps = parse_run_hto_map()
    for r, mp in hto_maps.items():
        print(f"Metadata Run{r}: {mp}", flush=True)

    metas, mats = [], []
    for r in range(1, 6):
        m, x = process_run(r, hto_maps[r])
        metas.append(m)
        mats.append(x)

    all_meta = pd.concat(metas, ignore_index=True)
    all_mat = sparse.hstack(mats, format="csr")
    all_meta = annotate_stromal_cells(all_meta, all_mat)
    print("\n=== Oxford GSE284230 Stromal_Pool1 cell types ===", flush=True)
    print(all_meta["celltype"].value_counts().to_string(), flush=True)
    print("Strict fibroblasts:", int(all_meta["strict_fibro"].sum()), flush=True)
    print("\nStrict fibroblasts by (run, donor, condition):", flush=True)
    print(all_meta[all_meta["strict_fibro"]].groupby(["run", "donor", "condition"]).size().to_string(), flush=True)

    all_meta.to_parquet(CACHE_DIR / "oxford_stromal_cells.parquet", index=False)
    np.savez_compressed(
        CACHE_DIR / "oxford_stromal_panel.npz",
        panel=np.array(PANEL, dtype=str),
        data=all_mat.data,
        indices=all_mat.indices,
        indptr=all_mat.indptr,
        shape=np.array(all_mat.shape),
        totals=all_meta["nUMI"].to_numpy(),
    )
    print("SAVED oxford_stromal_cells.parquet & oxford_stromal_panel.npz", flush=True)


if __name__ == "__main__":
    main()
