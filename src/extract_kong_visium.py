"""Stream-extract pre-specified 296-gene panel + full spot QC from all 20 Kong Visium slides (Zenodo 14509802).

IMPORTANT: 6/8 paired Kong spatial donors (4/7 surgical >=20 fibro pairs; 3/6 balanced pairs)
OVERLAP Kong's scRNA-seq cohort. This data is used STRICTLY for anatomical layer localization
(mucosa/epithelium vs LP/submucosa vs muscularis propria vs inflammatory/ulcer regions),
NOT as independent cohort replication.
"""
import io
import json
import os
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gene_panel import all_panel_genes
from paths import CACHE_DIR, PILOT_DATA, RAW_FIB
from xlsx_utils import read_xlsx_sheet as table

RAW_DIR = RAW_FIB / "kong_visium"
TABLES_XLSX = PILOT_DATA / "tables.xlsx"
ZENODO_META = PILOT_DATA / "kong"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

PANEL = all_panel_genes()


def load_kong_metadata():
    # Sheet 7 = Supp Table 6_Slide metadata, Sheet 8 = Supp Table 6_Spot metadata
    sl = list(table(TABLES_XLSX, 7))
    df_sl = pd.DataFrame([{sl[0][k]: r.get(k, "") for k in sl[0]} for r in sl[1:]])
    df_sl = df_sl[df_sl["Visium Slide ID"].str.startswith("V")].copy()
    sp = list(table(TABLES_XLSX, 8))
    df_sp = pd.DataFrame([{sp[0][k]: r.get(k, "") for k in sp[0]} for r in sp[1:]])
    df_sp["nGene"] = pd.to_numeric(df_sp["nGene"], errors="coerce")
    df_sp["nUMI"] = pd.to_numeric(df_sp["nUMI"], errors="coerce")
    return df_sl, df_sp


def parse_mtx_panel(mtx_bytes: bytes, genes_bytes: bytes, barcodes_bytes: bytes, panel_idx_map: dict):
    """Parse Kong 10x Visium MatrixMarket (spots x genes) + pandas CSV headers (,0) into (n_panel x n_spots, totals)."""
    g_lines = [ln for ln in genes_bytes.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    assert g_lines[0].strip() == ",0", f"Unexpected genes header: {g_lines[0]!r}"
    gene_1based_to_panel = {}
    seen_syms = set()
    for g_1based, ln in enumerate(g_lines[1:], start=1):
        sym = ln.split(",")[0].strip().strip('"')
        if sym in panel_idx_map and sym not in seen_syms:
            gene_1based_to_panel[g_1based] = panel_idx_map[sym]
            seen_syms.add(sym)
    n_genes_file = len(g_lines) - 1

    b_lines = [ln for ln in barcodes_bytes.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    assert b_lines[0].strip() == ",0", f"Unexpected barcodes header: {b_lines[0]!r}"
    barcodes = [ln.split(",")[0].strip().strip('"') for ln in b_lines[1:]]
    n_spots_file = len(barcodes)

    bio = io.BytesIO(mtx_bytes)
    while True:
        ln = bio.readline()
        if not ln.startswith(b"%"):
            n_rows, n_cols, nnz = map(int, ln.decode().split())
            break
    # Kong deposits spots x genes (e.g., 1111 x 36601)
    if n_rows == n_spots_file and n_cols == n_genes_file:
        transposed = True
    elif n_rows == n_genes_file and n_cols == n_spots_file:
        transposed = False
    else:
        raise AssertionError(f"Shape mismatch: mtx=({n_rows},{n_cols}) vs spots={n_spots_file}, genes={n_genes_file}")

    arr = np.loadtxt(bio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    assert arr.shape[0] == nnz, f"parsed {arr.shape[0]} != {nnz}"
    if transposed:
        si = arr[:, 0].astype(np.int32) - 1
        gi = arr[:, 1].astype(np.int32)
    else:
        gi = arr[:, 0].astype(np.int32)
        si = arr[:, 1].astype(np.int32) - 1
    vv = arr[:, 2]

    totals = np.bincount(si, weights=vv, minlength=n_spots_file)
    n_genes_det = np.bincount(si, minlength=n_spots_file)

    lookup = np.full(n_genes_file + 1, -1, dtype=np.int32)
    for g_1based, p_idx in gene_1based_to_panel.items():
        lookup[g_1based] = p_idx
    p_hits = lookup[gi]
    mask = p_hits >= 0
    mat = np.zeros((len(PANEL), n_spots_file), dtype=np.float32)
    np.add.at(mat, (p_hits[mask], si[mask]), vv[mask].astype(np.float32))
    matched_syms = len(seen_syms)
    return barcodes, mat, totals, n_genes_det, matched_syms


def process_slide(item):
    key, url, expected_md5, expected_size = item
    slide_id = key.replace(".tar.gz", "")
    # Normalize V10A14_143_A -> V10A14-143_A to match Supp Table 6
    parts = slide_id.split("_")
    norm_slide = f"{parts[0]}-{parts[1]}_{parts[2]}" if len(parts) == 3 else slide_id
    out_npz = CACHE_DIR / f"kong_visium_{norm_slide}.npz"
    if out_npz.exists():
        return f"SKIP {norm_slide}"

    tar_path = RAW_DIR / key
    # Check if already downloaded (e.g. V10S15-055_B.tar.gz)
    if not (tar_path.exists() and tar_path.stat().st_size == expected_size):
        part_path = RAW_DIR / (key + ".part")
        for attempt in range(4):
            try:
                with requests.get(url, stream=True, timeout=120) as r:
                    r.raise_for_status()
                    with open(part_path, "wb") as f:
                        for ch in r.iter_content(262144):
                            f.write(ch)
                if part_path.stat().st_size == expected_size:
                    part_path.replace(tar_path)
                    break
            except Exception as e:
                print(f"RETRY {key} ({attempt}): {e}", flush=True)
                time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError(f"Failed downloading {key}")

    panel_map = {g: i for i, g in enumerate(PANEL)}
    mtx_b = genes_b = bar_b = pos_b = None
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            nm = os.path.basename(m.name)
            if nm.endswith("matrix.mtx"):
                mtx_b = tf.extractfile(m).read()
            elif nm.endswith("genes.csv") or nm.endswith("features.tsv"):
                genes_b = tf.extractfile(m).read()
            elif nm.endswith("barcodes.csv") or nm.endswith("barcodes.tsv"):
                bar_b = tf.extractfile(m).read()
            elif nm.endswith("tissue_positions_list.csv"):
                pos_b = tf.extractfile(m).read()
    assert mtx_b and genes_b and bar_b, f"Missing files in {key}"
    barcodes, mat, totals, n_genes_det, matched = parse_mtx_panel(mtx_b, genes_b, bar_b, panel_map)

    # Save compact npz (genes x spots as compressed sparse!)
    sp_mat = sparse.csr_matrix(mat)
    np.savez_compressed(
        out_npz,
        slide_id=norm_slide,
        barcodes=np.array(barcodes, dtype=str),
        panel=np.array(PANEL, dtype=str),
        data=sp_mat.data,
        indices=sp_mat.indices,
        indptr=sp_mat.indptr,
        shape=np.array(sp_mat.shape),
        totals=totals.astype(np.float64),
        n_genes_det=n_genes_det.astype(np.int32),
        matched_genes=matched,
        source_md5=expected_md5,
    )
    # Remove raw tarball to keep ExtUSB free!
    tar_path.unlink(missing_ok=True)
    return f"OK {norm_slide}: {len(barcodes)} spots, {matched}/{len(PANEL)} genes, totalUMI={int(totals.sum())}"


def main():
    zmeta = json.loads(ZENODO_META.read_text())
    items = []
    for f in zmeta["files"]:
        k = f["key"]
        if k.startswith("V") and k.endswith(".tar.gz"):
            items.append((k, f["links"]["self"], f["checksum"], int(f["size"])))
    items.sort()
    print(f"Processing {len(items)} Kong Visium slides (total raw {sum(x[3] for x in items)/1e6:.1f} MB)...", flush=True)

    with ThreadPoolExecutor(max_workers=3) as ex:
        for res in ex.map(process_slide, items):
            print(res, flush=True)

    # Join all 20 slides to Supp Table 6 spot metadata!
    df_sl, df_sp = load_kong_metadata()
    slide_to_short = dict(zip(df_sl["Visium Slide ID"], df_sl["Shorthand_ID"]))
    slide_to_cat = dict(zip(df_sl["Visium Slide ID"], df_sl["General Categorization"]))
    slide_to_lbl = dict(zip(df_sl["Visium Slide ID"], df_sl["Disease Label"]))
    slide_to_pat = dict(zip(df_sl["Visium Slide ID"], df_sl["Patient_ID"]))

    meta_parts = []
    mat_parts = []
    for npz_p in sorted(CACHE_DIR.glob("kong_visium_V*.npz")):
        d = np.load(npz_p, allow_pickle=False)
        sid = str(d["slide_id"])
        bc = [b.split("-")[0] for b in d["barcodes"].tolist()]
        m = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"]))
        short = slide_to_short[sid]
        df_sub = pd.DataFrame({
            "slide_id": sid,
            "Shorthand_ID": short,
            "Patient_ID": slide_to_pat[sid],
            "Disease_Label": slide_to_lbl[sid],
            "Histology": slide_to_cat[sid],
            "Barcode": bc,
            "nUMI_mtx": d["totals"],
            "nGene_mtx": d["n_genes_det"],
        })
        meta_parts.append(df_sub)
        mat_parts.append(m)

    all_meta = pd.concat(meta_parts, ignore_index=True)
    all_mat = sparse.hstack(mat_parts, format="csr")
    merged = all_meta.merge(
        df_sp[["Barcode", "Shorthand_ID", "Region", "Cluster", "nUMI", "nGene"]],
        on=["Shorthand_ID", "Barcode"],
        how="left",
    )
    in_meta = merged["Region"].notna().values
    print(f"Total matrix spots: {len(merged)} | Matched Supp Table 6: {int(in_meta.sum())} (expected 58815)", flush=True)
    # Check nUMI agreement on matched spots
    chk = merged[in_meta]
    exact = (chk["nUMI_mtx"] == chk["nUMI"]).mean()
    print(f"Exact nUMI match on annotated spots: {exact:.4%}", flush=True)
    print("Regions:", merged.loc[in_meta, "Region"].value_counts().to_dict(), flush=True)
    print("Clusters:", merged.loc[in_meta, "Cluster"].value_counts().to_dict(), flush=True)

    # Save ONLY annotated spots into final unified file
    merged_ann = merged[in_meta].reset_index(drop=True)
    mat_ann = all_mat[:, in_meta].tocsr()
    merged_ann.to_parquet(CACHE_DIR / "kong_visium_spots.parquet", index=False)
    np.savez_compressed(
        CACHE_DIR / "kong_visium_panel.npz",
        panel=np.array(PANEL, dtype=str),
        data=mat_ann.data,
        indices=mat_ann.indices,
        indptr=mat_ann.indptr,
        shape=np.array(mat_ann.shape),
        totals=merged_ann["nUMI_mtx"].to_numpy(),
    )
    # Clean per-slide intermediates
    for npz_p in CACHE_DIR.glob("kong_visium_V*.npz"):
        npz_p.unlink()
    print("SAVED unified kong_visium_spots.parquet & kong_visium_panel.npz", flush=True)


if __name__ == "__main__":
    main()
