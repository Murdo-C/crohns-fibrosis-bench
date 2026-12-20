"""Expand Kong scRNA (Zenodo 14509802 sco.rds) from 8 pilot genes to full 296-gene pre-specified panel.

Decompresses sco.rds transiently to /Volumes/ExtUSB/wave6-crohns-fibrosis/tmp/sco.xdr (12.2 GB),
verifies exact identity against Codex's verified cell_counts.npz (all 8 pilot genes, all 347,017 cells),
saves:
  1. kong_scrna_fibro_cells_panel.npz  (296 genes x 9,010 fibroblast cells — for exact subtype/depth resampling!)
  2. kong_scrna_pseudobulk_panel.npz   (296 genes x (sampleid, annotation2) pseudobulk sums + n_cells + total_nUMI!)
and immediately deletes the temporary 12.2 GB sco.xdr file.
"""
import gzip
import hashlib
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gene_panel import all_panel_genes
from paths import CACHE_DIR, PILOT_CROHN, TMP_DIR

PILOT_ROOT = PILOT_CROHN
SCO_RDS = PILOT_ROOT / "sco.rds"
TMP_XDR = TMP_DIR / "sco.xdr"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
TMP_XDR.parent.mkdir(parents=True, exist_ok=True)

PANEL = all_panel_genes()
NNZ = 425893085
EXPECTED_SHA256 = "c5fe4cedbcfa53f12b7cdb79582b503d6d343e6c6ad807daac22e55307147994"


def main():
    # 1. Verify sco.rds SHA-256 against Codex's extract.log
    print("Verifying sco.rds SHA-256...", flush=True)
    sha = hashlib.file_digest(SCO_RDS.open("rb"), "sha256").hexdigest()
    assert sha == EXPECTED_SHA256, f"SHA mismatch: {sha}"
    print(f"sco.rds SHA-256 OK ({sha[:16]}...)", flush=True)

    # 2. Decompress transiently to /Volumes/ExtUSB/wave6-crohns-fibrosis/tmp/sco.xdr
    try:
        print("Decompressing sco.rds to tmp/sco.xdr...", flush=True)
        part = TMP_XDR.with_suffix(".partial")
        with gzip.open(SCO_RDS, "rb") as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst, 4 * 1024**2)
        part.rename(TMP_XDR)
        assert TMP_XDR.stat().st_size == 12202863151, f"Unexpected size {TMP_XDR.stat().st_size}"

        # 3. Parse XDR headers using Codex's verified offsets
        idx = 69
        jdx = idx + 4 * NNZ + 25
        with TMP_XDR.open("rb") as stream:
            def read(loc, n):
                stream.seek(loc)
                return stream.read(n)
            for off, s in [(idx, b"i"), (jdx, b"j")]:
                assert read(off - 9, 9) == s + struct.pack(">ii", 13, NNZ)
            off = jdx + 4 * NNZ
            b = read(off, 14000000)
            assert b[16:19] == b"Dim"
            n_genes, n_cells = struct.unpack_from(">ii", b, 27)
            assert (n_genes, n_cells) == (33551, 347017)
            pos = b.index(b"Dimnames") + 8
            assert struct.unpack_from(">ii", b, pos) == (19, 2)
            pos += 8

            def stringvec(k):
                nonlocal pos
                assert struct.unpack_from(">ii", b, pos) == (16, k)
                pos += 8
                names = []
                for _ in range(k):
                    tp, z = struct.unpack_from(">ii", b, pos)
                    assert tp & 255 == 9 and z > 0
                    pos += 8
                    names.append(b[pos:pos + z].decode())
                    pos += z
                return names

            labels = stringvec(n_genes)
            cells = stringvec(n_cells)
            assert len(set(cells)) == n_cells
            xdx = off + pos + 25
            assert read(xdx - 9, 9) == b"x" + struct.pack(">ii", 14, NNZ)
            assert b"dgTMatrix" in read(xdx + 8 * NNZ, 100)

        # Load metadata and verify exact cell order
        md = pd.read_parquet(PILOT_ROOT / "cell_metadata.parquet")
        assert np.array_equal(np.array(cells, dtype=str), md["cell"].to_numpy().astype(str))
        # Build (sampleid, annotation2) group codes for pseudobulk across ALL cell types
        grp_keys = (md["sampleid"].astype(str) + "|||" + md["annotation2"].astype(str)).to_numpy()
        uniq_grps, cell_grp = np.unique(grp_keys, return_inverse=True)
        n_grps = len(uniq_grps)
        grp_ncells = np.bincount(cell_grp, minlength=n_grps)

        # Fibroblast cell mask (same exact rule as Codex pilot: str.contains('fibro', case=False))
        fibro_mask = md["annotation2"].str.contains("fibro", case=False).to_numpy()
        fibro_idx = np.flatnonzero(fibro_mask)
        fibro_pos = np.full(n_cells, -1, dtype=np.int32)
        fibro_pos[fibro_idx] = np.arange(len(fibro_idx), dtype=np.int32)
        print(f"Found {len(fibro_idx)} fibroblast cells across {n_grps} (sampleid, annotation2) groups.", flush=True)

        # Map panel genes
        present_genes = [g for g in PANEL if g in labels]
        missing_genes = [g for g in PANEL if g not in labels]
        assert all(labels.count(g) == 1 for g in present_genes)
        print(f"Panel matched: {len(present_genes)}/{len(PANEL)}; missing: {missing_genes}", flush=True)
        lookup = np.full(n_genes, -1, dtype=np.int32)
        for p_i, g in enumerate(present_genes):
            lookup[labels.index(g)] = p_i

        # Also map the 8 pilot genes for exact cross-check vs cell_counts.npz
        pilot_npz = np.load(PILOT_ROOT / "cell_counts.npz")
        pilot_names = list(map(str, pilot_npz["names"]))
        pilot_pidx = [present_genes.index(g) for g in pilot_names]

        I = np.memmap(TMP_XDR, dtype=">i4", mode="r", offset=idx, shape=(NNZ,))
        J = np.memmap(TMP_XDR, dtype=">i4", mode="r", offset=jdx, shape=(NNZ,))
        V = np.memmap(TMP_XDR, dtype=">f8", mode="r", offset=xdx, shape=(NNZ,))

        totals = np.zeros(n_cells, dtype=np.float64)
        pb_counts = np.zeros((len(present_genes), n_grps), dtype=np.float64)
        fib_counts = np.zeros((len(present_genes), len(fibro_idx)), dtype=np.float32)

        step = 5_000_000
        for z in range(0, NNZ, step):
            i = I[z:z + step].astype("i4")
            j = J[z:z + step].astype("i4")
            x = V[z:z + step].astype("f8")
            totals += np.bincount(j, weights=x, minlength=n_cells)
            y = lookup[i]
            hit = y >= 0
            if hit.any():
                yh, jh, xh = y[hit], j[hit], x[hit]
                np.add.at(pb_counts, (yh, cell_grp[jh]), xh)
                fp = fibro_pos[jh]
                fhit = fp >= 0
                if fhit.any():
                    np.add.at(fib_counts, (yh[fhit], fp[fhit]), xh[fhit].astype(np.float32))
            if z % 100_000_000 == 0:
                print(f"  progress {z:,}/{NNZ:,}", flush=True)

        assert np.array_equal(totals, md["nUMI"].to_numpy()), "nUMI mismatch!"
        # Exact cross-check against Codex's pilot cell_counts.npz for all 8 genes in fibro cells!
        pilot_ref_fib = pilot_npz["counts"][:, fibro_idx].astype(np.float32)
        our_ref_fib = fib_counts[pilot_pidx, :]
        max_diff = np.abs(pilot_ref_fib - our_ref_fib).max()
        assert max_diff == 0.0, f"Mismatch vs Codex pilot cell_counts.npz: max_diff={max_diff}"
        print("EXACT ZERO-DIFF CROSS-CHECK PASSED vs Codex cell_counts.npz across all 8 genes x 9,010 fibroblasts!", flush=True)

        grp_totals = np.bincount(cell_grp, weights=totals, minlength=n_grps)
        fib_sp = sparse.csr_matrix(fib_counts)
        np.savez_compressed(
            CACHE_DIR / "kong_scrna_fibro_cells_panel.npz",
            genes=np.array(present_genes, dtype=str),
            missing_genes=np.array(missing_genes, dtype=str),
            cells=md["cell"].to_numpy()[fibro_idx].astype(str),
            totals=totals[fibro_idx],
            data=fib_sp.data,
            indices=fib_sp.indices,
            indptr=fib_sp.indptr,
            shape=np.array(fib_sp.shape),
        )
        np.savez_compressed(
            CACHE_DIR / "kong_scrna_pseudobulk_panel.npz",
            genes=np.array(present_genes, dtype=str),
            missing_genes=np.array(missing_genes, dtype=str),
            groups=uniq_grps.astype(str),
            n_cells=grp_ncells.astype(np.int32),
            totals=grp_totals,
            counts=pb_counts,
        )
        print("SAVED kong_scrna_fibro_cells_panel.npz & kong_scrna_pseudobulk_panel.npz", flush=True)
    finally:
        # Always remove 12.2 GB temp file!
        if TMP_XDR.exists():
            TMP_XDR.unlink()
            print("Removed tmp/sco.xdr", flush=True)
        part = TMP_XDR.with_suffix(".partial")
        if part.exists():
            part.unlink()


if __name__ == "__main__":
    main()
