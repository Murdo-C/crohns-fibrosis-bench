# Crohn's Disease Fibrosis Specificity & Independent Replication Benchmark

**Author:** Murdo Connochie (ORCID: [0009-0003-7793-8216](https://orcid.org/0009-0003-7793-8216)), Independent Researcher, Toronto, Canada  
**Wave:** Wave 6 Priority #2 ($0 budget, 100% open public data)  
**Full Report:** [`reports/BENCHMARK_REPORT.md`](./reports/BENCHMARK_REPORT.md)

## Key Result

Across a locked **296-gene** pre-specified panel (**`294 / 296`** with complete coverage across all required gates after GRCh37.75/alias mapping; `2` genuinely incomplete: `IL36B` absent in `Kong scRNA`, `PECAM1` absent in `MSCCR` GRCh37.75), evaluated across **3 independent surgical stricturing cohorts** (`Kong scRNA`, `E-MTAB-11792`, `E-MTAB-12788`), **Oxford `GSE284230` multi-phenotype stromal scRNA**, **2 spatial Visium atlases** (`Kong` 58,815 spots + `Oxford` 14,091 spots), **7 open mucosal ulceration/inflammation controls** (`MSCCR`, `TAURUS`, `GSE234736`, `GSE16879`, `GSE112366`, `GSE207022`, `E-MTAB-7914`), `GSE259353`, `GSE192786`, `GSE99816`, `GSE66207`, the Jan 2026 *Nature* GLIS3 bidirectional CRISPR screen, 3 `IBDVerse` fibroblast eQTL maps (`0/164` tested panel genes at BH FDR `< 0.10`), and the verified **421-trial** Crohn's ledger (**11** stricturing primary trials):

- **Apparent stricture specificity is fragile to defensible analytical choices (`0` vs `1` gene out of `294` complete):**
  - Preserving original thresholds (`Kong bal6 >=5/6`, `E-MTAB-12788 >=7/8`, `Oxford strict_fibro >=2/3 & >Infl`, `MSCCR UC Nancy 4 < 0.50`; plus 6-gate adding `E-MTAB-11792 3/3` and `E-MTAB-12788 adj_infl > 0.50`): biopsy-weighted `MSCCR UC` gives **`0/294`** (unstratified) or **`1/294` [`GLIS3`] on 4-gate / `0/294` on 6-gate** (Colon+Rectum).
  - Switching `MSCCR UC` to **donor-weighted Colon+Rectum (`8 vs 131`)** or **donor-disjoint Colon+Rectum (`8 vs 129`, excluding overlapping ulcer donors from controls)** moves `TAGLN` from **`+0.531` to `+0.464` / `+0.485`** (and `-0.123` in Rectum-only, `+0.165` in Rectum+Sigmoid), flipping the strict 6-gate result from **`0/294` to `1/294` (`TAGLN`)** because normal Rectum has `+1.0` log2 CPM higher baseline `TAGLN` than proximal colon.
  - Yet five equally reasonable perturbations (Oxford `broad_fibro`, Oxford `HTO margin >= 2.0`, requiring `Oxford Stricturing > Fistulating`, `E-MTAB-12788` smooth-muscle adjustment `adj_smc > 0.50`, or `E-MTAB-11792` whole-digest) immediately return the strict 6-gate count back to **`0/294`**, Kong Visium exact `"Chronic changes, early stricture"` (`143371.F`) puts `TAGLN` at `+0.50` in ulcer, and leakage-free `MSCCR` Colon Nancy-4 leave-one-donor-out swings `TAGLN` across `[+0.221, +0.710]` (`5/8` pass).
- **What IS stable across every specification and threshold up to `< 1.00`:** All 14 canonical ECM/fibroblast-activation replicators (`CTHRC1`, `FAP`, `TWIST1`, `COL3A1`, `COL1A2`, `COL6A1`, `COL6A3`, `MXRA5`, `LUM`, `VCAN`, `BGN`, `PDGFRB`, `COL5A2`, `CHI3L1`) also rise sharply in ulcerated Ulcerative Colitis mucosa in `MSCCR` (`+1.42` to `+4.51` donor-weighted; `+1.45` to `+4.58` biopsy-weighted).
- **Three concrete forensic metadata/data catches** are documented and verified: `GSE192786` (near-zero epithelial/immune/endothelial/smooth-muscle markers vs high mesenchymal/ECM markers despite `"CD Intestinal biopsy"` labels), Kong Supp Table 6 (`144371.F -> 143371.F` typo and `110201.A <-> 110201.F` swap repaired to `58,815/58,815 = 100.000000%` exact `nUMI` match), and `GSE259353` (scale-fragile ECM inversion, 40.2x depth spread, batch skew, GEO summary B2/B3 label typo).

## Figures

- [`figures/fig1_specificity_and_fragility.png`](./figures/fig1_specificity_and_fragility.png): Surgical stricturing vs UC ulceration + 16-specification fragility chart (`294/296` complete).
- [`figures/fig2_tagln_anatomy_and_lodo.png`](./figures/fig2_tagln_anatomy_and_lodo.png): MSCCR anatomical baseline mechanism for `TAGLN` + leakage-free leave-one-donor-out distributions.
- [`figures/fig3_forensic_data_catches.png`](./figures/fig3_forensic_data_catches.png): `GSE192786` lineage profile, Kong Table 6 slide-swap repair, and `GSE259353` scale fragility.
- [`figures/fig4_genetics_and_421_trials.png`](./figures/fig4_genetics_and_421_trials.png): Jan 2026 CRISPR observed negative skew, `IBDVerse` eQTL 80% power curve (`0/164` tested), and 421-trial stricturing exclusions.

## Repository Layout

- `src/paths.py`: Portable path resolution with env overrides (`CROHNS_DATA_DIR`, `CROHNS_OUT_DIR`, `CROHNS_FIG_DIR`, `CROHNS_LEDGER_CSV`).
- `src/xlsx_utils.py`: Self-contained stdlib XLSX reader (zero external repo or package dependencies).
- `src/gene_panel.py`: Locked 296-gene panel (written prior to extracting scRNA/spatial cohorts).
- `src/extract_kong_scrna_panel.py`, `src/extract_kong_visium.py`, `src/extract_oxford_stromal.py`, `src/analyze_oxford_visium.py`: Upstream raw-to-compact-cache extractors (raw Visium archives pruned after cache generation).
- `src/analyze_bulk_and_controls.py` & `src/analyze_controls_extra.py`: Self-contained bulk replication (with GRCh37.75 + `CTGF -> CCN2` mapping) and 7 inflammatory/ulceration controls (biopsy-weighted, donor-weighted, donor-disjoint, and anatomically matched MSCCR).
- `src/analyze_kong_scrna_and_oxford.py`: Kong paired/subtype-balanced (`200` hypergeometric resamples) and Oxford paired multi-phenotype comparisons.
- `src/analyze_kong_visium_layers.py`: Kong Visium anatomical layer localization using exact verbatim slide histology labels (offline replay from verified `58,815/58,815` repaired cache; `--refetch` rebuilds the 3 repaired Zenodo slides).
- `src/analyze_emtab11792.py`: Independent RLH/QMUL full-thickness surgical scRNA-seq (`3` paired + `2` unpaired, with `CTGF -> CCN2` mapping across 2019/2021 CellRanger refs).
- `src/analyze_stage3_genetics_trials.py`: GLIS3 CRISPR screen (`glis4.xlsx`), `IBDVerse` eQTLs (`0/164` tested), and 421-trial ledger integration.
- `src/build_master_matrix.py`: Builds unified `results/master_296gene_benchmark.csv` (`296` genes, exact `294/296` complete-gate flags).
- `src/analyze_sensitivity.py`: Donor weighting, donor-disjoint controls, anatomical matching, perturbations, threshold sweep (`0.25..1.00`), and leakage-free Leave-One-Donor-Out (LODO) across all 5 gate cohorts.
- `src/make_figures.py`: Generates all 4 figures (`.png` + `.svg`) directly from `results/`.
- `src/replay_all.py`: Cache-assisted offline rebuild of 30 result tables, all 4 figures, and 18 invariants (reuses pre-extracted Oxford Visium table via `--seed-oxford-visium` when raw Visium zips are pruned).
- `tests/test_invariants.py`: `18` deterministic invariant, Table 2A cross-check, spatial, portability, sensitivity regression, anti-leakage, zero-em-dash, and disk-hygiene tests (requires local `cache/` and `tmp/` directories).

## Verification & Cache-Assisted Rebuild

Distinguish two verification modes:

1. **Snapshot verification (zero external data):** All 31 result tables in `results/` and 4 figures in `figures/` are committed to this repository and can be checked directly with Python's standard library (no external datasets or packages required).
2. **Cache-assisted local rebuild (requires local datasets + prepared caches):**
   - **Environment:** Python 3.13+ (`/Volumes/ExtUSB/wave6-crohns-fibrosis/.venv/bin/python`) with `numpy`, `pandas`, `scipy`, `pyarrow`, `matplotlib`, and `requests`. No external Python modules outside `src/` are imported.
   - **External inputs (configured via `src/paths.py` env overrides):**
     - `CROHNS_DATA_DIR` (`/Volumes/ExtUSB/wave6-crohns-fibrosis/`): raw bulk/scRNA files (`e-mtab-12788`, `e-mtab-11792`, `gse259353`, `gse192786`, `gse99816`, `gse66207`) and prepared panel caches in `cache/` (`kong_scrna_*`, repaired `kong_visium_*_repaired.*`, `oxford_stromal_*`, `oxford_visium_spots.parquet`, `emtab11792_*`, `msccr_*`).
     - `CROHNS_PILOT_DIR` (`/Volumes/ExtUSB/wave6-pilots/`): read-only data files (`crohn/cell_metadata.parquet`, `data/tables.xlsx`, `data/glis4.xlsx`, `data/QTD000806`, `QTD000814`, `QTD000816`).
     - `CROHNS_W5_DIR` (`/Volumes/ExtUSB/wave5-crohns/biologic-bench/`): `MSCCR` (`GSE193677`), `TAURUS`, `GSE234736`, `GSE16879`, `GSE112366`, `GSE207022`, and `E-MTAB-7914`.
     - `CROHNS_LEDGER_CSV` (`../crohns-trial-ledger/data/crohns_trial_ledger_master.csv`): separate 421-trial Crohn's ledger.
   - **Upstream cache preparation (only if rebuilding `cache/` from raw archives):** Run `src/extract_kong_scrna_panel.py`, `src/extract_kong_visium.py`, `src/analyze_kong_visium_layers.py --refetch`, `src/extract_oxford_stromal.py`, and `src/analyze_oxford_visium.py` (note: raw Visium tar/zip archives were pruned after extraction).
   - **Cache-assisted rebuild command:** `src/replay_all.py` regenerates 30 of the 31 result tables and all 4 figures from disk caches + raw bulk/scRNA, while reusing the committed `results/spatial_oxford_visium_6slides_296genes.csv` (verified against independent 6-archive extraction) when writing to a fresh output directory via `--seed-oxford-visium`:

```bash
PY=/Volumes/ExtUSB/wave6-crohns-fibrosis/.venv/bin/python
$PY src/replay_all.py

# Clean-room rebuild into a fresh output directory:
# CROHNS_OUT_DIR=/tmp/out CROHNS_FIG_DIR=/tmp/fig \
#   $PY src/replay_all.py --seed-oxford-visium results/spatial_oxford_visium_6slides_296genes.csv
```

*Note: Strictly computational research and benchmarking; nothing here constitutes medical advice.*
