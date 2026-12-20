"""Stage 3: Integrate GLIS3 bidirectional CRISPR screen, IBDVerse fibroblast eQTLs, and 421-trial Crohn's ledger.

Reads strictly from read-only references (configured via src/paths.py):
  - glis4.xlsx (Nature 2026, s41586-025-09907-x)
  - QTD000806, QTD000814, QTD000816 (IBDVerse eQTL Catalogue r8)
  - crohns-trial-ledger/data/crohns_trial_ledger_master.csv (421 trials)
  - src/gene_panel.py (locked 296-gene panel)
"""
import gzip
import json
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gene_panel import all_panel_genes, gene_to_group
from paths import LEDGER_CSV, OUT_DIR, PILOT_DATA
from analyze_bulk_and_controls import build_ens2sym

DATA_DIR = PILOT_DATA
OUT_DIR.mkdir(parents=True, exist_ok=True)


def bh_fdr(pvals) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    out = np.full_like(pvals, np.nan, dtype=float)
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


def parse_glis4(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Explicitly parse side-by-side CRISPRko (A..E) and CRISPRa (G..K) blocks from glis4.xlsx."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root_s = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root_s.findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
        root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        raw_rows = []
        for row in root.findall(".//m:sheetData/m:row", ns):
            rd = {}
            for c in row.findall("m:c", ns):
                col = "".join(ch for ch in c.attrib["r"] if ch.isalpha())
                t = c.attrib.get("t")
                v_el = c.find("m:v", ns)
                is_el = c.find("m:is", ns)
                if v_el is not None:
                    val = shared[int(v_el.text)] if t == "s" else v_el.text
                elif is_el is not None:
                    val = "".join(x.text or "" for x in is_el.findall(".//m:t", ns))
                else:
                    val = None
                rd[col] = val
            raw_rows.append(rd)
    assert raw_rows[0].get("A") == "CRISPRko gene" and raw_rows[0].get("G") == "CRISPRa gene"
    ko_df = pd.DataFrame([
        {"gene": r.get("A"), "ko_stars": r.get("B"), "ko_avg_stars": r.get("C"), "ko_p": r.get("D"), "ko_mean_logfc": r.get("E")}
        for r in raw_rows[1:] if r.get("A") is not None
    ])
    act_df = pd.DataFrame([
        {"gene": r.get("G"), "act_stars": r.get("H"), "act_avg_stars": r.get("I"), "act_p": r.get("J"), "act_mean_logfc": r.get("K")}
        for r in raw_rows[1:] if r.get("G") is not None
    ])
    for col in ["ko_stars", "ko_avg_stars", "ko_p", "ko_mean_logfc"]:
        ko_df[col] = pd.to_numeric(ko_df[col], errors="coerce")
    for col in ["act_stars", "act_avg_stars", "act_p", "act_mean_logfc"]:
        act_df[col] = pd.to_numeric(act_df[col], errors="coerce")
    ko_df["ko_fdr_all"] = bh_fdr(ko_df["ko_p"])
    act_df["act_fdr_all"] = bh_fdr(act_df["act_p"])
    ko_df["ko_rank_by_p"] = ko_df["ko_p"].rank(method="min")
    act_df["act_rank_by_p"] = act_df["act_p"].rank(method="min")
    assert len(ko_df) == 10326 and len(act_df) == 12077, f"Counts mismatch: KO={len(ko_df)}, A={len(act_df)}"
    return ko_df, act_df


def read_qtd(path: Path, ens2sym: dict) -> pd.DataFrame:
    raw = path.read_bytes()
    if raw[:4] == b"PAR1":
        df = pd.read_parquet(path)
    else:
        opener = gzip.open if raw[:2] == b"\x1f\x8b" else open
        with opener(path, "rt", errors="replace") as f:
            df = pd.read_csv(f, sep="\t", low_memory=False)
    id_col = next(c for c in ["gene_id", "molecular_trait_id", "phenotype_id"] if c in df.columns)
    df["ens_base"] = df[id_col].astype(str).str.split(".").str[0]
    df["gene"] = df["gene_name"].astype(str) if "gene_name" in df.columns else df["ens_base"].map(ens2sym)
    for numc in ["p_beta", "p_perm", "p_nominal", "beta", "se", "qvalue", "r2"]:
        if numc in df.columns:
            df[numc] = pd.to_numeric(df[numc], errors="coerce")
    if "p_beta" in df.columns:
        df["p_beta_bh_all"] = bh_fdr(df["p_beta"])
    return df


def main():
    panel = all_panel_genes()
    g2grp = gene_to_group()

    ens2sym = build_ens2sym()

    # 1. GLIS3 Nature 2026 bidirectional CRISPR screen
    ko_df, act_df = parse_glis4(DATA_DIR / "glis4.xlsx")
    ko_sig = ko_df[ko_df["ko_fdr_all"] < 0.05].sort_values("ko_p")["gene"].tolist()
    act_sig = act_df[act_df["act_fdr_all"] < 0.05].sort_values("act_p")["gene"].tolist()
    ko_neg_pct = 100.0 * (ko_df["ko_mean_logfc"] < 0).mean()
    act_neg_pct = 100.0 * (act_df["act_mean_logfc"] < 0).mean()
    print(f"GLIS3 screen parsed cleanly: KO={len(ko_df)} (FDR<0.05: {len(ko_sig)} {ko_sig}; neg_logFC={ko_neg_pct:.1f}%), Act={len(act_df)} (FDR<0.05: {len(act_sig)} {act_sig}; neg_logFC={act_neg_pct:.1f}%)", flush=True)
    ko_dedup = ko_df.sort_values("ko_p").drop_duplicates("gene")
    act_dedup = act_df.sort_values("act_p").drop_duplicates("gene")
    crispr_panel = pd.DataFrame({"gene": panel, "group": [g2grp[g] for g in panel]})
    crispr_panel = crispr_panel.merge(ko_dedup, on="gene", how="left").merge(act_dedup, on="gene", how="left")
    crispr_panel["ko_fdr_panel"] = bh_fdr(crispr_panel["ko_p"])
    crispr_panel["act_fdr_panel"] = bh_fdr(crispr_panel["act_p"])
    crispr_panel.to_csv(OUT_DIR / "stage3_glis3_crispr_panel.csv", index=False)

    both = ko_dedup.merge(act_dedup, on="gene", how="inner")
    both["combined_p_prod"] = both["ko_p"].clip(lower=1e-12) * both["act_p"].clip(lower=1e-12)
    both.sort_values("combined_p_prod").head(30).to_csv(OUT_DIR / "stage3_glis3_top30_bidirectional.csv", index=False)

    # 2. IBDVerse fibroblast eQTLs (CPM n=131, ADAMDEC1 n=90, ADGRL3 n=50)
    qtd_info = {
        "QTD000806": ("IBDVerse_CPM_fibro", 131),
        "QTD000814": ("IBDVerse_ADAMDEC1_fibro", 90),
        "QTD000816": ("IBDVerse_ADGRL3_fibro", 50),
    }
    qtd_dfs = {}
    eqtl_summary = []
    panel_set = set(panel)
    for qid, (label, n_donors) in qtd_info.items():
        qdf = read_qtd(DATA_DIR / qid, ens2sym)
        qtd_dfs[qid] = qdf
        q_panel = qdf[qdf["gene"].isin(panel_set)]
        # Exact F/Wald 80% power R^2 approximation (chi2 NCP: 7.849 at alpha=0.05; 23.983 at alpha=5e-5)
        eqtl_summary.append({
            "dataset_id": qid,
            "cell_state": label,
            "n_donors": n_donors,
            "n_egenes_tested": int(len(qdf)),
            "n_panel_tested": int(q_panel["gene"].nunique()),
            "n_panel_bh_lt010": int((q_panel.groupby("gene")["p_beta_bh_all"].min() < 0.10).sum()),
            "n_nom_p_lt_005": int((qdf["p_beta"] < 0.05).sum()),
            "n_bh_fdr_lt_005_all": int((qdf["p_beta_bh_all"] < 0.05).sum()),
            "approx_80pct_power_r2_wald_alpha_005": round(float(7.849 / (n_donors + 7.849)), 3),
            "approx_80pct_power_r2_wald_alpha_5e5": round(float(23.983 / (n_donors + 23.983)), 3),
            "approx_80pct_power_r2_lrt_alpha_5e5": round(float(1 - np.exp(-23.983 / n_donors)), 3),
        })
    pd.DataFrame(eqtl_summary).to_csv(OUT_DIR / "ibdverse_eqtl_power_summary.csv", index=False)
    print("\n=== IBDVerse eQTL Power Summary ===", flush=True)
    print(pd.DataFrame(eqtl_summary).to_string(index=False), flush=True)

    eqtl_rows = []
    for g in panel:
        row = {"gene": g, "group": g2grp[g]}
        for qid in qtd_info:
            qdf = qtd_dfs[qid]
            hits = qdf[qdf["gene"] == g]
            if len(hits) == 0:
                row[f"{qid}_status"] = "absent"
                row[f"{qid}_p_beta"] = np.nan
                row[f"{qid}_beta"] = np.nan
                row[f"{qid}_variant"] = ""
                row[f"{qid}_bh_all"] = np.nan
            else:
                best = hits.sort_values("p_beta").iloc[0]
                row[f"{qid}_status"] = "tested"
                row[f"{qid}_p_beta"] = float(best["p_beta"]) if pd.notna(best["p_beta"]) else np.nan
                row[f"{qid}_beta"] = float(best["beta"]) if "beta" in best and pd.notna(best["beta"]) else np.nan
                row[f"{qid}_variant"] = str(best.get("variant", best.get("variant_id", "")))
                row[f"{qid}_bh_all"] = float(best["p_beta_bh_all"]) if pd.notna(best["p_beta_bh_all"]) else np.nan
        eqtl_rows.append(row)
    eqtl_df = pd.DataFrame(eqtl_rows)
    for qid in qtd_info:
        eqtl_df[f"{qid}_bh_panel"] = bh_fdr(eqtl_df[f"{qid}_p_beta"])
    eqtl_df.to_csv(OUT_DIR / "stage3_ibdverse_eqtls_panel.csv", index=False)

    # 3. Verified 421-trial Crohn's ledger integration
    led = pd.read_csv(LEDGER_CSV)
    assert len(led) == 421 and led["trial_id"].nunique() == 421
    strict_pri = led[led["target_phenotype"] == "Stricturing / Fibrostenosing"].copy()
    assert len(strict_pri) == 11
    tag_strict = led[led["lesion_phenotype_tags"].fillna("").str.contains("STRICTURING", case=False)]
    diff_ids = sorted(set(strict_pri["trial_id"]) ^ set(tag_strict["trial_id"]))
    diff_trial = led[led["trial_id"].isin(diff_ids)]

    scols = [
        "trial_id", "linked_ctis_ids", "acronym", "title", "phase_norm", "overall_status",
        "start_year", "primary_completion_year", "enrollment", "enrollment_type",
        "sponsor_name", "sponsor_class", "canonical_agents", "molecular_targets",
        "mechanism_classes", "modalities", "lesion_phenotype_tags", "why_stopped",
        "true_failure_category", "failure_subcategory", "observed_endpoint_outcome",
        "has_posted_results", "peer_reviewed_primary_published", "pub_id", "evidence_summary",
    ]
    strict_pri[[c for c in scols if c in strict_pri.columns]].sort_values("start_year").to_csv(
        OUT_DIR / "stage3_stricturing_11_trials.csv", index=False
    )

    strict153 = led[led["is_adult_pure_cd_luminal_mod_sev"] == 1]
    modern82 = strict153[strict153["start_year"] >= 2015]
    ledger_summary = {
        "total_trials": int(len(led)),
        "stricturing_primary_phenotype_n": int(len(strict_pri)),
        "stricturing_primary_pct": round(100.0 * len(strict_pri) / len(led), 2),
        "stricturing_primary_actual_enrollment": int(strict_pri.loc[strict_pri["enrollment_type"] == "ACTUAL", "enrollment"].sum()),
        "stricturing_primary_estimated_enrollment": int(strict_pri.loc[strict_pri["enrollment_type"] == "ESTIMATED", "enrollment"].sum()),
        "stricturing_primary_status_counts": strict_pri["overall_status"].value_counts().to_dict(),
        "stricturing_lesion_tag_n": int(len(tag_strict)),
        "tag_vs_primary_diff_ids": diff_trial["trial_id"].tolist(),
        "tag_vs_primary_diff_detail": diff_trial[["trial_id", "title", "lesion_phenotype_tags"]].to_dict(orient="records"),
        "all_421_excludes_stricturing_any_n": int(led["excludes_stricturing_any"].sum()),
        "all_421_excludes_stricturing_broad_n": int(led["excludes_stricturing_broad"].sum()),
        "all_421_stricture_exclusion_scope": led["stricture_exclusion_scope"].value_counts().to_dict(),
        "strict_adult_luminal_n": int(len(strict153)),
        "strict_adult_luminal_excludes_stricturing_any_n": int(strict153["excludes_stricturing_any"].sum()),
        "strict_adult_luminal_excludes_stricturing_broad_n": int(strict153["excludes_stricturing_broad"].sum()),
        "modern_2015_2026_strict_luminal_n": int(len(modern82)),
        "modern_2015_2026_excludes_stricturing_any_n": int(modern82["excludes_stricturing_any"].sum()),
        "modern_2015_2026_excludes_stricturing_broad_n": int(modern82["excludes_stricturing_broad"].sum()),
    }
    (OUT_DIR / "stage3_trial_ledger_summary.json").write_text(json.dumps(ledger_summary, indent=2))
    print("\n=== Ledger Summary ===", json.dumps(ledger_summary, indent=2), flush=True)
    print("\n=== Pilot 8 + key targets in GLIS3 screen ===", flush=True)
    chk = crispr_panel[crispr_panel["gene"].isin(["CTHRC1", "GLIS3", "TWIST1", "POSTN", "IL11", "FAP", "COL1A1", "PDGFRA", "TGFBR1", "SMAD3", "ROCK1", "ROCK2", "IL1RL2", "PPARG", "LRRC15", "THBS2"])]
    print(chk[["gene", "ko_p", "ko_fdr_all", "ko_mean_logfc", "act_p", "act_fdr_all", "act_mean_logfc"]].to_string(index=False), flush=True)
    print("DONE analyze_stage3_genetics_trials.py", flush=True)


if __name__ == "__main__":
    main()
