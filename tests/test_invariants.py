"""Deterministic invariant, sensitivity regression, spatial, portability, anti-leakage, and ledger test suite."""
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paths import CACHE_DIR as CACHE, OUT_DIR as RES, TMP_DIR


def test_panel_and_master_integrity():
    m = pd.read_csv(RES / "master_296gene_benchmark.csv")
    assert len(m) == 296, f"Expected 296 panel genes, got {len(m)}"
    assert m["gene"].nunique() == 296, "Duplicate gene in master table"
    for g in ["CTHRC1", "GLIS3", "TWIST1", "POSTN", "IL11", "FAP", "COL1A1", "PDGFRA", "TAGLN", "CCN2"]:
        assert g in set(m["gene"]), f"Missing key gene {g}"


def test_exact_gate_coverage_294_of_296():
    m = pd.read_csv(RES / "master_296gene_benchmark.csv").set_index("gene")
    assert int(m["complete_4gate_coverage"].sum()) == 294, "Expected 294/296 complete 4-gate coverage"
    assert int(m["complete_6gate_coverage"].sum()) == 294, "Expected 294/296 complete 6-gate coverage"
    inc = set(m.index[~m["complete_6gate_coverage"].astype(bool)])
    expected_inc = {"IL36B", "PECAM1"}
    assert inc == expected_inc, f"Incomplete gate genes mismatch: {inc} vs {expected_inc}"
    # Verify all 5 recovered genes (CCN2, MMP12, CCL3, CCL4, MRC1) have non-null MSCCR & E-MTAB-12788 coverage
    for g in ["CCN2", "MMP12", "CCL3", "CCL4", "MRC1", "PDGFRA"]:
        assert pd.notna(m.loc[g, "msccr_uc_colon_nancy4"]), f"{g} missing in MSCCR"
        assert pd.notna(m.loc[g, "e12_n_inc"]), f"{g} missing in E-MTAB-12788"


def test_donor_weighting_disjoint_and_anatomical_matching_regression():
    m = pd.read_csv(RES / "master_296gene_benchmark.csv").set_index("gene")
    # TAGLN trajectory across weighting & anatomy: biopsy +0.531 -> donor +0.464 -> disjoint +0.485 -> rectum -0.123
    assert 0.52 < float(m.loc["TAGLN", "msccr_uc_colon_nancy4"]) < 0.54
    assert 0.45 < float(m.loc["TAGLN", "msccr_uc_colon_nancy4_donor"]) < 0.48
    assert 0.47 < float(m.loc["TAGLN", "msccr_uc_colon_nancy4_disjoint"]) < 0.50
    assert float(m.loc["TAGLN", "msccr_uc_rectum_nancy4_donor"]) < 0.0
    assert float(m.loc["TAGLN", "msccr_uc_recsig_nancy4_donor"]) < 0.25

    # Original thresholds preserved, showing exact flip from 0 -> 1 on 6-gate under donor weighting / disjoint / rectum
    assert int(m["passes_all_strict_gates_unstrat"].sum()) == 0
    assert set(m.index[m["passes_all_strict_gates_colon_matched"]]) == {"GLIS3"}
    assert set(m.index[m["passes_all_strict_gates_colon_donor"]]) == {"GLIS3", "TAGLN"}
    assert set(m.index[m["passes_all_strict_gates_colon_disjoint"]]) == {"GLIS3", "TAGLN"}
    assert set(m.index[m["passes_all_strict_gates_rectum"]]) == {"GLIS3", "POSTN", "TAGLN"}
    assert int(m["passes_all_strict_gates_plus_rlh_adj"].sum()) == 0
    assert set(m.index[m["passes_all_strict_gates_plus_rlh_adj_colon_donor"]]) == {"TAGLN"}
    assert set(m.index[m["passes_all_strict_gates_plus_rlh_adj_colon_disjoint"]]) == {"TAGLN"}
    assert set(m.index[m["passes_all_strict_gates_plus_rlh_adj_rectum"]]) == {"TAGLN"}


def test_specification_perturbation_and_fragility_regression():
    sp = pd.read_csv(RES / "sensitivity_specifications.csv").set_index("spec_id")
    assert (sp["n_evaluated"] == 294).all(), "Every specification must report exact n_evaluated=294"
    for sid in [
        "uc_colon_donor", "uc_colon_donor_disjoint", "uc_recsig_donor", "uc_recsig_donor_disjoint",
        "uc_region_stratified", "uc_rectum_only", "cd_colon_donor", "cd_ileum_donor",
    ]:
        assert int(sp.loc[sid, "n_pass_6gate"]) == 1 and sp.loc[sid, "genes_6gate"] == "TAGLN", f"Unexpected 6-gate hit on {sid}"
    for sid in [
        "uc_unstrat_biopsy", "uc_colon_biopsy", "ox_broad_fibro", "ox_strict_margin2",
        "ox_stric_gt_fist", "e12_adj_smc_gt05", "rlh_all_digest", "add_fist_and_smc",
    ]:
        assert int(sp.loc[sid, "n_pass_6gate"]) == 0, f"Expected 0/294 6-gate hits on {sid}, got {sp.loc[sid, 'n_pass_6gate']}"


def test_lodo_no_leakage_and_threshold_sensitivity_regression():
    ld = pd.read_csv(RES / "sensitivity_lodo.csv")
    assert len(ld[ld.cohort == "MSCCR_UC_Colon_Nancy4"]) == 8
    assert len(ld[ld.cohort == "MSCCR_UC_Colon_Nancy4_Disjoint"]) == 8
    assert len(ld[ld.cohort == "MSCCR_UC_Rectum_Nancy4"]) == 6
    assert len(ld[(ld.cohort == "Kong_bal6") & (ld.rule == "kong_ge4of5")]) == 6
    assert len(ld[ld.cohort == "E-MTAB-11792_strict"]) == 3
    assert len(ld[ld.cohort == "E-MTAB-12788_paired"]) == 8
    assert len(ld[(ld.cohort == "Oxford_Stricturing") & (ld.rule == "ox_2of2_and_gt_infl")]) == 3
    assert len(ld[ld.cohort == "Oxford_Inflammatory"]) == 3

    # Verify omitted ulcer donors MSCCR_reGRID_207 & 711 were excluded from Nancy-0 controls (no leakage!)
    ms_lodo = ld[ld.cohort == "MSCCR_UC_Colon_Nancy4"].set_index("dropped_donor")
    assert abs(float(ms_lodo.loc["MSCCR_reGRID_207(Sigmoid)", "TAGLN_val"]) - 0.3517) < 0.002
    assert abs(float(ms_lodo.loc["MSCCR_reGRID_711(Rectum)", "TAGLN_val"]) - 0.5302) < 0.002
    assert int((ms_lodo["n_pass_6gate"] >= 1).sum()) == 5
    ms_disj = ld[ld.cohort == "MSCCR_UC_Colon_Nancy4_Disjoint"]
    assert int((ms_disj["n_pass_6gate"] >= 1).sum()) == 5

    # Verify threshold sweep monotonicity within each (tier, ulcer_control)
    sw = pd.read_csv(RES / "sensitivity_threshold_sweep.csv")
    assert (sw["n_evaluated"] == 294).all()
    for (tier, uctl), grp in sw.groupby(["tier", "ulcer_control"]):
        vals = grp.sort_values("uc_threshold")["n_pass"].to_numpy()
        assert np.all(np.diff(vals) >= 0), f"Non-monotonic threshold sweep for {(tier, uctl)}: {vals}"
    sub6 = sw[(sw.tier == "6gate_original") & (sw.uc_threshold == 1.00)]
    assert (sub6["n_pass"] == 1).all() and (sub6["genes"] == "TAGLN").all()


def test_kong_scrna_matches_codex_pilot():
    kp = pd.read_csv(RES / "scrna_kong_paired_295genes.csv")
    sub = kp[(kp.subset == "all_fibro") & (kp.min_cells == 20)].set_index("gene")
    assert int(sub.loc["CTHRC1", "n_donors"]) == 7
    expected = {"CTHRC1": (3.93, 7), "GLIS3": (2.40, 7), "TWIST1": (2.49, 7), "POSTN": (2.69, 7), "IL11": (1.87, 4), "TAGLN": (1.71, 6)}
    for g, (mu, inc) in expected.items():
        assert abs(float(sub.loc[g, "mean_diff"]) - mu) < 0.02, f"{g} mean mismatch"
        assert int(sub.loc[g, "n_inc"]) == inc, f"{g} inc mismatch"

    kb = pd.read_csv(RES / "scrna_kong_balanced_295genes.csv")
    bs = kb[kb["mode"] == "bal_match_subtypes"].set_index("gene")
    assert int(bs.loc["CTHRC1", "n_donors"]) == 6
    for g in ["CTHRC1", "GLIS3", "TWIST1", "POSTN"]:
        assert int(bs.loc[g, "donors_pos_median"]) == 6, f"{g} balanced donors_pos != 6"


def test_kong_visium_repaired_exact_58815_and_exact_histology():
    obs = pd.read_parquet(CACHE / "kong_visium_spots_repaired.parquet")
    assert len(obs) == 58815, f"Expected 58815 repaired spots, got {len(obs)}"
    assert (obs["nUMI_mtx"] == obs["nUMI"]).all(), "Imperfect nUMI match after repair"
    assert (obs["Shorthand_ID"] == "143371.F").sum() == 1111
    assert (obs["Shorthand_ID"] == "110201.F").sum() == 4019
    assert (obs["Shorthand_ID"] == "110201.A").sum() == 2472
    sc_overlap = {"110201", "110748", "112584", "117351", "143371", "144119"}
    sp_donors = set(obs["Patient_ID"].astype(str))
    assert len(sc_overlap & sp_donors) == 6
    assert (sp_donors - sc_overlap) == {"106392", "111891", "116046", "120359"}

    # Exact histology regression: 143371.F ('Chronic changes, early stricture') = 1111 spots,
    # separate from 120359.F ('Chronic changes vs normal') = 3831 spots!
    sc = json.loads((RES / "spatial_kong_visium_spot_counts.json").read_text())
    assert sc["Hist_Chronic_EarlyStric_F_no110201"] == 1111
    assert sc["Hist_Chronic_vs_Normal_F"] == 3831
    assert sc["Hist_Ulcer_Infl_F"] == 6684
    kv = pd.read_csv(RES / "spatial_kong_visium_layers_296genes.csv").set_index("gene")
    assert abs(float(kv.loc["TAGLN", "Ulcer_minus_ChronicEarlyStric"]) - 0.496) < 0.005
    assert abs(float(kv.loc["POSTN", "Ulcer_minus_ChronicEarlyStric"]) - 0.922) < 0.005


def test_oxford_visium_spatial_outputs_present_and_valid():
    ov_p = RES / "spatial_oxford_visium_6slides_296genes.csv"
    assert ov_p.exists(), "Missing Oxford Visium output spatial_oxford_visium_6slides_296genes.csv"
    ov = pd.read_csv(ov_p).set_index("gene")
    assert len(ov) == 296, f"Expected 296 genes in Oxford Visium, got {len(ov)}"
    for g in ["CTHRC1", "POSTN", "FAP", "COL1A1"]:
        assert float(ov.loc[g, "All_Fistulating"]) > float(ov.loc[g, "All_Stricturing"]), f"Expected Fist > Stric for {g}"
    assert abs(float(ov.loc["GLIS3", "Slide_GI7738_Stricturing"]) - 3.14) < 0.03
    assert abs(float(ov.loc["GLIS3", "Slide_GI7595_Stricturing"]) - 0.72) < 0.03
    ov_obs = pd.read_parquet(CACHE / "oxford_visium_spots.parquet")
    assert len(ov_obs) == 14091 and ov_obs["donor"].nunique() == 6


def test_ledger_exact_421_and_11():
    js = json.loads((RES / "stage3_trial_ledger_summary.json").read_text())
    assert js["total_trials"] == 421
    assert js["stricturing_primary_phenotype_n"] == 11
    assert js["stricturing_lesion_tag_n"] == 11
    assert js["tag_vs_primary_diff_ids"] == []
    st = pd.read_csv(RES / "stage3_stricturing_11_trials.csv")
    assert len(st) == 11 and st["trial_id"].nunique() == 11


def test_glis3_crispr_and_eqtl_counts():
    cp = pd.read_csv(RES / "stage3_glis3_crispr_panel.csv").set_index("gene")
    assert abs(float(cp.loc["GLIS3", "ko_p"]) - 0.0421026) < 1e-4
    assert abs(float(cp.loc["GLIS3", "act_p"]) - 0.0006074) < 1e-4
    assert abs(float(cp.loc["IL11", "act_p"]) - 0.0) < 1e-8
    ep = pd.read_csv(RES / "ibdverse_eqtl_power_summary.csv").set_index("dataset_id")
    assert int(ep.loc["QTD000806", "n_donors"]) == 131
    assert int(ep.loc["QTD000814", "n_donors"]) == 90
    assert int(ep.loc["QTD000816", "n_donors"]) == 50
    assert "n_panel_tested" in ep.columns and (ep["n_panel_tested"] > 130).all()
    assert (ep["n_panel_bh_lt010"] == 0).all()


def test_gse259353_no_nan_in_primary_and_both_scales():
    g = pd.read_csv(RES / "bulk_gse259353_full.csv")
    assert set(g["scale"].unique()) == {"deposited_norm", "raw_log2cpm"}
    assert len(g[g.scale == "deposited_norm"]) == 760
    p = g[(g.scale == "deposited_norm") & (g.gene == "POSTN")].iloc[0]
    assert p["B2_minus_B3o_batch"] < 0 and p["B3s_minus_B3o_batch"] < 0
    assert p["B2_B3o_drop12_max"] < 0 and p["B3s_B3o_drop12_max"] < 0


def test_oxford_run5_excluded_and_pairs_exact():
    qc = pd.read_csv(RES / "oxford_gse284230_donor_qc.csv")
    assert 5 not in set(qc["run"]), "Failed-HTO Run 5 should be excluded from donor QC pairs"
    ox = pd.read_csv(RES / "scrna_oxford_gse284230_paired.csv")
    for phen in ["Stricturing", "Inflammatory", "Fistulating"]:
        sub = ox[(ox["mode"] == "strict_fibro") & (ox.phenotype == phen)]
        assert int(sub["n_pairs"].iloc[0]) == 3


def test_gse16879_on_log2_scale_and_gse99816_collapsed():
    ex = pd.read_csv(RES / "controls_gse234736_gse16879.csv")
    g16 = ex[ex.cohort == "GSE16879"]
    assert g16["effect_unadj"].abs().max() < 12.0, "GSE16879 appears to be on linear scale instead of log2!"
    g99_meta_cols = pd.read_csv(RES / "lineage_purity_comparison.csv")
    g99_fn1 = g99_meta_cols[(g99_meta_cols.cohort == "GSE99816_cultured_fibro") & (g99_meta_cols.gene == "FN1")]["median_cpm_or_norm"].iloc[0]
    assert 500 < g99_fn1 < 20000, f"GSE99816 FN1 out of expected CPM range: {g99_fn1}"


def test_emtab11792_and_msccr_region_matched():
    r = pd.read_csv(RES / "scrna_emtab11792_paired.csv")
    sf = r[r["mode"] == "strict_fibro"].iloc[0]
    assert int(sf["n_paired"]) == 3 and int(sf["n_scd_all"]) == 3 and int(sf["n_nscd_all"]) == 4
    ms = pd.read_csv(RES / "controls_msccr_gse193677.csv")
    assert "mean_cpm_a" in ms.columns and "median_cpm_a" not in ms.columns
    for c in [
        "UC_Colon_Nancy4_vs_Nancy0", "UC_Colon_Nancy4_vs_Nancy0_DonorMean",
        "UC_Colon_Nancy4_vs_Nancy0_DonorDisjoint",
        "UC_RectumSigmoid_Nancy4_vs_Nancy0_DonorMean", "UC_RectumSigmoid_Nancy4_vs_Nancy0_DonorDisjoint",
        "UC_RegionStratified_Nancy4_vs_Nancy0",
        "UC_Rectum_Nancy4_vs_Nancy0_DonorMean", "CD_Ileum_Nancy4_vs_Nancy0_DonorMean",
        "CD_Colon_Nancy4_vs_Nancy0_DonorMean",
    ]:
        assert c in set(ms["contrast"]), f"Missing {c}"


def test_standalone_portability_no_external_code_imports():
    for p in ROOT.glob("src/*.py"):
        txt = p.read_text(errors="replace")
        assert "from metadata import" not in txt, f"External code import in {p}"
        assert "sys.path.insert(0, str(PILOT_CROHN))" not in txt, f"External sys.path in {p}"


def test_no_unintended_secrets_paths_emails_or_correspondence():
    sec_pat = re.compile(r"(AIza[0-9A-Za-z_-]{20}|sk-[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16})")
    email_pat = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    user_pat = re.compile(r"/" + r"Users/[A-Za-z0-9._-]+/")
    files = list(ROOT.glob("src/*.py")) + list(ROOT.glob("tests/*.py")) + list(ROOT.glob("reports/*.md")) + [ROOT / "README.md"]
    assert not any("KONG_TABLE6_NOTE" in p.name for p in ROOT.rglob("*.md")), "Held correspondence should stay outside repo!"
    for p in files:
        txt = p.read_text(errors="replace")
        assert not sec_pat.search(txt), f"Possible secret leaked in {p}"
        assert not user_pat.search(txt), f"Hardcoded home path leaked in {p}"
        if p.suffix == ".md":
            assert not email_pat.search(txt), f"Email leaked in {p}"
            assert "\u2014" not in txt, f"Em-dash found in {p}"
            assert ">99%" not in txt, f"Unsupported '>99%' purity claim found in {p}"
    for p in RES.glob("*.csv"):
        assert not sec_pat.search(p.read_text(errors="replace")), f"Possible secret in {p}"


def test_report_table2a_and_spec_counts_exact():
    """Programmatically verify Table 2A in BENCHMARK_REPORT.md and spec donor counts match CSVs exactly."""
    m = pd.read_csv(RES / "master_296gene_benchmark.csv").set_index("gene")
    ms_n = pd.read_csv(RES / "controls_msccr_gse193677.csv").drop_duplicates("contrast").set_index("contrast")
    sp = pd.read_csv(RES / "sensitivity_specifications.csv").set_index("spec_id")
    assert f"{int(ms_n.loc['UC_RectumSigmoid_Nancy4_vs_Nancy0_DonorMean', 'n_a'])} vs {int(ms_n.loc['UC_RectumSigmoid_Nancy4_vs_Nancy0_DonorMean', 'n_b'])}" in sp.loc["uc_recsig_donor", "description"]

    txt = (ROOT / "reports/BENCHMARK_REPORT.md").read_text()
    assert "8 vs 92" in txt and "8 vs 91" not in txt, "Stale 8 vs 91 denominator in BENCHMARK_REPORT.md"
    assert "294 / 296" in txt and "289 / 296" not in txt, "Stale 289/296 denominator in BENCHMARK_REPORT.md"

    def s(x):
        return f"{x:+.2f}"

    genes = ["CTHRC1", "GLIS3", "TWIST1", "POSTN", "IL11", "FAP", "COL1A1", "PDGFRA", "TAGLN", "ACTA2", "IL4R", "TUBB3", "ZNF281", "IL1RL2"]
    for g in genes:
        r = m.loc[g]
        expected_row = (
            f"| **`{g}`** | {s(r.kong_sc7_mean)} ({int(r.kong_sc7_inc)}/7; bal {int(r.kong_bal6_pos)}/6)"
            f" | {s(r.rlh_stric_fibro_mean)} ({int(r.rlh_stric_fibro_inc)}/3; {s(r.rlh_stric_all4v4)})"
            f" | {s(r.e12_unadj_mean)} ({int(r.e12_n_inc)}/8)"
            f" | {s(r.e12_adj_infl)} ({r.e12_adj_infl_se:.2f}, {r.e12_adj_infl_p:.3f})"
            f" | {s(r.e12_adj_mac)} | {s(r.e12_adj_epi)} | {s(r.e12_adj_smc)}"
            f" | {s(r.ox_stric_strict_mean)} ({int(r.ox_stric_strict_inc)}/3)"
            f" | {s(r.ox_infl_strict_mean)} ({int(r.ox_infl_strict_inc)}/3)"
            f" | {s(r.ox_fist_strict_mean)} ({int(r.ox_fist_strict_inc)}/3)"
            f" | {s(r.msccr_cdi_u)}/{s(r.msccr_cdi_adj_infl)} | {s(r.msccr_uc_u)}"
            f" | {s(r.msccr_cd_ileum_nancy4)} | {s(r.msccr_cd_colon_nancy4)}"
            f" | {s(r.msccr_uc_colon_nancy4)}/{s(r.msccr_uc_colon_nancy4_donor)} |"
        )
        assert expected_row in txt, f"Table 2A mismatch for {g}:\nExpected: {expected_row}"


def test_temp_dir_clean():
    assert TMP_DIR.exists()
    assert not any(TMP_DIR.iterdir()), f"Leftover temp files in {TMP_DIR}: {list(TMP_DIR.iterdir())}"


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} INVARIANTS PASSED.")
