"""Deterministic offline replay of all analysis, sensitivity, figure, and invariant scripts.

Note: Raw Visium tar/zip archives were pruned after verified cache extraction; Oxford Visium
(spatial_oxford_visium_6slides_296genes.csv) is copied from --seed-results when replaying into
a fresh empty CROHNS_OUT_DIR unless raw GSE283945 zips are present. All other 30 result files, all 4 figures, and all 18 invariants are regenerated from scratch from disk caches and raw bulk/scRNA.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_step(script: str, env: dict):
    cmd = [sys.executable, str(ROOT / script)]
    print(f"\n>>> Running {script}", flush=True)
    subprocess.run(cmd, env=env, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-oxford-visium", type=Path, default=None,
                    help="Path to pre-extracted spatial_oxford_visium_6slides_296genes.csv when raw zips were pruned.")
    ap.add_argument("--skip-figures", action="store_true")
    args = ap.parse_args()

    env = os.environ.copy()
    out_dir = Path(env.get("CROHNS_OUT_DIR", str(ROOT / "results")))
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.seed_oxford_visium and args.seed_oxford_visium.exists():
        dst = out_dir / "spatial_oxford_visium_6slides_296genes.csv"
        if not dst.exists():
            shutil.copy2(args.seed_oxford_visium, dst)

    steps = [
        "src/analyze_bulk_and_controls.py",
        "src/analyze_controls_extra.py",
        "src/analyze_kong_scrna_and_oxford.py",
        "src/analyze_kong_visium_layers.py",
        "src/analyze_emtab11792.py",
        "src/analyze_stage3_genetics_trials.py",
        "src/build_master_matrix.py",
        "src/analyze_sensitivity.py",
    ]
    if not args.skip_figures:
        steps.append("src/make_figures.py")
    steps.append("tests/test_invariants.py")

    for s in steps:
        run_step(s, env)
    print("\nALL REPLAY STEPS & INVARIANTS SUCCEEDED.", flush=True)


if __name__ == "__main__":
    main()
