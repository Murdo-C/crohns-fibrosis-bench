"""Portable path resolution for local execution and clean-room /tmp replay."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(os.environ.get("CROHNS_OUT_DIR", str(ROOT / "results")))
FIG_DIR = Path(os.environ.get("CROHNS_FIG_DIR", str(ROOT / "figures")))
DATA_DIR = Path(os.environ.get("CROHNS_DATA_DIR", "/Volumes/ExtUSB/wave6-crohns-fibrosis"))
RAW_FIB = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
TMP_DIR = DATA_DIR / "tmp"

PILOT_DIR = Path(os.environ.get("CROHNS_PILOT_DIR", "/Volumes/ExtUSB/wave6-pilots"))
PILOT_CROHN = PILOT_DIR / "crohn"
PILOT_DATA = PILOT_DIR / "data"

W5_DIR = Path(os.environ.get("CROHNS_W5_DIR", "/Volumes/ExtUSB/wave5-crohns/biologic-bench"))
RAW_W5 = W5_DIR / "raw/geo"
PROC_W5 = W5_DIR / "processed"

LEDGER_CSV = Path(
    os.environ.get(
        "CROHNS_LEDGER_CSV",
        str(ROOT.parent / "crohns-trial-ledger/data/crohns_trial_ledger_master.csv"),
    )
)
