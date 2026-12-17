from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCAL_ROOT = ROOT.parent / "VSCD_local"
if not LOCAL_ROOT.is_dir():
    LOCAL_ROOT = ROOT

WEIGHTS_DIR = LOCAL_ROOT / "Weights"
