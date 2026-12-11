"""Repository and data paths, overridable for local deployments."""
from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(os.getenv("VERICLAIM_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
DATA_DIR = Path(os.getenv("VERICLAIM_DATA_DIR", PROJECT_ROOT / "data")).resolve()
OUTPUT_DIR = Path(os.getenv("VERICLAIM_OUTPUT_DIR", PROJECT_ROOT / "results" / "claim-pipeline")).resolve()
CONTRACT_PATH = Path(os.getenv(
    "VERICLAIM_CONTRACT_PATH",
    DATA_DIR / "synthetic-dataset" / "contracts" / "auto-policy-synthetic.md",
)).resolve()
POLICIES_PATH = Path(os.getenv(
    "VERICLAIM_POLICIES_PATH", DATA_DIR / "synthetic-dataset" / "policies.json",
)).resolve()
