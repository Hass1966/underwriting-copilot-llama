"""Runtime settings from environment variables (12-factor style)."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL = os.getenv("UWC_BASE_MODEL", "mlx-community/Llama-3.2-3B-Instruct-4bit")
EXTRACTOR = os.getenv("UWC_EXTRACTOR", f"mlx:{BASE_MODEL}")
ADAPTER = os.getenv("UWC_ADAPTER", str(ROOT / "adapters")) or None
WRITER = os.getenv("UWC_WRITER", f"mlx:{BASE_MODEL}")  # base model, no adapter
EMBEDDER = os.getenv("UWC_EMBEDDER", "BAAI/bge-small-en-v1.5")
GUIDELINES = Path(os.getenv("UWC_GUIDELINES", ROOT / "data" / "guidelines"))
DATA = ROOT / "data" / "processed"
GOLD = {"standard": DATA / "test_gold.jsonl", "hard": DATA / "test_hard_gold.jsonl"}
RESULTS = ROOT / "eval" / "results"
