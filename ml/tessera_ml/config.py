"""Shared constants. Paths can be overridden with env vars (useful on Colab)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.getenv("TESSERA_HOME", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.getenv("TESSERA_DATA", ROOT / "data"))
ARTIFACTS = Path(os.getenv("TESSERA_ARTIFACTS", ROOT / "artifacts"))

# short name used everywhere (API, UI, metrics)  ->  column in Kaggle styles.csv
TARGETS: dict[str, str] = {
    "category": "articleType",
    "color": "baseColour",
    "gender": "gender",
    "season": "season",
    "usage": "usage",
}
HEAD_ORDER = list(TARGETS)

MIN_CLASS_COUNT = 50  # classes rarer than this are dropped (documented in README)
SEED = 42

CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"
EMBED_DIM = 512
