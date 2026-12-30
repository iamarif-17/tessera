"""Build artifacts/masked/ so train.py can run on masked titles without touching real results.

Run:  python -m tessera_ml.masked_setup
Then: TESSERA_ARTIFACTS=$PWD/artifacts/masked python -m tessera_ml.train --modes text concat gated
"""
from __future__ import annotations

import shutil

import numpy as np
import torch

from .config import ARTIFACTS
from .data import load_items
from .embed import embed_texts, load_clip
from .masked_baseline import build_pattern, mask


def main() -> None:
    df, labels = load_items()
    pattern = build_pattern(labels)
    df["title"] = df["title"].map(lambda t: mask(str(t), pattern))

    out = ARTIFACTS / "masked"
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "embeddings").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "data" / "items.csv", index=False)
    shutil.copy(ARTIFACTS / "data" / "labels.json", out / "data" / "labels.json")
    shutil.copy(ARTIFACTS / "embeddings" / "img.npy", out / "embeddings" / "img.npy")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, tokenizer = load_clip(device)
    txt = embed_texts(df["title"], model, tokenizer, device)
    np.save(out / "embeddings" / "txt.npy", txt)
    print(f"ready: {out} ({len(txt):,} masked titles)")


if __name__ == "__main__":
    main()
