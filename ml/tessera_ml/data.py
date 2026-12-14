"""Turn the Kaggle 'Fashion Product Images (Small)' files into clean, split, labelled tables.

Expected layout:
    data/styles.csv
    data/images/<id>.jpg

Run:  python -m tessera_ml.data
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ARTIFACTS, DATA_DIR, MIN_CLASS_COUNT, SEED, TARGETS


def load_styles(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    # styles.csv has a few malformed rows; skip them instead of crashing.
    df = pd.read_csv(data_dir / "styles.csv", on_bad_lines="skip")
    df = df.rename(columns={"productDisplayName": "title"})
    df = df.dropna(subset=["title", *TARGETS.values()]).copy()
    df["title"] = df["title"].astype(str).str.strip()
    df["image_path"] = [str(data_dir / "images" / f"{i}.jpg") for i in df["id"]]
    df = df[[Path(p).exists() for p in df["image_path"]]]
    return df.reset_index(drop=True)


def filter_rare(df: pd.DataFrame, min_count: int = MIN_CLASS_COUNT) -> pd.DataFrame:
    """Drop rows whose label is too rare to learn or evaluate on any target."""
    keep = pd.Series(True, index=df.index)
    for col in TARGETS.values():
        counts = df[col].value_counts()
        keep &= df[col].isin(counts[counts >= min_count].index)
    return df[keep].reset_index(drop=True)


def build_label_maps(df: pd.DataFrame) -> dict[str, list[str]]:
    return {name: sorted(df[col].unique().tolist()) for name, col in TARGETS.items()}


def add_splits(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """70/15/15, stratified on category so every split sees every class."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(df))
    strat = df[TARGETS["category"]]
    train, rest = train_test_split(idx, test_size=0.30, stratify=strat, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=strat.iloc[rest], random_state=seed)
    split = np.empty(len(df), dtype=object)
    split[train], split[val], split[test] = "train", "val", "test"
    out = df.copy()
    out["split"] = split
    return out


def prepare() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    df = filter_rare(load_styles())
    labels = build_label_maps(df)
    df = add_splits(df)
    for name, col in TARGETS.items():
        df[name] = df[col]
    out = df[["id", "title", "image_path", "split", *TARGETS]].reset_index(drop=True)
    d = ARTIFACTS / "data"
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / "items.csv", index=False)
    (d / "labels.json").write_text(json.dumps(labels, indent=2))
    return out, labels


def load_items() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    d = ARTIFACTS / "data"
    df = pd.read_csv(d / "items.csv")
    labels = json.loads((d / "labels.json").read_text())
    return df, labels


def encode_labels(df: pd.DataFrame, labels: dict[str, list[str]]) -> dict[str, np.ndarray]:
    return {k: df[k].map({c: i for i, c in enumerate(v)}).to_numpy() for k, v in labels.items()}


if __name__ == "__main__":
    df, labels = prepare()
    print(f"{len(df):,} items | splits: {df['split'].value_counts().to_dict()}")
    for k, v in labels.items():
        print(f"  {k}: {len(v)} classes")
