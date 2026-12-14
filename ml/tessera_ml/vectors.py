"""numpy-only helpers shared by the indexer and the API so both build identical vectors."""
from __future__ import annotations

import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


def joint_embedding(img: np.ndarray, txt: np.ndarray) -> np.ndarray:
    """Vector used for 'similar items': normalized sum of normalized image + title embeddings."""
    return l2_normalize(l2_normalize(img) + l2_normalize(txt))


def to_pgvector(v: np.ndarray) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in v.reshape(-1)) + "]"
