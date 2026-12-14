"""Metrics and the shared results file that the web 'Eval results' page reads."""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from typing import Sequence

from .config import ARTIFACTS

RESULTS_PATH = ARTIFACTS / "eval" / "results.json"


def classification_metrics(y_true: Sequence, y_pred: Sequence) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def top_confusions(y_true: Sequence, y_pred: Sequence, k: int = 10) -> list[dict]:
    wrong = Counter((t, p) for t, p in zip(y_true, y_pred) if t != p)
    return [{"true": t, "pred": p, "count": c} for (t, p), c in wrong.most_common(k)]


def load_results() -> dict:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return {"models": {}}


def update_results(name: str, per_target: dict[str, dict], extra: dict | None = None) -> None:
    """Merge one model's metrics into results.json (so each script can run independently)."""
    res = load_results()
    mean_f1 = sum(m["macro_f1"] for m in per_target.values()) / len(per_target)
    res.setdefault("models", {})[name] = {
        "per_target": per_target,
        "mean_macro_f1": mean_f1,
        **(extra or {}),
    }
    res["updated_at"] = datetime.now(timezone.utc).isoformat()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(res, indent=2))
