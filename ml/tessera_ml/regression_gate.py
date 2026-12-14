"""CI gate: fail if the best fusion model's mean macro-F1 drops below the committed baseline.

Commit ml/baseline_metrics.json like {"mean_macro_f1": 0.0}. After a good training run,
copy the new number in. If the file is missing, the gate is skipped.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .evaluate import load_results

BASELINE = Path(__file__).resolve().parents[1] / "baseline_metrics.json"
TOLERANCE = 0.005


def main() -> int:
    if not BASELINE.exists():
        print("no baseline_metrics.json, gate skipped")
        return 0
    base = json.loads(BASELINE.read_text())["mean_macro_f1"]
    models = load_results().get("models", {})
    fused = [m["mean_macro_f1"] for k, m in models.items() if k.startswith("fusion_")]
    if not fused:
        print("no fusion results found, run training first")
        return 1
    best = max(fused)
    print(f"best fusion macro-F1 {best:.4f} vs baseline {base:.4f} (tolerance {TOLERANCE})")
    if best + TOLERANCE < base:
        print("REGRESSION: model got worse")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
