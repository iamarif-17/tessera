"""Zero-shot benchmark: ask Claude to label a sample of the test set, then score it the same way.

Needs ANTHROPIC_API_KEY. Run:  python -m tessera_ml.vlm_baseline --n 300
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import time

from PIL import Image

from .config import HEAD_ORDER, SEED
from .data import load_items
from .evaluate import classification_metrics, update_results

PROMPT = """You label fashion product photos for a catalog.
Product title: {title}

Return ONLY a JSON object with the keys {keys}. Each value must be exactly one of the
allowed options below (copy it character for character).

{options}"""


def _jpeg_b64(path: str) -> str:
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    import anthropic

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    n = ap.parse_args().n
    model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

    df, labels = load_items()
    test = df[df["split"] == "test"].sample(n=min(n, (df["split"] == "test").sum()), random_state=SEED)
    options = "\n".join(f"{k}: {json.dumps(v)}" for k, v in labels.items())
    client = anthropic.Anthropic()

    preds = {k: [] for k in HEAD_ORDER}
    lat, tok_in, tok_out = [], [], []
    for _, row in test.iterrows():
        t0 = time.perf_counter()
        msg = client.messages.create(
            model=model,
            max_tokens=200,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _jpeg_b64(row["image_path"])}},
                    {"type": "text", "text": PROMPT.format(title=row["title"], keys=", ".join(HEAD_ORDER), options=options)},
                ],
            }],
        )
        lat.append((time.perf_counter() - t0) * 1000)
        tok_in.append(msg.usage.input_tokens)
        tok_out.append(msg.usage.output_tokens)
        m = re.search(r"\{.*\}", msg.content[0].text, re.DOTALL)
        try:
            parsed = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            parsed = {}
        for k in HEAD_ORDER:
            v = parsed.get(k, "")
            preds[k].append(v if v in labels[k] else "")  # invalid answers count as wrong

    per_target = {k: classification_metrics(test[k].tolist(), preds[k]) for k in HEAD_ORDER}
    extra = {
        "samples": len(test),
        "model_id": model,
        "avg_latency_ms": sum(lat) / len(lat),
        "avg_input_tokens": sum(tok_in) / len(tok_in),
        "avg_output_tokens": sum(tok_out) / len(tok_out),
    }
    update_results("claude_zero_shot", per_target, extra)
    print(json.dumps({"per_target": per_target, **extra}, indent=2))


if __name__ == "__main__":
    main()
