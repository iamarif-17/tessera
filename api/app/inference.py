"""Predictors. ClipPredictor is the real model; DemoPredictor is a labelled stand-in for UI work."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .config import Settings
from .schemas import Alternative, HeadPrediction, TraceStep

HEAD_ORDER = ["category", "color", "gender", "season", "usage"]


@dataclass
class Prediction:
    heads: dict[str, HeadPrediction]
    trace: list[TraceStep]
    model: str
    demo: bool
    joint: np.ndarray | None = None  # for the similar-items search
    labels: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- real model
class ClipPredictor:
    demo = False

    def __init__(self, ckpt_path: Path, model_name: str) -> None:
        import open_clip
        import torch
        from tessera_ml.fusion import FusionModel

        self.torch = torch
        torch.set_num_threads(max(1, torch.get_num_threads()))
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.model_name = model_name
        self.labels: dict[str, list[str]] = ckpt["labels"]
        self.temps: dict[str, float] = ckpt["temperatures"]
        self.head = FusionModel(
            ckpt["dim_img"], ckpt["dim_txt"], {k: len(v) for k, v in self.labels.items()}, ckpt["mode"]
        )
        self.head.load_state_dict(ckpt["state"])
        self.head.eval()
        clip_cfg = ckpt["clip"]
        self.clip, _, self.preprocess = open_clip.create_model_and_transforms(
            clip_cfg["model"], pretrained=clip_cfg["pretrained"]
        )
        self.clip.eval()
        self.tokenizer = open_clip.get_tokenizer(clip_cfg["model"])
        self.predict(Image.new("RGB", (64, 64)), "warm up")  # first call is slow; pay it at startup

    def predict(self, image: Image.Image, title: str) -> Prediction:
        torch = self.torch
        trace: list[TraceStep] = []
        with torch.no_grad():
            t = time.perf_counter()
            txt = torch.nn.functional.normalize(self.clip.encode_text(self.tokenizer([title])), dim=-1)
            trace.append(TraceStep(name="Title model", ms=_ms(t)))

            t = time.perf_counter()
            img = torch.nn.functional.normalize(self.clip.encode_image(self.preprocess(image).unsqueeze(0)), dim=-1)
            trace.append(TraceStep(name="Image model", ms=_ms(t)))

            t = time.perf_counter()
            logits = {k: v[0].numpy() for k, v in self.head(img, txt).items()}
            trace.append(TraceStep(name="Fusion", ms=_ms(t)))

        t = time.perf_counter()
        heads = {k: _head(self.labels[k], logits[k] / self.temps[k]) for k in HEAD_ORDER}
        trace.append(TraceStep(name="Calibration", ms=_ms(t)))
        from tessera_ml.vectors import joint_embedding

        return Prediction(heads, trace, self.model_name, False, joint_embedding(img.numpy()[0], txt.numpy()[0]), self.labels)


# --------------------------------------------------------------------------- demo stand-in
DEMO_LABELS = {
    "category": ["Tshirts", "Shirts", "Dresses", "Jeans", "Casual Shoes", "Sports Shoes", "Handbags", "Watches"],
    "color": ["Black", "White", "Blue", "Navy Blue", "Red", "Green", "Grey", "Brown"],
    "gender": ["Men", "Women", "Unisex"],
    "season": ["Summer", "Winter", "Fall", "Spring"],
    "usage": ["Casual", "Formal", "Sports", "Party"],
}
_KEYWORDS = {
    "category": {"tshirt": "Tshirts", "t-shirt": "Tshirts", "tee": "Tshirts", "shirt": "Shirts", "dress": "Dresses",
                 "jean": "Jeans", "denim": "Jeans", "sneaker": "Casual Shoes", "running": "Sports Shoes",
                 "shoe": "Casual Shoes", "bag": "Handbags", "watch": "Watches"},
    "color": {"navy": "Navy Blue", "black": "Black", "white": "White", "blue": "Blue", "red": "Red",
              "green": "Green", "grey": "Grey", "gray": "Grey", "brown": "Brown"},
    "gender": {"men": "Men", "women": "Women", "unisex": "Unisex"},
    "season": {"summer": "Summer", "winter": "Winter"},
    "usage": {"formal": "Formal", "casual": "Casual", "sports": "Sports", "running": "Sports", "party": "Party"},
}


class DemoPredictor:
    """Keyword rules + hash-based confidence. NOT a model. Every response is flagged demo=true."""

    demo = True
    model_name = "demo"
    labels = DEMO_LABELS

    def predict(self, image: Image.Image, title: str) -> Prediction:
        t = time.perf_counter()
        words = title.lower()
        heads: dict[str, HeadPrediction] = {}
        for head in HEAD_ORDER:
            options = DEMO_LABELS[head]
            hit = next((v for kw, v in _KEYWORDS[head].items() if kw in words), None)
            h = int(hashlib.md5(f"{title}|{head}".encode()).hexdigest(), 16)
            label = hit or options[h % len(options)]
            conf = (0.78 + (h % 20) / 100) if hit else (0.40 + (h % 30) / 100)
            alts = [Alternative(label=o, confidence=round((1 - conf) / (len(options) - 1), 3)) for o in options if o != label][:2]
            heads[head] = HeadPrediction(label=label, confidence=round(min(conf, 0.98), 3), alternatives=alts)
        trace = [TraceStep(name=n, ms=_ms(t) / 4) for n in ("Title model", "Image model", "Fusion", "Calibration")]
        return Prediction(heads, trace, "demo", True, None, DEMO_LABELS)


# --------------------------------------------------------------------------- helpers
def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)


def _head(labels: list[str], logits: np.ndarray) -> HeadPrediction:
    z = logits - logits.max()
    p = np.exp(z) / np.exp(z).sum()
    order = np.argsort(-p)
    return HeadPrediction(
        label=labels[order[0]],
        confidence=round(float(p[order[0]]), 4),
        alternatives=[Alternative(label=labels[i], confidence=round(float(p[i]), 4)) for i in order[1:3]],
    )


def load_predictor(s: Settings):
    if s.demo_mode:
        return DemoPredictor()
    models = s.artifacts_dir / "models"
    name = s.model_name
    if not name:
        best = models / "best.json"
        if not best.exists():
            raise RuntimeError(
                f"No trained model found in {models}. Run the ML pipeline (see README), or set DEMO_MODE=true."
            )
        name = json.loads(best.read_text())["model"]
    return ClipPredictor(models / f"{name}.pt", name)
