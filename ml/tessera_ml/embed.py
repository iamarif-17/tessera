"""Extract frozen, L2-normalised CLIP embeddings for every image and title.

Run:  python -m tessera_ml.embed        (a GPU makes this ~10x faster; Colab is fine)
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .config import ARTIFACTS, CLIP_MODEL, CLIP_PRETRAINED
from .data import load_items


def load_clip(device: str):
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(CLIP_MODEL, pretrained=CLIP_PRETRAINED)
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
    return model.eval().to(device), preprocess, tokenizer


class _Images(torch.utils.data.Dataset):
    def __init__(self, paths: list[str], preprocess) -> None:
        self.paths, self.preprocess = paths, preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.preprocess(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def embed_images(paths, model, preprocess, device, batch_size: int = 128, workers: int = 4) -> np.ndarray:
    loader = torch.utils.data.DataLoader(_Images(list(paths), preprocess), batch_size=batch_size, num_workers=workers)
    out = []
    for batch in tqdm(loader, desc="images"):
        e = model.encode_image(batch.to(device))
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    return np.concatenate(out).astype("float32")


@torch.no_grad()
def embed_texts(texts, model, tokenizer, device, batch_size: int = 512) -> np.ndarray:
    texts = list(texts)
    out = []
    for s in tqdm(range(0, len(texts), batch_size), desc="titles"):
        tok = tokenizer(texts[s : s + batch_size]).to(device)
        e = model.encode_text(tok)
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    return np.concatenate(out).astype("float32")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df, _ = load_items()
    model, preprocess, tokenizer = load_clip(device)
    img = embed_images(df["image_path"], model, preprocess, device)
    txt = embed_texts(df["title"], model, tokenizer, device)
    d = ARTIFACTS / "embeddings"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "img.npy", img)
    np.save(d / "txt.npy", txt)
    print(f"saved {img.shape} image and {txt.shape} title embeddings to {d}")


if __name__ == "__main__":
    main()
