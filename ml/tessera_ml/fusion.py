"""Multi-task head over frozen CLIP embeddings.

modes:
  image  - image embedding only         (ablation)
  text   - title embedding only         (ablation)
  concat - [image ; title]              (baseline fusion)
  gated  - learned per-dimension gate between image and title features
"""
from __future__ import annotations

import torch
from torch import nn


class FusionModel(nn.Module):
    def __init__(
        self,
        dim_img: int,
        dim_txt: int,
        heads: dict[str, int],
        mode: str = "concat",
        hidden: int = 512,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if mode not in {"image", "text", "concat", "gated"}:
            raise ValueError(f"unknown mode: {mode}")
        self.mode = mode
        if mode == "gated":
            self.proj_i = nn.Linear(dim_img, hidden)
            self.proj_t = nn.Linear(dim_txt, hidden)
            self.gate = nn.Linear(2 * hidden, hidden)
            in_dim = hidden
        else:
            in_dim = {"image": dim_img, "text": dim_txt, "concat": dim_img + dim_txt}[mode]
        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.heads = nn.ModuleDict({k: nn.Linear(hidden, n) for k, n in heads.items()})

    def features(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        if self.mode == "image":
            return img
        if self.mode == "text":
            return txt
        if self.mode == "concat":
            return torch.cat([img, txt], dim=-1)
        hi = torch.nn.functional.gelu(self.proj_i(img))
        ht = torch.nn.functional.gelu(self.proj_t(txt))
        g = torch.sigmoid(self.gate(torch.cat([hi, ht], dim=-1)))
        return g * hi + (1 - g) * ht

    def forward(self, img: torch.Tensor, txt: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.trunk(self.features(img, txt))
        return {k: head(h) for k, head in self.heads.items()}
