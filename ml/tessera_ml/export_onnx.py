"""Export the trained fusion head to ONNX (encoders stay in PyTorch/OpenCLIP).

Run:  python -m tessera_ml.export_onnx --model gated
"""
from __future__ import annotations

import argparse

import torch

from .config import ARTIFACTS
from .fusion import FusionModel


class _Wrapper(torch.nn.Module):
    def __init__(self, m: FusionModel) -> None:
        super().__init__()
        self.m = m

    def forward(self, img, txt):
        out = self.m(img, txt)
        return tuple(out[k] for k in self.m.heads)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gated")
    name = ap.parse_args().model
    ckpt = torch.load(ARTIFACTS / "models" / f"{name}.pt", map_location="cpu", weights_only=True)
    model = FusionModel(ckpt["dim_img"], ckpt["dim_txt"], {k: len(v) for k, v in ckpt["labels"].items()}, ckpt["mode"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    heads = list(model.heads)
    out = ARTIFACTS / "models" / f"{name}.onnx"
    torch.onnx.export(
        _Wrapper(model),
        (torch.randn(1, ckpt["dim_img"]), torch.randn(1, ckpt["dim_txt"])),
        out,
        input_names=["img", "txt"],
        output_names=[f"{h}_logits" for h in heads],
        dynamic_axes={n: {0: "batch"} for n in ["img", "txt", *[f"{h}_logits" for h in heads]]},
        opset_version=17,
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
