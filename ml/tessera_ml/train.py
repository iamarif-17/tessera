"""Train the multi-task heads on frozen CLIP embeddings, calibrate them, and log metrics.

Trains four variants so the README results table is an honest ablation:
    image (CLIP image only) | text (CLIP title only) | concat | gated

Run:  python -m tessera_ml.train [--modes image text concat gated] [--epochs 40]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from torch import nn

from .calibrate import expected_calibration_error, fit_temperature, softmax
from .config import ARTIFACTS, CLIP_MODEL, CLIP_PRETRAINED, HEAD_ORDER, SEED
from .data import encode_labels, load_items
from .evaluate import classification_metrics, top_confusions, update_results
from .fusion import FusionModel


def _logits(model: FusionModel, xi: torch.Tensor, xt: torch.Tensor, device: str, bs: int = 2048):
    model.eval()
    outs: dict[str, list[np.ndarray]] = {k: [] for k in model.heads}
    with torch.no_grad():
        for s in range(0, len(xi), bs):
            o = model(xi[s : s + bs].to(device), xt[s : s + bs].to(device))
            for k, v in o.items():
                outs[k].append(v.cpu().numpy())
    return {k: np.concatenate(v) for k, v in outs.items()}


def _mean_f1(logits: dict[str, np.ndarray], y: dict[str, np.ndarray]) -> float:
    return float(np.mean([classification_metrics(y[k], logits[k].argmax(1))["macro_f1"] for k in logits]))


def run(mode: str, args, device: str) -> tuple[float, dict]:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    df, labels = load_items()
    emb = ARTIFACTS / "embeddings"
    xi_all = torch.from_numpy(np.load(emb / "img.npy"))
    xt_all = torch.from_numpy(np.load(emb / "txt.npy"))
    y_all = encode_labels(df, labels)
    idx = {s: np.where(df["split"].to_numpy() == s)[0] for s in ("train", "val", "test")}

    def part(split: str):
        i = idx[split]
        return xi_all[i], xt_all[i], {k: v[i] for k, v in y_all.items()}

    xi_tr, xt_tr, y_tr = part("train")
    xi_va, xt_va, y_va = part("val")
    xi_te, xt_te, y_te = part("test")

    model = FusionModel(xi_all.shape[1], xt_all.shape[1], {k: len(v) for k, v in labels.items()}, mode=mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    y_tr_t = {k: torch.from_numpy(v).long() for k, v in y_tr.items()}

    wb = None
    if os.getenv("WANDB_PROJECT"):
        import wandb

        wb = wandb.init(project=os.environ["WANDB_PROJECT"], name=f"fusion-{mode}", config=vars(args))

    best, best_state, bad = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        perm = rng.permutation(len(xi_tr))
        total = 0.0
        for s in range(0, len(perm), args.batch_size):
            b = perm[s : s + args.batch_size]
            out = model(xi_tr[b].to(device), xt_tr[b].to(device))
            loss = sum(ce(out[k], y_tr_t[k][b].to(device)) for k in out)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(b)
        sched.step()
        val_f1 = _mean_f1(_logits(model, xi_va, xt_va, device), y_va)
        print(f"[{mode}] epoch {epoch + 1:02d} loss {total / len(perm):.4f} val macro-F1 {val_f1:.4f}")
        if wb:
            wb.log({"epoch": epoch + 1, "train_loss": total / len(perm), "val_macro_f1": val_f1})
        if val_f1 > best:
            best, bad = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best_state)
    val_logits = _logits(model, xi_va, xt_va, device)
    test_logits = _logits(model, xi_te, xt_te, device)
    temps = {k: fit_temperature(val_logits[k], y_va[k]) for k in HEAD_ORDER}

    per_target, ece = {}, {}
    for k in HEAD_ORDER:
        probs = softmax(test_logits[k] / temps[k])
        per_target[k] = classification_metrics(y_te[k], probs.argmax(1))
        ece[k] = expected_calibration_error(probs, y_te[k])
    cat_labels = np.array(labels["category"])
    confusions = top_confusions(
        cat_labels[y_te["category"]], cat_labels[test_logits["category"].argmax(1)], k=10
    )
    extra = {"ece": ece, "temperatures": temps, "top_confusions": confusions}
    update_results(f"clip_{mode}" if mode in {"image", "text"} else f"fusion_{mode}", per_target, extra)

    out_dir = ARTIFACTS / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mode": mode,
            "dim_img": int(xi_all.shape[1]),
            "dim_txt": int(xt_all.shape[1]),
            "labels": labels,
            "temperatures": temps,
            "clip": {"model": CLIP_MODEL, "pretrained": CLIP_PRETRAINED},
            "state": best_state,
        },
        out_dir / f"{mode}.pt",
    )
    if wb:
        wb.finish()
    return best, per_target


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["image", "text", "concat", "gated"])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--patience", type=int, default=6)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    scores = {m: run(m, args, device)[0] for m in args.modes}
    # Pick the serving model on VALIDATION score, never on test.
    servable = {m: s for m, s in scores.items() if m in {"concat", "gated"}} or scores
    best = max(servable, key=servable.get)
    (ARTIFACTS / "models" / "best.json").write_text(json.dumps({"model": best, "val_macro_f1": servable[best]}))
    print(f"\nserving model: {best} (val macro-F1 {servable[best]:.4f})")


if __name__ == "__main__":
    main()
