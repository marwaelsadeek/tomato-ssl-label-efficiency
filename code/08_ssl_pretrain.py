"""BYOL and SimSiam pre-training, with exactly the SimCLR settings of 02_simclr_pretrain.py.

Same ImageNet-initialised EfficientNet-B0, same 9,000 unlabelled training images, same
augmentations, epochs, batch size, optimiser and learning-rate schedule. Only the
self-supervised objective differs:
  * BYOL (Grill et al., 2020): an online network predicts the projection of a momentum
    (EMA) target network; no negative pairs.
  * SimSiam (Chen & He, 2021): a predictor with stop-gradient; no negatives, no momentum encoder.

Choose methods with SSL_METHODS=byol,simsiam (default both). The run saves a checkpoint after
every epoch and resumes from it if it is interrupted.
"""
import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import (CONFIG, DEVICE, USE_AMP, augment_batch, batches, build_backbone, load_data,
                    normalize, out, save_json, set_seed, simclr_transform, to_tensor)
from extra import SSL_EPOCHS, SSL_METHODS, byol_heads, neg_cosine, simsiam_heads

BYOL_TAU = 0.996  # base EMA rate, raised to 1 with a cosine schedule (as in BYOL)


def pretrain(method, x, tag=None, init="imagenet", epochs=None):
    """tag: output name (default = method); init: "imagenet" or a path to backbone weights to continue from."""
    tag = tag or method
    epochs = epochs or SSL_EPOCHS
    w_path = out("models", f"{tag}_backbone.pt")
    hist_path = out("results", f"{tag}_history.json")
    ck_path = out("models", f"{tag}_checkpoint.pt")
    if w_path.exists() and hist_path.exists() and not ck_path.exists():
        import json
        if len(json.load(open(hist_path, encoding="utf-8"))) >= epochs:
            print(f"{tag}: pre-training already finished; skipping.")
            return

    set_seed(0)
    bs = CONFIG["simclr_batch"]
    steps_per_epoch = len(x) // bs
    total = steps_per_epoch * epochs
    if init == "imagenet":
        backbone = build_backbone("imagenet")
    else:
        backbone = build_backbone(None)
        backbone.load_state_dict(torch.load(init, map_location=DEVICE))
    projector, predictor = byol_heads() if method == "byol" else simsiam_heads()
    online = torch.nn.ModuleList([backbone, projector])
    target = copy.deepcopy(online).requires_grad_(False) if method == "byol" else None

    params = list(backbone.parameters()) + list(projector.parameters()) + list(predictor.parameters())
    opt = torch.optim.Adam(params, lr=CONFIG["simclr_lr"])
    warm = steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=USE_AMP)
    history, start = [], 0

    if ck_path.exists():  # resume
        ck = torch.load(ck_path, map_location=DEVICE, weights_only=False)
        online.load_state_dict(ck["online"])
        predictor.load_state_dict(ck["predictor"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        if target is not None:
            target.load_state_dict(ck["target"])
        history, start = ck["history"], ck["epoch"]
        print(f"{tag}: resuming from epoch {start}", flush=True)

    aug = simclr_transform()
    t0 = time.time() - (history[-1]["minutes"] * 60 if history else 0)
    step = start * steps_per_epoch
    for epoch in range(start, epochs):
        online.train()
        predictor.train()
        losses, stds = [], []
        for b in batches(len(x), bs, shuffle=True, seed=epoch, drop_last=True):
            imgs = to_tensor(x[b])
            v1 = normalize(augment_batch(imgs, aug))
            v2 = normalize(augment_batch(imgs, aug))
            with torch.autocast(DEVICE.type, enabled=USE_AMP):
                z1, z2 = projector(backbone(v1)), projector(backbone(v2))
                p1, p2 = predictor(z1), predictor(z2)
                if target is not None:
                    with torch.no_grad():
                        t1, t2 = target[1](target[0](v1)), target[1](target[0](v2))
                else:
                    t1, t2 = z1, z2
            if method == "byol":  # 2 - 2 cos, symmetric
                loss = 2 + neg_cosine(p1, t2) + neg_cosine(p2, t1)
            else:  # SimSiam: -cos / 2, symmetric
                loss = 0.5 * (neg_cosine(p1, t2) + neg_cosine(p2, t1))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if target is not None:  # EMA update of the target network
                tau = 1 - (1 - BYOL_TAU) * (math.cos(math.pi * step / total) + 1) / 2
                with torch.no_grad():
                    for po, pt in zip(online.parameters(), target.parameters()):
                        pt.mul_(tau).add_(po.detach(), alpha=1 - tau)
                    for bo, bt in zip(online.buffers(), target.buffers()):
                        bt.copy_(bo)
            with torch.no_grad():  # collapse monitor: ~1/sqrt(d) is healthy, 0 means collapse
                stds.append(F.normalize(z1.float(), dim=1).std(0).mean().item())
            losses.append(loss.item())
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "embedding_std": float(np.mean(stds)),
                        "healthy_std": float(1 / math.sqrt(z1.shape[1])), "minutes": (time.time() - t0) / 60})
        print(tag, history[-1], flush=True)
        save_json(history, hist_path)
        torch.save(backbone.state_dict(), w_path)
        torch.save({"online": online.state_dict(), "predictor": predictor.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "history": history, "epoch": epoch + 1,
                    "target": target.state_dict() if target is not None else None}, ck_path)
    ck_path.unlink(missing_ok=True)  # finished: keep only the backbone weights
    print(f"{tag}: done in {(time.time() - t0) / 60:.1f} min")


def main():
    x = load_data()["x_train"]
    for m in SSL_METHODS:
        if m not in ("byol", "simsiam"):
            raise ValueError(f"unknown SSL method {m!r} (use byol and/or simsiam)")
        pretrain(m, x)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
