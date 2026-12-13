"""Linear-probe-then-fine-tune (LP-FT) at low label fractions.

Why: with 1% labels BYOL reached 74.0% with a frozen backbone + logistic regression but only 70.2% with
end-to-end fine-tuning. Fine-tuning a randomly initialised head on 90 images with the same learning rate
for head and backbone distorts the pre-trained features (Kumar et al., ICLR 2022). LP-FT fixes this:
  stage 1 (LP): backbone frozen, the classifier head is trained on frozen features;
  stage 2 (FT): the whole network is fine-tuned from there with a 10x lower learning rate for the backbone.
Everything else is identical to 04_finetune.py (head, augmentations, batch, epochs, early stopping,
labelled subsets and seeds), so the results are directly comparable with Table 4 of the paper.

Results: results/finetune_lpft.csv (resumable). Run 19_report_strength.py for tables and tests.
Choose fractions with LPFT_FRACTIONS (default 0.01,0.02,0.05).
"""
import copy
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import (CONFIG, DEVICE, FAST, USE_AMP, augment_batch, batches, build_classifier_head, classification_metrics,
                    extract_features, finetune_transform, load_data, normalize, out, predict_proba, save_json,
                    set_seed, stratified_subset, to_tensor)
from extra import load_backbone

METHODS = ["ImageNet", "SimCLR", "BYOL", "SimSiam"]
FRACTIONS = [float(f) for f in os.environ.get("LPFT_FRACTIONS", "0.01,0.02,0.05").split(",")]
if FAST:
    FRACTIONS = [0.10]
LP_EPOCHS = 200 if not FAST else 5   # head-only training on cached features (seconds)
BACKBONE_LR_FACTOR = 0.1             # backbone learning rate = 0.1 x head learning rate in stage 2


def linear_probe(bb, head, xs, ys, xv, yv, seed):
    """Stage 1: train the head on frozen, non-augmented features; keep the best validation epoch."""
    fs = torch.from_numpy(extract_features(bb, xs)).to(DEVICE)
    fv = torch.from_numpy(extract_features(bb, xv)).to(DEVICE)
    yt = torch.from_numpy(ys).to(DEVICE)
    g = torch.Generator(device="cpu").manual_seed(seed)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state = -1.0, None
    bs = CONFIG["ft_batch"]
    for _ in range(LP_EPOCHS):
        head.train()
        perm = torch.randperm(len(fs), generator=g)
        for i in range(0, len(fs), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            loss = F.cross_entropy(head(fs[b]), yt[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            acc = float((head(fv).argmax(1).cpu().numpy() == yv).mean())
        if acc > best:
            best, best_state = acc, copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    return best


def finetune_lpft(bb, xs, ys, xv, yv, n_classes, epochs, seed):
    set_seed(seed)
    head = build_classifier_head(n_classes)
    lp_val = linear_probe(bb, head, xs, ys, xv, yv, seed)
    bs, lr = CONFIG["ft_batch"], CONFIG["ft_lr"]
    opt = torch.optim.Adam([{"params": bb.parameters(), "lr": lr * BACKBONE_LR_FACTOR},
                            {"params": head.parameters(), "lr": lr}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * math.ceil(len(xs) / bs))
    scaler = torch.amp.GradScaler(enabled=USE_AMP)
    aug = finetune_transform()
    hist = {"loss": [], "val_accuracy": [], "lp_val_accuracy": lp_val}
    best = float((predict_proba(bb, head, xv).argmax(1) == yv).mean())  # the LP solution is a valid candidate
    best_state, wait = (copy.deepcopy(bb.state_dict()), copy.deepcopy(head.state_dict())), 0
    t0 = time.time()
    for epoch in range(epochs):
        bb.train()
        head.train()
        tl, tn = 0.0, 0
        for b in batches(len(xs), bs, shuffle=True, seed=seed * 1000 + epoch):
            if len(b) < 2:
                continue
            x = normalize(augment_batch(to_tensor(xs[b]), aug))
            y = torch.from_numpy(ys[b]).to(DEVICE)
            with torch.autocast(DEVICE.type, enabled=USE_AMP):
                logits = head(bb(x))
            loss = F.cross_entropy(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item() * len(b)
            tn += len(b)
        val_acc = float((predict_proba(bb, head, xv).argmax(1) == yv).mean())
        hist["loss"].append(tl / max(tn, 1))
        hist["val_accuracy"].append(val_acc)
        if val_acc > best:
            best, wait = val_acc, 0
            best_state = (copy.deepcopy(bb.state_dict()), copy.deepcopy(head.state_dict()))
        else:
            wait += 1
        if epoch + 1 >= epochs // 2 and wait >= CONFIG["ft_patience"]:
            break
    bb.load_state_dict(best_state[0])
    head.load_state_dict(best_state[1])
    hist["minutes"] = (time.time() - t0) / 60
    return bb, head, hist


def main():
    data = load_data()
    n_classes = int(data["y_train"].max() + 1)
    csv = out("results", "finetune_lpft.csv")
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {(r["method"], r["label_fraction"], r["seed"]) for r in rows}
    for frac in FRACTIONS:
        for seed in CONFIG["ft_seeds"]:
            idx = stratified_subset(data["y_train"], frac, seed)  # same subsets as 04 / 09
            for name in METHODS:
                if (name, frac, seed) in done:
                    continue
                bb = load_backbone(name)
                epochs = CONFIG["ft_max_epochs"].get(frac, 50)
                bb, head, hist = finetune_lpft(bb, data["x_train"][idx], data["y_train"][idx], data["x_val"],
                                               data["y_val"], n_classes, epochs, seed)
                prob = predict_proba(bb, head, data["x_test"])
                m = classification_metrics(data["y_test"], prob.argmax(1), prob)
                tag = f"lpft_{name.lower()}_f{frac}_s{seed}"
                np.save(out("predictions", f"{tag}.npy"), prob)
                save_json(hist, out("histories", f"{tag}.json"))
                rows.append({"method": name, "label_fraction": frac, "n_labels": len(idx), "seed": seed,
                             "epochs_run": len(hist["loss"]), "train_minutes": hist["minutes"], **m})
                pd.DataFrame(rows).to_csv(csv, index=False)
                print(f"LP-FT {name} {frac:.0%} seed {seed}: {m['accuracy']:.4f}", flush=True)
                del bb, head
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
