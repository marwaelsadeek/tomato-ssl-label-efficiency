"""End-to-end fine-tuning: ImageNet-initialised vs SimCLR-pre-trained EfficientNetB0 (PyTorch).

Both use the same classifier head, augmentations, optimiser, schedule and data,
so the only difference is the starting weights of the backbone.
Runs are resumable: finished (method, fraction, seed) rows are skipped.
"""
import copy
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import (CONFIG, DEVICE, USE_AMP, augment_batch, batches, build_backbone,
                    build_classifier_head, classification_metrics, finetune_transform, load_data,
                    normalize, out, predict_proba, save_json, set_seed, stratified_subset, to_tensor)

METHODS = ["ImageNet (supervised baseline)", "SimCLR (ours)"]


def build_model(method, n_classes):
    bb = build_backbone("imagenet" if method.startswith("ImageNet") else None)
    if method.startswith("SimCLR"):
        bb.load_state_dict(torch.load(out("models", "simclr_backbone.pt"), map_location=DEVICE))
    return bb, build_classifier_head(n_classes)


def main():
    data = load_data()
    n_classes = int(data["y_train"].max() + 1)
    csv = out("results", "finetune.csv")
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {(r["method"], r["label_fraction"], r["seed"]) for r in rows}
    aug = finetune_transform()
    bs = CONFIG["ft_batch"]

    for frac in CONFIG["ft_fractions"]:
        for seed in CONFIG["ft_seeds"]:
            for method in METHODS:
                if (method, frac, seed) in done:
                    continue
                set_seed(seed)
                idx = stratified_subset(data["y_train"], frac, seed)
                xs, ys = data["x_train"][idx], data["y_train"][idx]
                epochs = CONFIG["ft_max_epochs"][frac]
                steps = epochs * math.ceil(len(xs) / bs)
                bb, head = build_model(method, n_classes)
                params = list(bb.parameters()) + list(head.parameters())
                opt = torch.optim.Adam(params, lr=CONFIG["ft_lr"])
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
                scaler = torch.amp.GradScaler(enabled=USE_AMP)

                hist = {"loss": [], "accuracy": [], "val_accuracy": []}
                best, best_state, wait = -1.0, None, 0
                t0 = time.time()
                for epoch in range(epochs):
                    bb.train()
                    head.train()
                    tl, tc, tn = 0.0, 0, 0
                    for b in batches(len(xs), bs, shuffle=True, seed=seed * 1000 + epoch):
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
                        tc += (logits.argmax(1) == y).sum().item()
                        tn += len(b)
                    val_acc = float((predict_proba(bb, head, data["x_val"]).argmax(1) == data["y_val"]).mean())
                    hist["loss"].append(tl / tn)
                    hist["accuracy"].append(tc / tn)
                    hist["val_accuracy"].append(val_acc)
                    print(f"  {method} | {frac:.0%} | seed {seed} | epoch {epoch + 1}/{epochs} | "
                          f"loss {tl / tn:.4f} | acc {tc / tn:.4f} | val_acc {val_acc:.4f}", flush=True)
                    if val_acc > best:
                        best, wait = val_acc, 0
                        best_state = (copy.deepcopy(bb.state_dict()), copy.deepcopy(head.state_dict()))
                    else:
                        wait += 1
                    # Early stopping (patience), never in the first half of the epochs.
                    if epoch + 1 >= epochs // 2 and wait >= CONFIG["ft_patience"]:
                        break
                bb.load_state_dict(best_state[0])
                head.load_state_dict(best_state[1])
                minutes = (time.time() - t0) / 60

                prob = predict_proba(bb, head, data["x_test"])
                m = classification_metrics(data["y_test"], prob.argmax(1), prob)
                tag = f"{method.split()[0].lower()}_f{frac}_s{seed}"
                np.save(out("predictions", f"{tag}.npy"), prob)
                save_json(hist, out("histories", f"{tag}.json"))
                if frac == 1.0 and seed == CONFIG["ft_seeds"][0]:
                    torch.save(bb.state_dict(), out("models", f"ft_{method.split()[0].lower()}_backbone.pt"))
                    torch.save(head.state_dict(), out("models", f"ft_{method.split()[0].lower()}_head.pt"))
                rows.append({"method": method, "label_fraction": frac, "n_labels": len(idx), "seed": seed,
                             "epochs_run": len(hist["loss"]), "train_minutes": minutes, **m})
                pd.DataFrame(rows).to_csv(csv, index=False)
                print(rows[-1], flush=True)
                del bb, head, opt, best_state
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
