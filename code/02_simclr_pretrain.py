"""SimCLR self-supervised pre-training of an ImageNet-initialised EfficientNetB0 (PyTorch).

Only the training images are used, and their labels are ignored. The held-out
validation images and the test images are never seen here.
"""
import math
import time

import numpy as np
import torch

from common import (CONFIG, DEVICE, USE_AMP, augment_batch, batches, build_backbone,
                    build_projection_head, load_data, normalize, nt_xent_loss, out,
                    save_json, set_seed, simclr_transform, to_tensor)


def main():
    hist_path, w_path = out("results", "simclr_history.json"), out("models", "simclr_backbone.pt")
    if w_path.exists() and hist_path.exists():
        import json
        if len(json.load(open(hist_path, encoding="utf-8"))) >= CONFIG["simclr_epochs"]:
            print("SimCLR pre-training already finished; skipping (delete", w_path, "to redo it).")
            return
    set_seed(0)
    data = load_data()
    x = data["x_train"]
    bs = CONFIG["simclr_batch"]
    steps_per_epoch = len(x) // bs
    total = steps_per_epoch * CONFIG["simclr_epochs"]

    backbone = build_backbone("imagenet")
    head = build_projection_head()
    params = list(backbone.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=CONFIG["simclr_lr"])
    warm = steps_per_epoch

    def lr_lambda(step):  # 1-epoch linear warm-up, then cosine decay
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler(enabled=USE_AMP)
    aug = simclr_transform()
    tau = CONFIG["temperature"]

    history = []
    t0 = time.time()
    for epoch in range(CONFIG["simclr_epochs"]):
        backbone.train()
        head.train()
        losses, accs = [], []
        for b in batches(len(x), bs, shuffle=True, seed=epoch, drop_last=True):
            imgs = to_tensor(x[b])
            v1 = normalize(augment_batch(imgs, aug))
            v2 = normalize(augment_batch(imgs, aug))
            with torch.autocast(DEVICE.type, enabled=USE_AMP):
                z1 = head(backbone(v1))
                z2 = head(backbone(v2))
            loss = nt_xent_loss(z1, z2, tau)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():  # contrastive accuracy: is the positive the most similar sample?
                a = torch.nn.functional.normalize(z1.float(), dim=1)
                c = torch.nn.functional.normalize(z2.float(), dim=1)
                acc = ((a @ c.t()).argmax(1) == torch.arange(len(a), device=a.device)).float().mean()
            losses.append(loss.item())
            accs.append(acc.item())
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)),
                        "contrastive_acc": float(np.mean(accs)), "minutes": (time.time() - t0) / 60})
        print(history[-1], flush=True)
        save_json(history, out("results", "simclr_history.json"))
        torch.save(backbone.state_dict(), out("models", "simclr_backbone.pt"))

    torch.save(head.state_dict(), out("models", "simclr_projection_head.pt"))
    print("done in %.1f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
