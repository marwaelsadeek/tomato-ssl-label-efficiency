"""Comparison with general-purpose foundation models (DINOv2 and CLIP), frozen features.

Reviewers will ask whether in-domain self-supervised pre-training of a small CNN is still useful
when large pre-trained vision models can be downloaded. This script answers it with the linear
protocol of 03_linear_eval.py (frozen features + logistic regression, same label fractions, seeds
and labelled subsets), so the numbers are directly comparable with Table 6 of the paper.

Models (timm weights, downloaded once from the Hugging Face hub):
  DINOv2 ViT-S/14  (22 M parameters, self-supervised on 142 M curated images)
  DINOv2 ViT-B/14  (86 M parameters)
  CLIP ViT-B/16    (86 M parameters, image-text pre-training on 400 M pairs)
Choose a subset with the environment variable FOUNDATION_MODELS, e.g. "DINOv2-S,CLIP-B".

The cached 160 px images are resized to 224 px (bicubic) for the ViTs, so every model sees the
same image content. Each model is normalised with its own mean / std.

Three evaluations, all with frozen features, for the foundation models AND the EfficientNet-B0
backbones of this study (ImageNet, SimCLR, BYOL, SimSiam), so everything uses one protocol:
  (A) PlantVillage linear evaluation, 1-100% labels, 5 seeds  -> results/linear_eval_foundation.csv
  (B) lab -> field: classifier trained on all 9,000 PlantVillage images, tested on PlantDoc
      (predictions restricted to the 8 shared classes)          -> results/field_linear_l2f.csv
  (C) few field labels: classifier trained on the PlantDoc training part of the same 5 random
      splits as 10_field_eval.py, tested on the 30% test part    -> results/field_linear_few.csv
Also writes results/foundation_models.csv (parameters, feature size, extraction time).
Run 14_report_foundation.py afterwards for the tables, statistics and figure.
"""
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import (CONFIG, DEVICE, FAST, USE_AMP, batches, classification_metrics, extract_features, load_data,
                    out, stratified_subset)
from extra import available_backbones, load_backbone, load_plantdoc, stratified_split

FOUNDATION = {
    "DINOv2-S": "vit_small_patch14_dinov2.lvd142m",
    "DINOv2-B": "vit_base_patch14_dinov2.lvd142m",
    "CLIP-B": "vit_base_patch16_clip_224.openai",
}
_sel = [m.strip() for m in os.environ.get("FOUNDATION_MODELS", ",".join(FOUNDATION)).split(",") if m.strip()]
FOUNDATION = {k: v for k, v in FOUNDATION.items() if k in _sel}
VIT_SIZE = 224
PRETRAINED = os.environ.get("FOUNDATION_PRETRAINED", "1") == "1"  # 0 only for offline smoke tests


def build_foundation(timm_name):
    import timm
    kw = {"img_size": VIT_SIZE} if "dinov2" in timm_name else {}
    m = timm.create_model(timm_name, pretrained=PRETRAINED, num_classes=0, **kw).to(DEVICE).eval()
    cfg = m.pretrained_cfg
    mean = torch.tensor(cfg["mean"], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=DEVICE).view(1, 3, 1, 1)
    return m, mean, std


@torch.no_grad()
def foundation_features(model, mean, std, x_uint8, batch_size=64):
    out_ = []
    for b in batches(len(x_uint8), batch_size):
        x = torch.from_numpy(x_uint8[b]).to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(VIT_SIZE, VIT_SIZE), mode="bicubic", align_corners=False).clamp(0, 1)
        with torch.autocast(DEVICE.type, enabled=USE_AMP):
            f = model((x - mean) / std)
        out_.append(f.float().cpu())
    return torch.cat(out_).numpy()


def get_features(name, data, pd_data):
    """Frozen features of PlantVillage train/val/test and of PlantDoc, cached in features/."""
    path = out("features", f"frozen_{name.lower().replace('/', '')}{'_fast' if FAST else ''}.npz")
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}, None
    t0 = time.time()
    if name in FOUNDATION:
        model, mean, std = build_foundation(FOUNDATION[name])
        fx = lambda x: foundation_features(model, mean, std, x)  # noqa: E731
        n_params = sum(p.numel() for p in model.parameters())
    else:
        model = load_backbone(name)
        fx = lambda x: extract_features(model, x)  # noqa: E731
        n_params = sum(p.numel() for p in model.parameters())
    feats = {s: fx(data[f"x_{s}"]) for s in ("train", "test")}
    feats["plantdoc"] = fx(pd_data["x"])
    minutes = (time.time() - t0) / 60
    np.savez(path, **feats)
    info = {"model": name, "params_millions": n_params / 1e6, "feature_dim": feats["train"].shape[1],
            "extraction_minutes": minutes, "images": sum(len(v) for v in feats.values())}
    del model
    torch.cuda.empty_cache()
    return feats, info


def logreg(xtr, ytr, xte, seed):
    sc = StandardScaler().fit(xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
    clf.fit(sc.transform(xtr), ytr)
    return clf.predict_proba(sc.transform(xte)), clf.classes_


def main():
    data = load_data()
    pd_data = load_plantdoc()
    names = list(FOUNDATION) + [n for n in available_backbones()]
    print("Backbones:", names, flush=True)
    classes = sorted(np.unique(pd_data["y"]).tolist())  # PlantVillage indices of the 8 shared classes
    remap = np.full(int(max(classes)) + 1, -1)
    remap[classes] = np.arange(len(classes))
    y8 = remap[pd_data["y"]]

    csv_a, csv_b, csv_c, csv_i = (out("results", f) for f in ("linear_eval_foundation.csv", "field_linear_l2f.csv",
                                                              "field_linear_few.csv", "foundation_models.csv"))
    rows_a = pd.read_csv(csv_a).to_dict("records") if csv_a.exists() else []
    rows_b = pd.read_csv(csv_b).to_dict("records") if csv_b.exists() else []
    rows_c = pd.read_csv(csv_c).to_dict("records") if csv_c.exists() else []
    rows_i = pd.read_csv(csv_i).to_dict("records") if csv_i.exists() else []
    done_a = {r["backbone"] for r in rows_a}
    done_b = {r["backbone"] for r in rows_b}
    done_c = {r["backbone"] for r in rows_c}

    for name in names:
        if name in done_a and name in done_b and name in done_c:
            continue
        print(f"\n=== {name} ===", flush=True)
        feats, info = get_features(name, data, pd_data)
        if info and name not in {r["model"] for r in rows_i}:
            rows_i.append(info)
            pd.DataFrame(rows_i).to_csv(csv_i, index=False)

        # (A) PlantVillage linear evaluation (only the foundation models: the EfficientNet backbones
        #     already have it in linear_eval.csv / linear_eval_ssl.csv with the identical protocol).
        if name in FOUNDATION and name not in done_a:
            for frac in CONFIG["lin_fractions"]:
                for seed in CONFIG["lin_seeds"]:
                    idx = stratified_subset(data["y_train"], frac, seed)
                    prob, _ = logreg(feats["train"][idx], data["y_train"][idx], feats["test"], seed)
                    m = classification_metrics(data["y_test"], prob.argmax(1), prob)
                    rows_a.append({"backbone": name, "label_fraction": frac, "n_labels": len(idx), "seed": seed, **m})
                    print(f"  PV linear {frac:.0%} seed {seed}: {m['accuracy']:.4f}", flush=True)
            pd.DataFrame(rows_a).to_csv(csv_a, index=False)

        # (B) lab -> field
        if name not in done_b:
            prob, cls = logreg(feats["train"], data["y_train"], feats["plantdoc"], 0)
            pv_prob, _ = logreg(feats["train"], data["y_train"], feats["test"], 0)
            cols = [list(cls).index(c) for c in classes]
            sub = prob[:, cols] / prob[:, cols].sum(1, keepdims=True)
            m = classification_metrics(y8, sub.argmax(1), sub)
            m["accuracy_all"] = float((cls[prob.argmax(1)] == pd_data["y"]).mean())
            rows_b.append({"backbone": name, "n_test": len(y8),
                           "plantvillage_test_accuracy": float((pv_prob.argmax(1) == data["y_test"]).mean()), **m})
            pd.DataFrame(rows_b).to_csv(csv_b, index=False)
            print(f"  lab->field: {m['accuracy']:.4f}", flush=True)

        # (C) few field labels (same splits as 10_field_eval.py)
        if name not in done_c:
            seeds = [0, 1, 2, 3, 4] if not FAST else [0]
            for seed in seeds:
                tr, va, te = stratified_split(y8, seed)
                prob, _ = logreg(feats["plantdoc"][tr], y8[tr], feats["plantdoc"][te], seed)
                m = classification_metrics(y8[te], prob.argmax(1), prob)
                rows_c.append({"backbone": name, "seed": seed, "n_train": len(tr), "n_test": len(te), **m})
                print(f"  few field labels split {seed}: {m['accuracy']:.4f}", flush=True)
            pd.DataFrame(rows_c).to_csv(csv_c, index=False)
    print("\nDone. Now run 14_report_foundation.py", flush=True)


if __name__ == "__main__":
    main()
