"""Linear evaluation: frozen backbone features + logistic regression (PyTorch backbones).

Standard protocol for judging self-supervised representations. Compares three
EfficientNetB0 backbones (random init, ImageNet, ImageNet+SimCLR) across label
fractions and seeds.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import (CONFIG, DEVICE, build_backbone, classification_metrics, extract_features,
                    load_data, out, set_seed, stratified_subset)


def get_backbone(name):
    if name == "Random init":
        set_seed(0)
        return build_backbone(None)
    if name == "ImageNet":
        return build_backbone("imagenet")
    bb = build_backbone(None)
    bb.load_state_dict(torch.load(out("models", "simclr_backbone.pt"), map_location=DEVICE))
    return bb


def main():
    data = load_data()
    rows = []
    for name in ["Random init", "ImageNet", "SimCLR (ours)"]:
        bb = get_backbone(name)
        feats = {s: extract_features(bb, data[f"x_{s}"]) for s in ("train", "val", "test")}
        np.savez(out("features", f"{name.split()[0].lower()}.npz"), **feats,
                 y_test=data["y_test"], y_train=data["y_train"])
        for frac in CONFIG["lin_fractions"]:
            for seed in CONFIG["lin_seeds"]:
                idx = stratified_subset(data["y_train"], frac, seed)
                sc = StandardScaler().fit(feats["train"][idx])
                clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
                clf.fit(sc.transform(feats["train"][idx]), data["y_train"][idx])
                prob = clf.predict_proba(sc.transform(feats["test"]))
                m = classification_metrics(data["y_test"], prob.argmax(1), prob)
                rows.append({"backbone": name, "label_fraction": frac, "n_labels": len(idx), "seed": seed, **m})
                print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out("results", "linear_eval.csv"), index=False)
        del bb
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
