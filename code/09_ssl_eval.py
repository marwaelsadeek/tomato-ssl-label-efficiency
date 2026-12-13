"""Linear evaluation and fine-tuning of the BYOL and SimSiam backbones.

Same protocol as 03_linear_eval.py and 04_finetune.py: same label fractions, seeds,
labelled subsets, classifier head, augmentations, optimiser and early stopping.
The ImageNet and SimCLR results are read from the earlier runs, so they are not repeated.
Results: results/linear_eval_ssl.csv and results/finetune_ssl.csv (resumable).
"""
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import (CONFIG, classification_metrics, extract_features, load_data, out, predict_proba,
                    save_json, set_seed, stratified_subset)
from extra import BACKBONES, finetune, load_backbone

NEW = [n for n in ("BYOL", "SimSiam") if out("models", BACKBONES[n]).exists()]


def linear_eval(data):
    csv = out("results", "linear_eval_ssl.csv")
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {r["backbone"] for r in rows}
    for name in NEW:
        if name in done:
            continue
        bb = load_backbone(name)
        feats = {s: extract_features(bb, data[f"x_{s}"]) for s in ("train", "test")}
        np.savez(out("features", f"{name.lower()}.npz"), **feats, y_test=data["y_test"], y_train=data["y_train"])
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
        pd.DataFrame(rows).to_csv(csv, index=False)
        del bb
        torch.cuda.empty_cache()


def fine_tune(data):
    csv = out("results", "finetune_ssl.csv")
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {(r["method"], r["label_fraction"], r["seed"]) for r in rows}
    n_classes = int(data["y_train"].max() + 1)
    for frac in CONFIG["ft_fractions"]:
        for seed in CONFIG["ft_seeds"]:
            for name in NEW:
                if (name, frac, seed) in done:
                    continue
                set_seed(seed)
                idx = stratified_subset(data["y_train"], frac, seed)
                bb = load_backbone(name)
                bb, head, hist = finetune(bb, data["x_train"][idx], data["y_train"][idx], data["x_val"], data["y_val"],
                                          n_classes, CONFIG["ft_max_epochs"][frac], seed)
                prob = predict_proba(bb, head, data["x_test"])
                m = classification_metrics(data["y_test"], prob.argmax(1), prob)
                tag = f"{name.lower()}_f{frac}_s{seed}"
                np.save(out("predictions", f"{tag}.npy"), prob)
                save_json(hist, out("histories", f"{tag}.json"))
                rows.append({"method": name, "label_fraction": frac, "n_labels": len(idx), "seed": seed,
                             "epochs_run": len(hist["loss"]), "train_minutes": hist["minutes"], **m})
                pd.DataFrame(rows).to_csv(csv, index=False)
                print(rows[-1], flush=True)
                del bb, head
                torch.cuda.empty_cache()


def main():
    if not NEW:
        print("No BYOL/SimSiam weights found: run 08_ssl_pretrain.py first.")
        return
    data = load_data()
    linear_eval(data)
    fine_tune(data)


if __name__ == "__main__":
    main()
