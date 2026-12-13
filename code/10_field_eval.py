"""Field-image evaluation on PlantDoc tomato leaves (8 classes shared with PlantVillage).

(a) Lab -> field: each initialisation (ImageNet, SimCLR, BYOL, SimSiam) is fine-tuned on all
    9,000 labelled PlantVillage training images (same recipe as 04_finetune.py, 3 seeds) and then
    tested, without any further training, on all PlantDoc tomato images. This measures how well
    models trained on laboratory images generalise to field photographs.
(b) Few field labels: each initialisation is fine-tuned on a small labelled PlantDoc training set
    (60% of the images, stratified; 10% for validation) and tested on the remaining 30%,
    repeated over 5 random splits. This is the realistic case of a few labelled field images.

Results: results/field_lab_to_field.csv and results/field_finetune.csv (resumable).
"""
import numpy as np
import pandas as pd
import torch

from common import CONFIG, classification_metrics, load_data, out, predict_proba, save_json, set_seed
from extra import (FIELD_FT_EPOCHS, FIELD_FT_SEEDS, FIELD_SEEDS, available_backbones, finetune,
                   load_backbone, load_plantdoc, stratified_split)


def field_metrics(y, prob, classes):
    """Metrics on the shared classes. 'accuracy_all' lets the model pick any of the 10 PlantVillage
    classes (target spot / spider mites count as errors); 'accuracy' restricts it to the 8 shared ones."""
    pred_all = prob.argmax(1)
    sub = prob[:, classes]
    sub = sub / sub.sum(1, keepdims=True)
    remap = {c: i for i, c in enumerate(classes)}
    y8 = np.array([remap[v] for v in y])
    m = classification_metrics(y8, sub.argmax(1), sub)
    m["accuracy_all"] = float((pred_all == y).mean())
    return m


def lab_to_field(data, pd_data, names):
    csv = out("results", "field_lab_to_field.csv")
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {(r["method"], r["seed"]) for r in rows}
    classes = sorted(np.unique(pd_data["y"]).tolist())
    n_classes = int(data["y_train"].max() + 1)
    for seed in FIELD_SEEDS:
        for name in names:
            if (name, seed) in done:
                continue
            set_seed(seed)
            bb, head, hist = finetune(load_backbone(name), data["x_train"], data["y_train"], data["x_val"], data["y_val"],
                                      n_classes, CONFIG["ft_max_epochs"][1.0], seed)
            lab_acc = float((predict_proba(bb, head, data["x_test"]).argmax(1) == data["y_test"]).mean())
            prob = predict_proba(bb, head, pd_data["x"])
            np.save(out("predictions", f"field_l2f_{name.lower()}_s{seed}.npy"), prob)
            rows.append({"method": name, "seed": seed, "n_test": len(prob), "plantvillage_test_accuracy": lab_acc,
                         **field_metrics(pd_data["y"], prob, classes)})
            pd.DataFrame(rows).to_csv(csv, index=False)
            print(rows[-1], flush=True)
            del bb, head
            torch.cuda.empty_cache()


def field_finetune(pd_data, names):
    csv = out("results", "field_finetune.csv")
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {(r["method"], r["seed"]) for r in rows}
    classes = sorted(np.unique(pd_data["y"]).tolist())
    remap = np.full(int(max(classes)) + 1, -1)
    remap[classes] = np.arange(len(classes))
    y = remap[pd_data["y"]]
    x = pd_data["x"]
    for seed in FIELD_FT_SEEDS:
        tr, va, te = stratified_split(y, seed)
        for name in names + ["Random"]:
            if (name, seed) in done:
                continue
            set_seed(seed)
            bb, head, hist = finetune(load_backbone(name), x[tr], y[tr], x[va], y[va], len(classes), FIELD_FT_EPOCHS, seed)
            prob = predict_proba(bb, head, x[te])
            m = classification_metrics(y[te], prob.argmax(1), prob)
            np.save(out("predictions", f"field_ft_{name.lower()}_s{seed}.npy"), prob)
            save_json(hist, out("histories", f"field_ft_{name.lower()}_s{seed}.json"))
            rows.append({"method": name, "seed": seed, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                         "epochs_run": len(hist["loss"]), **m})
            pd.DataFrame(rows).to_csv(csv, index=False)
            print(rows[-1], flush=True)
            del bb, head
            torch.cuda.empty_cache()


def main():
    names = available_backbones()
    print("Initialisations:", names)
    pd_data = load_plantdoc()
    print("PlantDoc tomato images:", len(pd_data["y"]), "per class:", np.bincount(pd_data["y"]))
    field_finetune(pd_data, names)          # fast (small data): run first
    lab_to_field(load_data(), pd_data, names)


if __name__ == "__main__":
    main()
