"""Comparative figures for all four initialisations (ImageNet, SimCLR, BYOL, SimSiam).

1. figures/fig_tsne_all.png      t-SNE of frozen PlantVillage test features, one panel per backbone,
                                 with the silhouette score (cosine) in each title.
   tables/table_silhouette_all.{md,csv}
2. figures/fig_gradcam_all.png   Grad-CAM of the models fine-tuned on 100% of the PlantVillage labels,
                                 rows = initialisations, columns = the same PlantVillage test images.
3. figures/fig_gradcam_field.png The same models on PlantDoc field images (without any field training),
                                 to show where the laboratory-trained models look in cluttered photos.

Fine-tuned models for ImageNet and SimCLR were saved by 04_finetune.py (100% labels, seed 0).
BYOL and SimSiam models are fine-tuned here once with the identical recipe (about 10 min each on
an RTX 2080 Ti) and saved to models/ft_byol_*.pt and models/ft_simsiam_*.pt.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import (CONFIG, DEVICE, SHORT_NAMES, build_backbone, build_classifier_head, class_names,  # noqa: E402
                    extract_features, load_data, out, set_seed)
from extra import COLORS, available_backbones, finetune, load_backbone, load_plantdoc  # noqa: E402

TXT = "#333333"
FEATURE_FILE = {"ImageNet": "imagenet.npz", "SimCLR": "simclr.npz", "BYOL": "byol.npz", "SimSiam": "simsiam.npz"}
GRADCAM = __import__("importlib").import_module("06_gradcam").gradcam


def tsne_figure(data, names):
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    cls = [SHORT_NAMES.get(c, c) for c in class_names()]
    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, len(names), figsize=(4.1 * len(names), 4.3))
    axes = np.atleast_1d(axes)
    rows = []
    for ax, name in zip(axes, names):
        f = out("features", FEATURE_FILE[name])
        if f.exists():
            x = np.load(f)["test"]
        else:
            x = extract_features(load_backbone(name), data["x_test"])
        y = data["y_test"]
        sil = float(silhouette_score(x, y, metric="cosine"))
        rows.append({"Backbone": name, "Silhouette (cosine, test set)": round(sil, 3)})
        emb = TSNE(n_components=2, init="pca", random_state=0, perplexity=min(30, len(x) // 4)).fit_transform(x)
        for c in range(len(cls)):
            m = y == c
            ax.scatter(emb[m, 0], emb[m, 1], s=5, color=cmap(c), label=cls[c], alpha=0.85, linewidths=0)
        ax.set_title(f"{name}  (silhouette {sil:.2f})", loc="left", fontsize=11, color=COLORS[name])
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, markerscale=3, fontsize=8)
    fig.suptitle("t-SNE of frozen EfficientNet-B0 features, PlantVillage test set (no labels used)", fontsize=11, x=0.02,
                 y=1.04, ha="left", color=TXT)
    fig.savefig(out("figures", "fig_tsne_all.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    t = pd.DataFrame(rows)
    t.to_csv(out("tables", "table_silhouette_all.csv"), index=False)
    out("tables", "table_silhouette_all.md").write_text(t.to_markdown(index=False), encoding="utf-8")
    print(t.to_markdown(index=False))


def finetuned_model(name, data):
    tag = name.lower()
    fb, fh = out("models", f"ft_{tag}_backbone.pt"), out("models", f"ft_{tag}_head.pt")
    n_classes = int(data["y_train"].max() + 1)
    head = build_classifier_head(n_classes)
    if fb.exists() and fh.exists():
        bb = build_backbone(None)
        bb.load_state_dict(torch.load(fb, map_location=DEVICE))
        head.load_state_dict(torch.load(fh, map_location=DEVICE))
    else:
        print(f"Fine-tuning {name} on 100% labels (seed {CONFIG['ft_seeds'][0]}) for Grad-CAM ...", flush=True)
        seed = CONFIG["ft_seeds"][0]
        set_seed(seed)
        bb, head, _ = finetune(load_backbone(name), data["x_train"], data["y_train"], data["x_val"], data["y_val"],
                               n_classes, CONFIG["ft_max_epochs"][1.0], seed)
        torch.save(bb.state_dict(), fb)
        torch.save(head.state_dict(), fh)
    bb.eval()
    head.eval()
    return bb, head


def gradcam_grid(models, images, labels, title, fname, cls):
    rows, cols = len(models), len(images)
    fig, axes = plt.subplots(rows, cols, figsize=(2.15 * cols, 2.35 * rows))
    axes = np.atleast_2d(axes)
    for r, (name, (bb, head)) in enumerate(models.items()):
        for c, (img, lab) in enumerate(zip(images, labels)):
            ax = axes[r, c]
            cam, pred, p = GRADCAM(bb, head, img)
            ax.imshow(img)
            ax.imshow(cam, cmap="jet", alpha=0.4)
            ok = pred == lab
            ax.set_title(f"Pred: {cls[pred]} ({p:.2f})", fontsize=7, color="#191919" if ok else "#dc3c3d")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c == 0:
                ax.set_ylabel(name, fontsize=10, color=COLORS[name], fontweight="bold")
            if r == 0:
                ax.text(0.5, 1.17, f"True: {cls[lab]}", transform=ax.transAxes, ha="center", fontsize=8, color=TXT)
    fig.suptitle(title, fontsize=11, color=TXT, y=1.0)
    fig.tight_layout()
    fig.savefig(out("figures", fname), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", fname)


def main():
    data = load_data()
    names = [n for n in ("ImageNet", "SimCLR", "BYOL", "SimSiam") if n in available_backbones()]
    print("Backbones:", names)
    tsne_figure(data, names)

    cls = [SHORT_NAMES.get(c, c) for c in class_names()]
    models = {n: finetuned_model(n, data) for n in names}
    # PlantVillage: the first test image of 6 classes, identical for every row
    pick = [0, 1, 2, 3, 4, 7] if len(cls) == 10 else list(range(min(6, len(cls))))
    idx = [int(np.where(data["y_test"] == c)[0][0]) for c in pick]
    gradcam_grid(models, data["x_test"][idx], data["y_test"][idx],
                 "Grad-CAM, models fine-tuned on 100% of the PlantVillage labels (same test images in every row)",
                 "fig_gradcam_all.png", cls)
    # PlantDoc: one field image per class for 6 shared classes (fixed choice, seed 0)
    pd_data = load_plantdoc()
    rng = np.random.RandomState(0)
    shared = [c for c in pick if c in set(pd_data["y"].tolist())] or sorted(set(pd_data["y"].tolist()))[:6]
    fidx = [int(rng.choice(np.where(pd_data["y"] == c)[0])) for c in shared]
    gradcam_grid(models, pd_data["x"][fidx], pd_data["y"][fidx],
                 "Grad-CAM on PlantDoc field images, same models (trained on PlantVillage only)",
                 "fig_gradcam_field.png", cls)


if __name__ == "__main__":
    main()
