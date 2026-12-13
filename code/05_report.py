"""Build the paper's result tables (CSV + Markdown) and figures (PNG, 300 dpi)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import (classification_report, confusion_matrix,  # noqa: E402
                             roc_curve, auc)

from common import CONFIG, SHORT_NAMES, class_names, load_data, out  # noqa: E402

# Colours follow the entity in every figure.
C = {"ImageNet": "#257de0", "SimCLR": "#f47230", "Random": "#8c8c8c"}
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#555555", "#aaaaaa"]
MARKERS = ["o", "o", "o", "o", "o", "o", "o", "o", "^", "s"]
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
    "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def key(name):
    return name.split()[0].replace("Random", "Random")


def ms(x):
    return f"{100 * x.mean():.2f} ± {100 * x.std(ddof=1):.2f}" if len(x) > 1 else f"{100 * x.mean():.2f}"


def write_table(df, name, caption):
    df.to_csv(out("tables", f"{name}.csv"), index=False)
    with open(out("tables", f"{name}.md"), "w", encoding="utf-8") as f:
        f.write(f"**{caption}**\n\n" + df.to_markdown(index=False) + "\n")


def pct(f):
    return f"{int(round(f * 100))}%"


def main():
    names = [SHORT_NAMES.get(c, c) for c in class_names()]
    data = load_data()
    y_test = data["y_test"]
    lin = pd.read_csv(out("results", "linear_eval.csv"))
    ft = pd.read_csv(out("results", "finetune.csv"))
    seed0 = CONFIG["ft_seeds"][0]

    # ---------------- Table: dataset and split ----------------
    rows = []
    for i, n in enumerate(names):
        rows.append({"Class": n, "Pre-training / fine-tuning pool": int((data["y_train"] == i).sum()),
                     "Validation (model selection)": int((data["y_val"] == i).sum()),
                     "Test": int((y_test == i).sum())})
    df = pd.DataFrame(rows)
    df.loc[len(df)] = {"Class": "Total", **{c: int(df[c].sum()) for c in df.columns[1:]}}
    write_table(df, "table_dataset_split", "Table: images per class in each split")

    # ---------------- Table: linear evaluation ----------------
    t = (lin.groupby(["backbone", "label_fraction"])
         .agg(n_labels=("n_labels", "first"), acc=("accuracy", ms), f1=("f1_macro", ms), mcc=("mcc", ms))
         .reset_index())
    t["label_fraction"] = t["label_fraction"].map(pct)
    t.columns = ["Backbone", "Labels used", "Labelled images", "Accuracy (%)", "Macro F1 (%)", "MCC (×100)"]
    write_table(t, "table_linear_eval",
                f"Table: linear evaluation on the test set (mean ± SD over {lin.seed.nunique()} seeds)")

    # ---------------- Table: fine-tuning ----------------
    agg = {"n_labels": ("n_labels", "first")}
    for m in ["accuracy", "precision_macro", "recall_macro", "specificity_macro", "f1_macro", "mcc", "auc_macro_ovr"]:
        agg[m] = (m, ms)
    t = ft.groupby(["method", "label_fraction"]).agg(**agg).reset_index()
    t["label_fraction"] = t["label_fraction"].map(pct)
    t.columns = ["Method", "Labels used", "Labelled images", "Accuracy (%)", "Precision (%)", "Recall (%)",
                 "Specificity (%)", "F1 (%)", "MCC (×100)", "AUC (×100)"]
    write_table(t, "table_finetune",
                f"Table: end-to-end fine-tuning on the test set (macro averages, mean ± SD over {ft.seed.nunique()} seeds)")

    # ---------------- Table: significance tests ----------------
    sig = []
    for frac in sorted(ft.label_fraction.unique()):
        a = ft[(ft.label_fraction == frac) & ft.method.str.startswith("ImageNet")].sort_values("seed").accuracy.values
        b = ft[(ft.label_fraction == frac) & ft.method.str.startswith("SimCLR")].sort_values("seed").accuracy.values
        p_t = stats.ttest_rel(b, a).pvalue if len(a) > 1 and len(a) == len(b) else float("nan")
        pa = np.load(out("predictions", f"imagenet_f{frac}_s{seed0}.npy")).argmax(1)
        pb = np.load(out("predictions", f"simclr_f{frac}_s{seed0}.npy")).argmax(1)
        n01 = int(((pa == y_test) & (pb != y_test)).sum())
        n10 = int(((pa != y_test) & (pb == y_test)).sum())
        p_mc = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
        sig.append({"Labels used": pct(frac), "Mean accuracy difference SimCLR − ImageNet (pp)":
                    f"{100 * (b.mean() - a.mean()):+.2f}", "Paired t-test p (over seeds)": f"{p_t:.3g}",
                    f"McNemar exact p (seed {seed0})": f"{p_mc:.3g}",
                    "Only ImageNet correct": n01, "Only SimCLR correct": n10})
    write_table(pd.DataFrame(sig), "table_significance", "Table: SimCLR vs ImageNet fine-tuning, significance tests")

    # ---------------- Per-class table (100% labels, seed 0) ----------------
    per = []
    for tag, label in [("imagenet", "ImageNet"), ("simclr", "SimCLR")]:
        p = np.load(out("predictions", f"{tag}_f1.0_s{seed0}.npy")).argmax(1)
        rep = classification_report(y_test, p, target_names=names, output_dict=True, zero_division=0)
        for n in names:
            per.append({"Class": n, "Method": label, "Precision": round(rep[n]["precision"], 3),
                        "Recall": round(rep[n]["recall"], 3), "F1": round(rep[n]["f1-score"], 3),
                        "Support": int(rep[n]["support"])})
    per = pd.DataFrame(per)
    wide = per.pivot(index="Class", columns="Method", values=["Precision", "Recall", "F1"])
    wide.columns = [f"{b} {a}" for a, b in wide.columns]
    wide = wide.reindex(names).reset_index()
    wide.insert(len(wide.columns), "Support", per[per.Method == "SimCLR"].set_index("Class").reindex(names)["Support"].values)
    write_table(wide, "table_per_class", f"Table: per-class results, 100% labels, seed {seed0}")

    # ---------------- Figure: label efficiency ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, df, col, title, groups in [
        (axes[0], lin, "backbone", "Linear evaluation (frozen backbone)",
         [("Random init", "Random", "Random init"), ("ImageNet", "ImageNet", "ImageNet"),
          ("SimCLR (ours)", "SimCLR", "SimCLR (ours)")]),
        (axes[1], ft, "method", "End-to-end fine-tuning",
         [("ImageNet (supervised baseline)", "ImageNet", "ImageNet (baseline)"),
          ("SimCLR (ours)", "SimCLR", "SimCLR (ours)")])]:
        for name, ck, label in groups:
            g = df[df[col] == name].groupby("label_fraction").accuracy
            mu, sd = 100 * g.mean(), 100 * g.std(ddof=1).fillna(0)
            ax.errorbar(mu.index * 100, mu.values, yerr=sd.values, color=C[ck], lw=2, marker="o", ms=6,
                        capsize=3, label=label, mec="white", mew=1)
        ax.set_xscale("log")
        fr = sorted(df.label_fraction.unique())
        ax.set_xticks([f * 100 for f in fr])
        ax.set_xticklabels([pct(f) for f in fr])
        ax.set_xlabel("Labelled training images used")
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title(title, color=TXT, loc="left", fontsize=11)
        ax.legend(loc="lower right")
    fig.savefig(out("figures", "fig_label_efficiency.png"))
    plt.close(fig)

    # ---------------- Figure: SimCLR pre-training curve ----------------
    h = pd.DataFrame(json.load(open(out("results", "simclr_history.json"), encoding="utf-8")))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].plot(h.epoch, h.loss, color=C["SimCLR"], lw=2, marker="o", ms=5)
    axes[0].set(xlabel="Epoch", ylabel="NT-Xent loss")
    axes[0].set_title("Contrastive loss", loc="left", color=TXT, fontsize=11)
    axes[1].plot(h.epoch, 100 * h.contrastive_acc, color=C["SimCLR"], lw=2, marker="o", ms=5)
    axes[1].set(xlabel="Epoch", ylabel="Positive pair ranked first (%)")
    axes[1].set_title("Contrastive accuracy (in batch)", loc="left", color=TXT, fontsize=11)
    fig.savefig(out("figures", "fig_simclr_pretraining.png"))
    plt.close(fig)

    # ---------------- Figure: confusion matrices ----------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"wspace": 0.45})
    for ax, tag, label in [(axes[0], "imagenet", "ImageNet (baseline)"), (axes[1], "simclr", "SimCLR (ours)")]:
        p = np.load(out("predictions", f"{tag}_f1.0_s{seed0}.npy")).argmax(1)
        cm = confusion_matrix(y_test, p)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum(1).max())
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                            color="white" if cm[i, j] > 0.5 * cm.sum(1).max() else TXT)
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.grid(False)
        ax.set_title(f"{label}, 100% labels", loc="left", color=TXT, fontsize=11)
    fig.savefig(out("figures", "fig_confusion_matrices.png"))
    plt.close(fig)

    # ---------------- Figure: per-class F1 ----------------
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = np.arange(len(names))
    w = 0.38
    for k, (lab, ck) in enumerate([("ImageNet", "ImageNet"), ("SimCLR", "SimCLR")]):
        v = per[per.Method == lab].set_index("Class").reindex(names).F1.values
        ax.bar(x + (k - 0.5) * (w + 0.02), v, w, color=C[ck], label=lab + (" (ours)" if lab == "SimCLR" else " (baseline)"))
    lo = per.F1.min()
    ax.set_ylim(max(0, lo - 0.05), 1.0)
    ax.set_xticks(x, names, rotation=30, ha="right")
    ax.set_ylabel("F1 score (test)")
    ax.legend(loc="lower left", ncols=2)
    ax.set_title(f"Per-class F1, 100% labels, seed {seed0}", loc="left", color=TXT, fontsize=11)
    fig.savefig(out("figures", "fig_per_class_f1.png"))
    plt.close(fig)

    # ---------------- Figure: ROC (SimCLR, 100%) ----------------
    prob = np.load(out("predictions", f"simclr_f1.0_s{seed0}.npy"))
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, n in enumerate(names):
        fpr, tpr, _ = roc_curve(y_test == i, prob[:, i])
        ax.plot(fpr, tpr, lw=1.6, color=CAT[i], label=f"{n} (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate")
    ax.set_title("One-vs-rest ROC, SimCLR (ours), 100% labels", loc="left", color=TXT, fontsize=11)
    ax.legend(fontsize=7, loc="lower right")
    fig.savefig(out("figures", "fig_roc_simclr.png"))
    plt.close(fig)

    # ---------------- Figure: t-SNE of frozen features ----------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, f, label in [(axes[0], "imagenet", "ImageNet features"), (axes[1], "simclr", "SimCLR features (ours)")]:
        z = np.load(out("features", f"{f}.npz"))
        emb = TSNE(n_components=2, init="pca", random_state=0, perplexity=30).fit_transform(z["test"])
        for i, n in enumerate(names):
            s = z["y_test"] == i
            ax.scatter(emb[s, 0], emb[s, 1], s=10, color=CAT[i], marker=MARKERS[i], label=n,
                       edgecolors="white", linewidths=0.3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(label + " (frozen, test set)", loc="left", color=TXT, fontsize=11)
    axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=1.6)
    fig.savefig(out("figures", "fig_tsne.png"))
    plt.close(fig)

    # ---------------- Figure: training curves ----------------
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for tag, ck, lab in [("imagenet", "ImageNet", "ImageNet (baseline)"), ("simclr", "SimCLR", "SimCLR (ours)")]:
        hh = json.load(open(out("histories", f"{tag}_f1.0_s{seed0}.json"), encoding="utf-8"))
        e = np.arange(1, len(hh["val_accuracy"]) + 1)
        ax.plot(e, 100 * np.array(hh["val_accuracy"]), color=C[ck], lw=2, marker="o", ms=5, label=lab + " validation")
        ax.plot(e, 100 * np.array(hh["accuracy"]), color=C[ck], lw=1.5, ls="--", label=lab + " training")
    ax.set(xlabel="Epoch", ylabel="Accuracy (%)")
    ax.set_title(f"Fine-tuning curves, 100% labels, seed {seed0}", loc="left", color=TXT, fontsize=11)
    ax.legend(fontsize=8)
    fig.savefig(out("figures", "fig_finetune_curves.png"))
    plt.close(fig)

    print(open(out("tables", "table_linear_eval.md"), encoding="utf-8").read())
    print(open(out("tables", "table_finetune.md"), encoding="utf-8").read())
    print(open(out("tables", "table_significance.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
