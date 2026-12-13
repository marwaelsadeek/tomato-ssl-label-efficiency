"""Tables and figures for the extension experiments (BYOL, SimSiam and PlantDoc field images).

Reads the earlier results (finetune.csv, linear_eval.csv) together with the new ones, so the
four initialisations are compared on identical data splits.
Writes tables/table_ssl_*.{md,csv}, tables/table_field_*.{md,csv} and figures/fig_ssl_*.png, fig_field.png.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from common import out  # noqa: E402
from extra import COLORS  # noqa: E402

TXT, GRID = "#333333", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#888888", "axes.labelcolor": TXT, "xtick.color": TXT,
                     "ytick.color": TXT, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
ORDER = ["ImageNet", "SimCLR", "BYOL", "SimSiam", "Random"]
pct = lambda f: f"{f:.0%}"  # noqa: E731


def short(name):
    return name.split()[0].replace("Random", "Random")


def holm(p):
    p = np.asarray(p, float)
    res = np.full_like(p, np.nan)
    ok = np.where(~np.isnan(p))[0]
    order = ok[np.argsort(p[ok])]
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - k) * p[i]))
        res[i] = run
    return res


def fmt_p(p):
    return "n/a" if np.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def write(df, name, title, note=""):
    df.to_csv(out("tables", f"{name}.csv"), index=False)
    md = f"**{title}**\n\n{df.to_markdown(index=False)}\n\n{note}\n"
    out("tables", f"{name}.md").write_text(md, encoding="utf-8")
    print(md)


def ms(v):
    v = np.asarray(v, float) * 100
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f}"


def compare_table(df, key, group_col, title, name, note):
    """Mean ± SD per method and group, plus paired t-test against ImageNet (Holm within each method)."""
    methods = [m for m in ORDER if m in df.method.unique()]
    rows, pvals = [], {m: [] for m in methods if m != "ImageNet"}
    groups = sorted(df[group_col].unique()) if group_col else [None]
    for g in groups:
        d = df if g is None else df[df[group_col] == g]
        base = d[d.method == "ImageNet"].sort_values("seed")
        row = {} if g is None else {"Labels used": pct(g)}
        for m in methods:
            v = d[d.method == m].sort_values("seed")
            row[m] = ms(v[key]) if len(v) else "–"
            if m != "ImageNet" and len(v) and len(base):
                s = sorted(set(v.seed) & set(base.seed))
                a = base.set_index("seed").loc[s, key].values
                b = v.set_index("seed").loc[s, key].values
                p = stats.ttest_rel(b, a).pvalue if len(s) > 1 and np.std(b - a) > 0 else np.nan
                pvals[m].append(p)
                row[f"Δ {m} (pp)"] = f"{100 * (b.mean() - a.mean()):+.2f}"
        rows.append(row)
    t = pd.DataFrame(rows)
    for m, ps in pvals.items():
        if f"Δ {m} (pp)" in t:
            t[f"p {m} vs ImageNet (Holm)"] = [fmt_p(x) for x in holm(ps)]
    write(t, name, title, note)
    return t


def label_efficiency_figure(ft, lin):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, df, col, title in [(axes[0], lin, "backbone", "Linear evaluation (frozen backbone)"),
                               (axes[1], ft, "method", "End-to-end fine-tuning")]:
        for m in [m for m in ORDER if m in df[col].unique()]:
            g = df[df[col] == m].groupby("label_fraction").accuracy
            mu, sd = g.mean() * 100, g.std(ddof=1).fillna(0) * 100
            ax.errorbar(mu.index, mu.values, yerr=sd.values, marker="o", ms=6, lw=2, capsize=3, color=COLORS[m],
                        label=m, markeredgecolor="white", markeredgewidth=1)
        fr = sorted(df.label_fraction.unique())
        ax.set_xscale("log")
        ax.set_xticks(fr)
        ax.set_xticklabels([pct(f) for f in fr])
        ax.minorticks_off()
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_xlabel("Labelled training images used")
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title(title, loc="left", color=TXT, fontsize=11)
        ax.legend(frameon=False, loc="lower right")
    fig.savefig(out("figures", "fig_ssl_label_efficiency.png"))
    plt.close(fig)


def pretraining_figure():
    curves = {}
    for m, f in [("SimCLR", "simclr_history.json"), ("BYOL", "byol_history.json"), ("SimSiam", "simsiam_history.json")]:
        p = out("results", f)
        if p.exists():
            curves[m] = json.load(open(p, encoding="utf-8"))
    if len(curves) < 2:
        return
    fig, axes = plt.subplots(1, len(curves), figsize=(3.6 * len(curves), 3.2))
    for ax, (m, h) in zip(np.atleast_1d(axes), curves.items()):
        ax.plot([r["epoch"] for r in h], [r["loss"] for r in h], color=COLORS[m], lw=2)
        ax.set_title(f"{m} loss", loc="left", color=TXT, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.grid(True, color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(out("figures", "fig_ssl_pretraining.png"))
    plt.close(fig)


def field_figure(l2f, fft):
    panels = [(d, t) for d, t in [(l2f, "(a) Trained on PlantVillage, tested on PlantDoc"),
                                  (fft, "(b) Fine-tuned on few PlantDoc images")] if d is not None]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.8))
    for ax, (d, title) in zip(np.atleast_1d(axes), panels):
        ms_ = [m for m in ORDER if m in d.method.unique()]
        mu = [d[d.method == m].accuracy.mean() * 100 for m in ms_]
        sd = [d[d.method == m].accuracy.std(ddof=1) * 100 if (d.method == m).sum() > 1 else 0 for m in ms_]
        ax.bar(range(len(ms_)), mu, yerr=sd, capsize=4, color=[COLORS[m] for m in ms_], width=0.62,
               edgecolor="white", linewidth=2)
        for i, v in enumerate(mu):
            ax.text(i, v + max(sd) + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=TXT)
        ax.set_xticks(range(len(ms_)))
        ax.set_xticklabels(ms_)
        ax.set_ylabel("Accuracy on PlantDoc test images (%)")
        ax.set_ylim(0, min(100, max(mu) + max(sd) + 12))
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", color=TXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(out("figures", "fig_field.png"))
    plt.close(fig)


def main():
    ft = pd.read_csv(out("results", "finetune.csv"))
    ft["method"] = ft.method.map(short)
    if out("results", "finetune_ssl.csv").exists():
        ft = pd.concat([ft, pd.read_csv(out("results", "finetune_ssl.csv"))], ignore_index=True)
    lin = pd.read_csv(out("results", "linear_eval.csv"))
    lin["backbone"] = lin.backbone.map(lambda b: "Random" if b.startswith("Random") else short(b))
    if out("results", "linear_eval_ssl.csv").exists():
        lin = pd.concat([lin, pd.read_csv(out("results", "linear_eval_ssl.csv"))], ignore_index=True)

    compare_table(ft, "accuracy", "label_fraction",
                  "Table: fine-tuning accuracy (%) of the self-supervised initialisations vs ImageNet (mean ± SD over seeds)",
                  "table_ssl_finetune", "Δ = method − ImageNet. Paired t-test over seeds, Holm correction across label fractions.")
    compare_table(ft, "f1_macro", "label_fraction", "Table: fine-tuning macro-F1 (%) (mean ± SD over seeds)",
                  "table_ssl_finetune_f1", "Paired t-test over seeds, Holm correction across label fractions.")
    lin2 = lin.rename(columns={"backbone": "method"})
    compare_table(lin2, "accuracy", "label_fraction", "Table: linear-evaluation accuracy (%) (mean ± SD over seeds)",
                  "table_ssl_linear", "At 100% labels the classifier is deterministic, so no test is possible.")
    label_efficiency_figure(ft, lin)
    pretraining_figure()

    l2f = pd.read_csv(out("results", "field_lab_to_field.csv")) if out("results", "field_lab_to_field.csv").exists() else None
    fft = pd.read_csv(out("results", "field_finetune.csv")) if out("results", "field_finetune.csv").exists() else None
    if l2f is not None:
        t = compare_table(l2f, "accuracy", None, "Table: models trained on all PlantVillage labels, tested on PlantDoc field images (accuracy %, 8 shared classes)",
                          "table_field_lab_to_field", "Paired t-test over seeds against ImageNet (Holm across methods is not applied: one test per method).")
        extra = l2f.groupby("method").agg(lab=("plantvillage_test_accuracy", "mean"), f1=("f1_macro", "mean"),
                                          acc_all=("accuracy_all", "mean")).reindex([m for m in ORDER if m in l2f.method.unique()])
        extra = (extra * 100).round(2).reset_index().rename(columns={
            "method": "Method", "lab": "PlantVillage test accuracy (%)", "f1": "PlantDoc macro-F1 (%)",
            "acc_all": "PlantDoc accuracy, all 10 classes allowed (%)"})
        write(extra, "table_field_lab_to_field_detail", "Table: lab-to-field generalisation, details (means over seeds)")
    if fft is not None:
        compare_table(fft, "accuracy", None, "Table: fine-tuning on a small PlantDoc training set (accuracy %, mean ± SD over 5 splits)",
                      "table_field_finetune", "Paired t-test over splits against ImageNet.")
        compare_table(fft, "f1_macro", None, "Table: fine-tuning on a small PlantDoc training set (macro-F1 %)",
                      "table_field_finetune_f1", "Paired t-test over splits against ImageNet.")
    field_figure(l2f, fft)


if __name__ == "__main__":
    main()
