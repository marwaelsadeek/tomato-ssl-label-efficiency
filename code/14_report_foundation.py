"""Tables, statistics and figure for the foundation-model comparison (run after 13_foundation_eval.py).

Writes
  tables/table_foundation_linear.{md,csv}   PlantVillage linear evaluation, all backbones, mean ± SD
  tables/table_foundation_stats.{md,csv}    paired t-tests (same labelled subsets per seed), Holm per comparison
  tables/table_foundation_field.{md,csv}    PlantDoc lab->field and few-field-label linear results
  tables/table_foundation_models.{md,csv}   parameters, feature size and extraction time
  figures/fig_foundation.png
"""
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
COLORS = {**COLORS, "DINOv2-S": "#d6336c", "DINOv2-B": "#862e9c", "CLIP-B": "#b07d00"}
CNN = ["ImageNet", "SimCLR", "BYOL", "SimSiam"]
FM = ["DINOv2-S", "DINOv2-B", "CLIP-B"]
LABEL = {"ImageNet": "ImageNet (EffNet-B0)", "SimCLR": "SimCLR (EffNet-B0)", "BYOL": "BYOL (EffNet-B0)",
         "SimSiam": "SimSiam (EffNet-B0)", "DINOv2-S": "DINOv2 ViT-S/14", "DINOv2-B": "DINOv2 ViT-B/14",
         "CLIP-B": "CLIP ViT-B/16"}
pct = lambda f: f"{f:.0%}"  # noqa: E731
NAME_FIX = {"SimCLR (ours)": "SimCLR", "Random init": "Random"}


def read(name):
    p = out("results", name)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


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
    return "–" if np.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def ms(v):
    v = np.asarray(v, float) * 100
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f}"


def write(df, name, title, note=""):
    df.to_csv(out("tables", f"{name}.csv"), index=False)
    md = f"**{title}**\n\n{df.to_markdown(index=False)}\n\n{note}\n"
    out("tables", f"{name}.md").write_text(md, encoding="utf-8")
    print(md)


def paired(df, a, b, key="accuracy", by="seed"):
    """Mean difference b - a (pp) and paired t-test p over matching seeds/splits."""
    x = df[df.backbone == a].set_index(by)[key]
    y = df[df.backbone == b].set_index(by)[key]
    s = sorted(set(x.index) & set(y.index))
    if not s:
        return np.nan, np.nan
    d = y.loc[s].values - x.loc[s].values
    p = stats.ttest_rel(y.loc[s].values, x.loc[s].values).pvalue if len(s) > 1 and np.std(d) > 0 else np.nan
    return 100 * d.mean(), p


def main():
    lin = pd.concat([read("linear_eval.csv"), read("linear_eval_ssl.csv"), read("linear_eval_foundation.csv")])
    lin["backbone"] = lin.backbone.replace(NAME_FIX)
    order = [m for m in CNN + FM if m in set(lin.backbone)]

    # ---- PlantVillage linear evaluation table
    rows = []
    for f in sorted(lin.label_fraction.unique()):
        d = lin[lin.label_fraction == f]
        row = {"Labels used": pct(f)}
        for m in order:
            v = d[d.backbone == m].accuracy
            row[LABEL[m]] = ms(v) if len(v) else "–"
        rows.append(row)
    write(pd.DataFrame(rows), "table_foundation_linear",
          "PlantVillage linear evaluation (frozen features + logistic regression), test accuracy % (mean ± SD, 5 seeds)",
          "Same labelled subsets for every backbone. EfficientNet-B0 rows from 03/09, foundation models from 13.")

    # ---- statistics: each foundation model vs the best in-domain SSL (BYOL) and vs ImageNet EfficientNet-B0
    fr = sorted(lin.label_fraction.unique())
    srows = []
    for fm in [m for m in FM if m in order]:
        for ref in [r for r in ("BYOL", "ImageNet") if r in order]:
            res = [paired(lin[lin.label_fraction == f], ref, fm) for f in fr]
            ph = holm([r[1] for r in res])
            for f, (dlt, p), q in zip(fr, res, ph):
                srows.append({"Comparison": f"{LABEL[fm]} − {LABEL[ref]}", "Labels": pct(f),
                              "Δ (pp)": f"{dlt:+.2f}", "p (paired t)": fmt_p(p), "Holm p": fmt_p(q)})
    if srows:
        write(pd.DataFrame(srows), "table_foundation_stats",
              "Foundation models vs in-domain SSL: paired t-tests over the 5 seeds (identical labelled subsets)",
              "Holm correction across label fractions within each comparison. '–': no variation across seeds (100% labels).")

    # ---- field table
    l2f, few = read("field_linear_l2f.csv"), read("field_linear_few.csv")
    frows = []
    for m in [m for m in CNN + FM if m in set(l2f.get("backbone", [])) | set(few.get("backbone", []))]:
        row = {"Backbone": LABEL[m]}
        a = l2f[l2f.backbone == m] if len(l2f) else l2f
        row["PlantVillage test acc."] = ms(a.plantvillage_test_accuracy) if len(a) else "–"
        row["Lab → field acc."] = ms(a.accuracy) if len(a) else "–"
        row["Lab → field macro-F1"] = ms(a.f1_macro) if len(a) else "–"
        b = few[few.backbone == m] if len(few) else few
        row["Few field labels acc."] = ms(b.accuracy) if len(b) else "–"
        row["Few field labels macro-F1"] = ms(b.f1_macro) if len(b) else "–"
        if m != "BYOL" and len(b) and "BYOL" in set(few.backbone):
            dlt, p = paired(few, "BYOL", m)
            row["Δ few vs BYOL (pp), p"] = f"{dlt:+.2f}, {fmt_p(p)}"
        frows.append(row)
    if frows:
        write(pd.DataFrame(frows), "table_foundation_field",
              "PlantDoc field images with frozen features (8 shared classes, chance 12.5%)",
              "Lab → field: logistic regression trained on all 9,000 PlantVillage images. Few field labels: trained on "
              "~435 PlantDoc images, tested on 218, 5 random splits (same splits as the fine-tuning experiment).")

    info = read("foundation_models.csv")
    if len(info):
        info = info.copy()
        info["model"] = info.model.map(lambda m: LABEL.get(m, m))
        write(info.round(2), "table_foundation_models", "Backbone size and feature-extraction time")

    # ---- figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    for m in order:
        g = lin[lin.backbone == m].groupby("label_fraction").accuracy
        mu, sd = g.mean() * 100, g.std(ddof=1).fillna(0) * 100
        is_fm = m in FM
        ax.errorbar(mu.index, mu.values, yerr=sd.values, marker="s" if is_fm else "o", ms=6, lw=2, capsize=3,
                    ls="--" if is_fm else "-", color=COLORS[m], label=LABEL[m], markeredgecolor="white",
                    markeredgewidth=1)
    ax.set_xscale("log")
    ax.set_xticks(fr)
    ax.set_xticklabels([pct(f) for f in fr])
    ax.minorticks_off()
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_xlabel("Labelled PlantVillage training images used")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("(a) PlantVillage, linear evaluation", loc="left", color=TXT, fontsize=11)
    ax.legend(frameon=False, loc="lower right", fontsize=8)

    ax = axes[1]
    ms_ = [m for m in CNN + FM if (len(l2f) and m in set(l2f.backbone)) or (len(few) and m in set(few.backbone))]
    x = np.arange(2)
    w = 0.8 / max(len(ms_), 1)
    for k, m in enumerate(ms_):
        vals, errs = [], []
        for df in (l2f, few):
            v = df[df.backbone == m].accuracy * 100 if len(df) else pd.Series(dtype=float)
            vals.append(v.mean() if len(v) else np.nan)
            errs.append(v.std(ddof=1) if len(v) > 1 else 0)
        pos = x - 0.4 + w * (k + 0.5)
        ax.bar(pos, vals, w * 0.92, yerr=errs, capsize=2, color=COLORS[m], label=LABEL[m],
               hatch="//" if m in FM else None, edgecolor="white", linewidth=0.5)
        for xi, v in zip(pos, vals):
            if not np.isnan(v):
                ax.text(xi, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=TXT)
    ax.axhline(12.5, color="#888888", lw=1, ls=":")
    ax.text(-0.45, 13.3, "chance (12.5%)", fontsize=7, color="#666666", ha="left")
    top = np.nanmax([df.accuracy.max() * 100 for df in (l2f, few) if len(df)] + [20])
    ax.set_ylim(0, top * 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels(["Lab → field\n(trained on PlantVillage)", "Few field labels\n(~435 PlantDoc images)"])
    ax.set_ylabel("PlantDoc test accuracy (%)")
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("(b) PlantDoc field images, frozen features", loc="left", color=TXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(out("figures", "fig_foundation.png"))
    plt.close(fig)
    print("Saved figures/fig_foundation.png")


if __name__ == "__main__":
    main()
