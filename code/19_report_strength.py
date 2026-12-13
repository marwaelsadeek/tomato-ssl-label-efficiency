"""Tables, tests and figures for scripts 16-18 (efficiency, LP-FT, field-image SSL).

Writes
  tables/table_lpft.{md,csv}          standard fine-tuning vs LP-FT vs linear probe, paired tests
  tables/table_lpft_vs_imagenet.{md,csv}
  tables/table_field_ssl.{md,csv}     BYOL on field images vs laboratory BYOL and ImageNet
  tables/table_field_ssl_stats.{md,csv}
  figures/fig_lpft.png, figures/fig_field_ssl.png
(tables/table_efficiency.md is written by 16_efficiency.py)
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
FIX = {"ImageNet (supervised baseline)": "ImageNet", "SimCLR (ours)": "SimCLR", "Random init": "Random"}
pct = lambda f: f"{f:.0%}"  # noqa: E731


def read(*names):
    dfs = [pd.read_csv(out("results", n)) for n in names if out("results", n).exists()]
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    for c in ("method", "backbone"):
        if c in df:
            df[c] = df[c].replace(FIX)
    return df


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
    return "–" if p is None or np.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def ms(v):
    v = np.asarray(v, float) * 100
    if len(v) == 0:
        return "–"
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f}"


def paired(a, b, key="accuracy"):
    """a, b: DataFrames indexed by seed/split. Returns mean diff (b - a, pp) and paired t p."""
    s = sorted(set(a.index) & set(b.index))
    if len(s) == 0:
        return np.nan, np.nan
    d = b.loc[s, key].values - a.loc[s, key].values
    p = stats.ttest_rel(b.loc[s, key].values, a.loc[s, key].values).pvalue if len(s) > 1 and np.std(d) > 0 else np.nan
    return 100 * d.mean(), p


def write(df, name, title, note=""):
    df.to_csv(out("tables", f"{name}.csv"), index=False)
    md = f"**{title}**\n\n{df.to_markdown(index=False)}\n\n{note}\n"
    out("tables", f"{name}.md").write_text(md, encoding="utf-8")
    print(md)


def lpft_report():
    lp = read("finetune_lpft.csv")
    if lp.empty:
        print("No LP-FT results yet.")
        return
    ft = read("finetune.csv", "finetune_ssl.csv")
    lin = read("linear_eval.csv", "linear_eval_ssl.csv")
    methods = [m for m in ["ImageNet", "SimCLR", "BYOL", "SimSiam"] if m in set(lp.method)]
    rows, keys = [], []
    for m in methods:
        res = []
        for f in sorted(lp.label_fraction.unique()):
            a = ft[(ft.method == m) & (ft.label_fraction == f)].set_index("seed")
            b = lp[(lp.method == m) & (lp.label_fraction == f)].set_index("seed")
            li = lin[(lin.backbone == m) & (np.isclose(lin.label_fraction, f))] if len(lin) else lin
            d, p = paired(a, b)
            res.append(p)
            rows.append({"Initialisation": m, "Labels": pct(f), "Fine-tuning (Table 4)": ms(a.accuracy),
                         "LP-FT": ms(b.accuracy), "Linear probe": ms(li.accuracy) if len(li) else "–",
                         "Δ LP-FT − FT (pp)": f"{d:+.2f}", "p": p})
        keys.append(res)
    t = pd.DataFrame(rows)
    t["Holm p"] = [fmt_p(x) for x in np.concatenate([holm(r) for r in keys])]
    t["p"] = t.p.map(fmt_p)
    write(t, "table_lpft", "Standard fine-tuning vs linear-probe-then-fine-tune (LP-FT), PlantVillage test accuracy %",
          "Same labelled subsets and seeds. Paired t-test over 5 seeds; Holm across label fractions per initialisation.")

    rows, res_all = [], []
    for m in [m for m in methods if m != "ImageNet"]:
        res = []
        for f in sorted(lp.label_fraction.unique()):
            a = lp[(lp.method == "ImageNet") & (lp.label_fraction == f)].set_index("seed")
            b = lp[(lp.method == m) & (lp.label_fraction == f)].set_index("seed")
            d, p = paired(a, b)
            res.append(p)
            rows.append({"Comparison (both LP-FT)": f"{m} − ImageNet", "Labels": pct(f), "Δ (pp)": f"{d:+.2f}",
                         "p": fmt_p(p)})
        res_all.append(res)
    if rows:
        t = pd.DataFrame(rows)
        t["Holm p"] = [fmt_p(x) for x in np.concatenate([holm(r) for r in res_all])]
        write(t, "table_lpft_vs_imagenet", "SSL vs ImageNet initialisation when both use LP-FT")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in methods:
        for df, ls, mk, lab in ((ft, "-", "o", "fine-tuning"), (lp, "--", "s", "LP-FT")):
            g = df[(df.method == m) & (df.label_fraction.isin(lp.label_fraction.unique()))].groupby("label_fraction").accuracy
            if len(g):
                ax.errorbar(g.mean().index, g.mean() * 100, yerr=g.std(ddof=1).fillna(0) * 100, ls=ls, marker=mk, lw=2,
                            capsize=3, color=COLORS[m], label=f"{m}, {lab}", markeredgecolor="white")
    fr = sorted(lp.label_fraction.unique())
    ax.set_xscale("log")
    ax.set_xticks(fr)
    ax.set_xticklabels([pct(f) for f in fr])
    ax.minorticks_off()
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_xlabel("Labelled PlantVillage training images used")
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower right")
    ax.set_title("Standard fine-tuning (solid) vs LP-FT (dashed)", loc="left", fontsize=11, color=TXT)
    fig.savefig(out("figures", "fig_lpft.png"))
    plt.close(fig)


def field_ssl_report():
    names = ["ImageNet", "BYOL", "BYOL-Field", "BYOL-Lab+Field"]
    lin = read("linear_eval.csv", "linear_eval_ssl.csv", "linear_eval_field_ssl.csv")
    fft = read("field_finetune.csv")
    l2f = read("field_lab_to_field.csv")
    flin_few = read("field_linear_few.csv")
    flin_l2f = read("field_linear_l2f.csv")
    if not len(fft) or not ({"BYOL-Field", "BYOL-Lab+Field"} & set(fft.method)):
        print("No field-SSL results yet (run 18, then 10 and 13).")
        return
    rows = []
    for n in names:
        row = {"Initialisation": n}
        for f in (0.01, 0.10, 1.0):
            v = lin[(lin.backbone == n) & np.isclose(lin.label_fraction, f)].accuracy if len(lin) else []
            row[f"PV linear {pct(f)}"] = ms(v)
        row["Lab→field (fine-tuned)"] = ms(l2f[l2f.method == n].accuracy) if len(l2f) else "–"
        row["Few field labels (fine-tuned)"] = ms(fft[fft.method == n].accuracy)
        row["Lab→field (frozen)"] = ms(flin_l2f[flin_l2f.backbone == n].accuracy) if len(flin_l2f) else "–"
        row["Few field labels (frozen)"] = ms(flin_few[flin_few.backbone == n].accuracy) if len(flin_few) else "–"
        rows.append(row)
    write(pd.DataFrame(rows), "table_field_ssl",
          "BYOL pre-trained on unlabelled field images of other crops vs laboratory BYOL and ImageNet (accuracy %)",
          "PV = PlantVillage test set. Field = PlantDoc tomato, 8 classes (chance 12.5%). No tomato field image was used "
          "for self-supervised pre-training.")

    srows = []
    for setting, df, col, idx in (("Few field labels (fine-tuned)", fft, "method", "seed"),
                                  ("Lab→field (fine-tuned)", l2f, "method", "seed"),
                                  ("Few field labels (frozen)", flin_few, "backbone", "seed")):
        if not len(df):
            continue
        ps, block = [], []
        for n in ("BYOL-Field", "BYOL-Lab+Field"):
            for ref in ("ImageNet", "BYOL"):
                a = df[df[col] == ref].set_index(idx)
                b = df[df[col] == n].set_index(idx)
                d, p = paired(a, b)
                ps.append(p)
                block.append({"Setting": setting, "Comparison": f"{n} − {ref}", "Δ (pp)": f"{d:+.2f}", "p": fmt_p(p)})
        for r, q in zip(block, holm(ps)):
            r["Holm p"] = fmt_p(q)
        srows += block
    if srows:
        write(pd.DataFrame(srows), "table_field_ssl_stats", "Field-image SSL: paired t-tests (Holm within each setting)")

    panels = [("(a) Few field labels, fine-tuned", fft, "method"), ("(b) Few field labels, frozen", flin_few, "backbone"),
              ("(c) Lab → field, fine-tuned", l2f, "method")]
    panels = [p for p in panels if len(p[1])]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.8), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, (title, df, col) in zip(axes, panels):
        ns = [n for n in names if n in set(df[col])]
        mu = [df[df[col] == n].accuracy.mean() * 100 for n in ns]
        sd = [df[df[col] == n].accuracy.std(ddof=1) * 100 if (df[col] == n).sum() > 1 else 0 for n in ns]
        ax.bar(range(len(ns)), mu, 0.7, yerr=sd, capsize=3, color=[COLORS[n] for n in ns])
        for i, v in enumerate(mu):
            ax.text(i, v + max(sd) + 0.8, f"{v:.1f}", ha="center", fontsize=8, color=TXT)
        ax.axhline(12.5, color="#888888", lw=1, ls=":")
        ax.set_xticks(range(len(ns)))
        ax.set_xticklabels([n.replace("-", "-\n", 1) if len(n) > 8 else n for n in ns], fontsize=8)
        ax.set_ylim(0, max(mu) * 1.25)
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=10, color=TXT)
    axes[0].set_ylabel("PlantDoc tomato accuracy (%)")
    fig.tight_layout()
    fig.savefig(out("figures", "fig_field_ssl.png"))
    plt.close(fig)


def main():
    lpft_report()
    field_ssl_report()
    p = out("tables", "table_efficiency.md")
    if p.exists():
        print(p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
