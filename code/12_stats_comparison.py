"""Statistics for the comparison of all initialisations (run after 11_report_extra.py).

For every self-supervised method vs ImageNet, and for BYOL vs SimCLR, at each label fraction:
mean difference with 95% CI over seeds, paired t-test (Holm-corrected across fractions within
each comparison), paired bootstrap over test images, Cohen's d_z and McNemar's exact test per seed.
Field results: paired t-tests over seeds/splits, Holm-corrected across methods.
Writes tables/table_stats_comparison.{md,csv} and tables/table_stats_field.{md,csv}.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(os.environ.get("OUT_DIR", "outputs"))
TAB = OUT / "tables"
rng = np.random.default_rng(0)
TAG = {"ImageNet": "imagenet", "SimCLR": "simclr", "BYOL": "byol", "SimSiam": "simsiam"}


def holm(p):
    p = np.asarray(p, float)
    res = np.full_like(p, np.nan)
    ok = np.where(~np.isnan(p))[0]
    run = 0.0
    for k, i in enumerate(ok[np.argsort(p[ok])]):
        run = max(run, min(1.0, (len(ok) - k) * p[i]))
        res[i] = run
    return res


def fmt(p):
    return "n/a" if np.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def test_labels():
    f = OUT / "features" / "imagenet.npz"
    return np.load(f)["y_test"] if f.exists() else np.repeat(np.arange(10), 100)


def save(df, name, title, note):
    df.to_csv(TAB / f"{name}.csv", index=False)
    md = f"**{title}**\n\n{df.to_markdown(index=False)}\n\n{note}\n"
    (TAB / f"{name}.md").write_text(md, encoding="utf-8")
    print(md)


def main():
    y = test_labels()
    ft = pd.read_csv(OUT / "results" / "finetune.csv")
    ft["method"] = ft.method.str.split().str[0]
    ft = pd.concat([ft, pd.read_csv(OUT / "results" / "finetune_ssl.csv")], ignore_index=True)
    rows = []
    for a, b in [("SimCLR", "ImageNet"), ("BYOL", "ImageNet"), ("SimSiam", "ImageNet"), ("BYOL", "SimCLR")]:
        block = []
        for f in sorted(ft.label_fraction.unique()):
            A = ft[(ft.method == a) & (ft.label_fraction == f)].set_index("seed")
            Bm = ft[(ft.method == b) & (ft.label_fraction == f)].set_index("seed")
            seeds = sorted(set(A.index) & set(Bm.index))
            d = (A.loc[seeds, "accuracy"].values - Bm.loc[seeds, "accuracy"].values) * 100
            h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            ca = np.stack([np.load(OUT / "predictions" / f"{TAG[a]}_f{f}_s{s}.npy").argmax(1) == y for s in seeds])
            cb = np.stack([np.load(OUT / "predictions" / f"{TAG[b]}_f{f}_s{s}.npy").argmax(1) == y for s in seeds])
            di = (ca.mean(0) - cb.mean(0)) * 100
            boot = np.array([di[rng.integers(0, len(y), len(y))].mean() for _ in range(10000)])
            mc = []
            for i in range(len(seeds)):
                n01, n10 = int((~ca[i] & cb[i]).sum()), int((ca[i] & ~cb[i]).sum())
                mc.append(stats.binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)
            block.append({"Comparison": f"{a} − {b}", "Labels used": f"{f:.0%}", "Mean Δ accuracy (pp)": round(d.mean(), 2),
                          "95% CI over seeds": f"[{d.mean() - h:.2f}, {d.mean() + h:.2f}]",
                          "Bootstrap 95% CI": "[{:.2f}, {:.2f}]".format(*np.percentile(boot, [2.5, 97.5])),
                          "p_t": stats.ttest_rel(A.loc[seeds, "accuracy"], Bm.loc[seeds, "accuracy"]).pvalue,
                          "Cohen's d_z": round(d.mean() / d.std(ddof=1), 2) if d.std(ddof=1) > 0 else np.nan,
                          "McNemar p<0.05 (seeds)": f"{sum(p < 0.05 for p in mc)}/{len(mc)}"})
        ph = holm([r["p_t"] for r in block])
        for r, p in zip(block, ph):
            r["Paired t p"], r["Holm p"] = fmt(r.pop("p_t")), fmt(p)
        rows += block
    save(pd.DataFrame(rows), "table_stats_comparison", "Table: pairwise comparison of initialisations (fine-tuning accuracy)",
         "Holm correction across the five label fractions within each comparison; bootstrap over test images (10,000 resamples).")

    frows = []
    for csv, label in [("field_lab_to_field.csv", "Lab → field"), ("field_finetune.csv", "Few field labels")]:
        p = OUT / "results" / csv
        if not p.exists():
            continue
        df = pd.read_csv(p)
        base = df[df.method == "ImageNet"].set_index("seed")
        block = []
        for m in ["SimCLR", "BYOL", "SimSiam", "Random"]:
            v = df[df.method == m].set_index("seed")
            if v.empty:
                continue
            s = sorted(set(v.index) & set(base.index))
            d = (v.loc[s, "accuracy"].values - base.loc[s, "accuracy"].values) * 100
            block.append({"Setting": label, "Comparison": f"{m} − ImageNet", "n": len(s), "Mean Δ accuracy (pp)": round(d.mean(), 2),
                          "p_t": stats.ttest_rel(v.loc[s, "accuracy"], base.loc[s, "accuracy"]).pvalue})
        for r, ph in zip(block, holm([r["p_t"] for r in block])):
            r["Paired t p"], r["Holm p"] = fmt(r.pop("p_t")), fmt(ph)
        frows += block
    if frows:
        save(pd.DataFrame(frows), "table_stats_field", "Table: field-image results, paired tests against ImageNet",
             "Holm correction across methods within each setting. n = seeds (lab → field) or random splits (few field labels).")


if __name__ == "__main__":
    main()
