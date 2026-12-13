"""Extra statistics for the paper: SimCLR vs ImageNet.

Reads only results/*.csv and predictions/*.npy, so it runs in seconds and needs no GPU.
Writes tables/table_stats_finetune.{md,csv} and tables/table_stats_linear.{md,csv}.

Fine-tuning, for each label fraction:
  * mean accuracy / macro-F1 difference over the 5 seeds with a 95% t-interval,
  * paired t-test over seeds, Holm-Bonferroni corrected across the label fractions,
  * Wilcoxon signed-rank test (with 5 seeds the smallest possible two-sided p is 0.0625),
  * Cohen's d_z (paired effect size),
  * paired bootstrap over test images (10,000 resamples) of the seed-averaged accuracy difference,
  * McNemar exact test for every seed (how many of the 5 seeds are significant at 0.05).
Linear evaluation: paired t-test over seeds, Holm corrected (100% labels is deterministic, so no test).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(os.environ.get("OUT_DIR", "outputs"))
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)
B = 10_000
rng = np.random.default_rng(0)


def test_labels():
    f = OUT / "features" / "imagenet.npz"  # written by 03_linear_eval.py, holds the test labels in order
    if f.exists():
        return np.load(f)["y_test"]
    caches = sorted((OUT / "cache").glob("data_*.npz")) if (OUT / "cache").exists() else []
    caches = [c for c in caches if "_fast" not in c.name]
    if caches:
        return np.load(caches[0], allow_pickle=True)["y_test"]
    # The test folder is read class by class, 100 images each.
    return np.repeat(np.arange(10), 100)


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m, running = len(idx), 0.0
    for k, i in enumerate(idx):
        running = max(running, min(1.0, (m - k) * p[i]))
        out[i] = running
    return out


def ci95(d):
    d = np.asarray(d, float)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() - h, d.mean() + h


def fmt_p(p):
    if np.isnan(p):
        return "n/a"
    return f"{p:.2e}" if p < 1e-3 else f"{p:.3f}"


def finetune_stats(y):
    ft = pd.read_csv(OUT / "results" / "finetune.csv")
    ft["tag"] = np.where(ft.method.str.startswith("ImageNet"), "imagenet", "simclr")
    rows = []
    for f in sorted(ft.label_fraction.unique()):
        a = ft[(ft.label_fraction == f) & (ft.tag == "imagenet")].sort_values("seed")
        b = ft[(ft.label_fraction == f) & (ft.tag == "simclr")].sort_values("seed")
        seeds = sorted(set(a.seed) & set(b.seed))
        a, b = a[a.seed.isin(seeds)], b[b.seed.isin(seeds)]
        d_acc = (b.accuracy.values - a.accuracy.values) * 100
        d_f1 = (b.f1_macro.values - a.f1_macro.values) * 100
        lo, hi = ci95(d_acc)
        p_t = stats.ttest_rel(b.accuracy, a.accuracy).pvalue
        p_t_f1 = stats.ttest_rel(b.f1_macro, a.f1_macro).pvalue
        p_w = stats.wilcoxon(d_acc).pvalue if np.any(d_acc != 0) else 1.0
        dz = d_acc.mean() / d_acc.std(ddof=1) if d_acc.std(ddof=1) > 0 else np.nan

        # Correct-or-not matrices: seeds x images.
        ca = np.stack([np.load(OUT / "predictions" / f"imagenet_f{f}_s{s}.npy").argmax(1) == y for s in seeds])
        cb = np.stack([np.load(OUT / "predictions" / f"simclr_f{f}_s{s}.npy").argmax(1) == y for s in seeds])
        diff_img = (cb.mean(0) - ca.mean(0)) * 100  # seed-averaged difference per test image
        boot = np.array([diff_img[rng.integers(0, len(y), len(y))].mean() for _ in range(B)])
        b_lo, b_hi = np.percentile(boot, [2.5, 97.5])
        p_boot = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))

        mc = []
        for i in range(len(seeds)):
            n01 = int((ca[i] & ~cb[i]).sum())
            n10 = int((~ca[i] & cb[i]).sum())
            mc.append(stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)  # exact McNemar
        rows.append({
            "Labels used": f"{f:.0%}",
            "Mean Δ accuracy (pp)": d_acc.mean(),
            "95% CI over seeds": f"[{lo:.2f}, {hi:.2f}]",
            "Bootstrap 95% CI (test images)": f"[{b_lo:.2f}, {b_hi:.2f}]",
            "p bootstrap": p_boot,
            "Paired t p (accuracy)": p_t,
            "Paired t p (macro-F1)": p_t_f1,
            "Wilcoxon p": p_w,
            "Cohen's d_z": dz,
            "McNemar p<0.05 (seeds)": f"{sum(p < 0.05 for p in mc)}/{len(mc)}",
            "McNemar median p": float(np.median(mc)),
        })
    df = pd.DataFrame(rows)
    df.insert(df.columns.get_loc("Paired t p (accuracy)") + 1, "Holm-adjusted p (accuracy)",
              holm(df["Paired t p (accuracy)"]))
    df.insert(df.columns.get_loc("Paired t p (macro-F1)") + 1, "Holm-adjusted p (macro-F1)",
              holm(df["Paired t p (macro-F1)"]))
    return df


def linear_stats():
    le = pd.read_csv(OUT / "results" / "linear_eval.csv")
    pairs = [("SimCLR (ours)", "ImageNet"), ("SimCLR (ours)", "Random init"), ("ImageNet", "Random init")]
    rows = []
    for x, z in pairs:
        for f in sorted(le.label_fraction.unique()):
            a = le[(le.backbone == z) & (le.label_fraction == f)].sort_values("seed")
            b = le[(le.backbone == x) & (le.label_fraction == f)].sort_values("seed")
            d = (b.accuracy.values - a.accuracy.values) * 100
            p = stats.ttest_rel(b.accuracy, a.accuracy).pvalue if np.std(d) > 0 else np.nan
            rows.append({"Comparison": f"{x} − {z}", "Labels used": f"{f:.0%}",
                         "Mean Δ accuracy (pp)": d.mean(), "Paired t p": p})
    df = pd.DataFrame(rows)
    df["Holm-adjusted p"] = np.nan
    for c in df.Comparison.unique():
        m = df.Comparison == c
        df.loc[m, "Holm-adjusted p"] = holm(df.loc[m, "Paired t p"].values)
    return df


def cluster_stats():
    """Silhouette score (cosine, standardised features) of the frozen test-set features per backbone."""
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    rows = []
    for name, f in [("Random init", "random"), ("ImageNet", "imagenet"), ("SimCLR (ours)", "simclr")]:
        path = OUT / "features" / f"{f}.npz"
        if path.exists():
            z = np.load(path)
            x = StandardScaler().fit_transform(z["test"])
            rows.append({"Backbone": name, "Silhouette score (test set)": silhouette_score(x, z["y_test"], metric="cosine")})
    return pd.DataFrame(rows)


def save(df, name, title, note):
    df.to_csv(TAB / f"{name}.csv", index=False)
    show = df.copy()
    for c in show.columns:
        if c.startswith(("p ", "Paired", "Holm", "Wilcoxon", "McNemar median")):
            show[c] = show[c].map(fmt_p)
        elif show[c].dtype.kind == "f":
            show[c] = show[c].map(lambda v: f"{v:.2f}")
    md = f"**{title}**\n\n{show.to_markdown(index=False)}\n\n{note}\n"
    (TAB / f"{name}.md").write_text(md, encoding="utf-8")
    print(md)


def main():
    y = test_labels()
    save(finetune_stats(y), "table_stats_finetune",
         "Table: SimCLR vs ImageNet fine-tuning, statistical tests (5 seeds, 1,000 test images)",
         "Δ = SimCLR − ImageNet. Holm-Bonferroni correction across the label fractions. "
         "With 5 seeds the smallest two-sided Wilcoxon p is 0.0625. Bootstrap: 10,000 paired resamples "
         "of the test images of the seed-averaged accuracy difference.")
    save(linear_stats(), "table_stats_linear",
         "Table: linear evaluation, paired t-tests over seeds",
         "Holm-Bonferroni correction within each comparison. At 100% labels the classifier is deterministic "
         "(SD = 0), so no test is possible.")
    cl = cluster_stats()
    if len(cl):
        save(cl, "table_stats_clusters", "Table: class separation of frozen features (silhouette score)",
             "Higher is better; range -1 to 1. Cosine distance on standardised 1,280-d features of the 1,000 test images.")


if __name__ == "__main__":
    main()
