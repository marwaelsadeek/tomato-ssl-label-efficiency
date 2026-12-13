"""Self-supervised pre-training on unlabelled FIELD images (PlantDoc, other crops only).

The paper found that BYOL on laboratory images does not help on field images. This script tests
whether the domain of the unlabelled images is the reason, by pre-training BYOL on field photographs.
To avoid any leakage into the tomato field test sets, only PlantDoc images of the OTHER crops are used
(apple, bell pepper, blueberry, cherry, corn, grape, peach, potato, raspberry, soybean, squash,
strawberry: 1,832 images, labels never used). Two backbones are trained with the BYOL settings of
08_ssl_pretrain.py:
  BYOL-Field      ImageNet weights -> BYOL on the field images
  BYOL-Lab+Field  BYOL (laboratory) backbone -> continued BYOL on the field images
Then:
  * PlantVillage linear evaluation of the two new backbones (same protocol as 03 / 09)
    -> results/linear_eval_field_ssl.csv  (does field pre-training cost accuracy in the lab?)
  * 10_field_eval.py and 13_foundation_eval.py are re-run by the notebook: they pick up the two new
    backbones automatically and skip everything already done.
Set FIELD_SSL_EPOCHS (default 200: the field set is ~5x smaller than PlantVillage).
"""
import os
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import (CONFIG, FAST, _load_images, classification_metrics, extract_features, load_data, out,
                    stratified_subset)
from extra import PLANTDOC_REPO, _plantdoc_dir, load_backbone

FIELD_SSL_EPOCHS = int(os.environ.get("FIELD_SSL_EPOCHS", 200)) if not FAST else 1
PRETRAIN = __import__("importlib").import_module("08_ssl_pretrain").pretrain


def download_other_crops():
    root = _plantdoc_dir()
    files = [l for l in Path(__file__).with_name("plantdoc_nontomato_files.txt").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    if FAST:
        files = files[::40]

    def get(path):
        dst = root / path
        if dst.exists() and dst.stat().st_size > 0:
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{PLANTDOC_REPO}/master/" + urllib.parse.quote(path)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    dst.write_bytes(r.read())
                return
            except Exception:  # noqa: BLE001
                time.sleep(2 * (attempt + 1))
        print("  could not download", path)

    print(f"PlantDoc, other crops: {len(files)} files -> {root}", flush=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, files))
    return [str(root / f) for f in files if (root / f).exists()]


def load_field_unlabelled():
    size = CONFIG["img_size"]
    cache = out("cache", f"plantdoc_othercrops_{size}{'_fast' if FAST else ''}.npz")
    if cache.exists():
        return np.load(cache)["x"]
    paths = download_other_crops()
    good = []
    for p in paths:  # a few PlantDoc files are not valid images
        try:
            from PIL import Image
            with Image.open(p) as im:
                im.verify()
            good.append(p)
        except Exception:  # noqa: BLE001
            print("  skipping unreadable file", p)
    x = _load_images(good, size)
    np.savez(cache, x=x)
    return x


def linear_eval(data, names):
    csv = out("results", "linear_eval_field_ssl.csv")
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {r["backbone"] for r in rows}
    for name in names:
        if name in done:
            continue
        bb = load_backbone(name)
        feats = {s: extract_features(bb, data[f"x_{s}"]) for s in ("train", "test")}
        for frac in CONFIG["lin_fractions"]:
            for seed in CONFIG["lin_seeds"]:
                idx = stratified_subset(data["y_train"], frac, seed)
                sc = StandardScaler().fit(feats["train"][idx])
                clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
                clf.fit(sc.transform(feats["train"][idx]), data["y_train"][idx])
                prob = clf.predict_proba(sc.transform(feats["test"]))
                m = classification_metrics(data["y_test"], prob.argmax(1), prob)
                rows.append({"backbone": name, "label_fraction": frac, "n_labels": len(idx), "seed": seed, **m})
        pd.DataFrame(rows).to_csv(csv, index=False)
        print(name, "PV linear eval done", flush=True)
        del bb
        torch.cuda.empty_cache()


def main():
    x = load_field_unlabelled()
    print("Unlabelled field images:", len(x), flush=True)
    PRETRAIN("byol", x, tag="byol_field", init="imagenet", epochs=FIELD_SSL_EPOCHS)
    torch.cuda.empty_cache()
    lab = out("models", "byol_backbone.pt")
    if lab.exists():
        PRETRAIN("byol", x, tag="byol_labfield", init=str(lab), epochs=FIELD_SSL_EPOCHS)
        torch.cuda.empty_cache()
    else:
        print("models/byol_backbone.pt not found: BYOL-Lab+Field skipped (run 08_ssl_pretrain.py first)")
    names = [n for n, f in (("BYOL-Field", "byol_field_backbone.pt"), ("BYOL-Lab+Field", "byol_labfield_backbone.pt"))
             if out("models", f).exists()]
    linear_eval(load_data(), names)


if __name__ == "__main__":
    main()
