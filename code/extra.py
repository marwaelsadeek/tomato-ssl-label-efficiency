"""Shared code for the extension experiments (scripts 08-11).

* BYOL and SimSiam: two newer self-supervised methods, trained with the same backbone,
  augmentations, epochs, batch size and optimiser as SimCLR, so the comparison is fair.
* PlantDoc: tomato leaf images photographed in the field (Singh et al., 2020), used to test
  how the models behave outside the laboratory images of PlantVillage.

The original scripts 01-07 are not changed; the new scripts only read their outputs.
"""
import copy
import json
import math
import os
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (CONFIG, DEVICE, FAST, OUT_DIR, USE_AMP, _load_images, augment_batch, batches,
                    build_backbone, build_classifier_head, class_names, finetune_transform, normalize,
                    out, predict_proba, set_seed, to_tensor)

# ---------------------------------------------------------------------------
# Settings for the extension (environment variables override them)
# ---------------------------------------------------------------------------
SSL_METHODS = [m.strip().lower() for m in os.environ.get("SSL_METHODS", "byol,simsiam").split(",") if m.strip()]
SSL_EPOCHS = int(os.environ.get("SSL_EPOCHS", CONFIG["simclr_epochs"]))
FIELD_SEEDS = [0, 1, 2] if not FAST else [0]          # PlantVillage-trained models tested on PlantDoc
FIELD_FT_SEEDS = [0, 1, 2, 3, 4] if not FAST else [0]  # fine-tuning on small PlantDoc training sets
FIELD_FT_EPOCHS = 30 if not FAST else 1
if FAST:
    SSL_EPOCHS = 1

# Name used in tables -> file name of the pre-trained backbone (None = ImageNet weights).
BACKBONES = {"ImageNet": None, "SimCLR": "simclr_backbone.pt", "BYOL": "byol_backbone.pt", "SimSiam": "simsiam_backbone.pt",
             # 18_field_ssl.py: BYOL on unlabelled PlantDoc field images of OTHER crops (no tomato image is used)
             "BYOL-Field": "byol_field_backbone.pt", "BYOL-Lab+Field": "byol_labfield_backbone.pt"}
COLORS = {"ImageNet": "#257de0", "SimCLR": "#f47230", "BYOL": "#00b894", "SimSiam": "#6a4ce2", "Random": "#8c8c8c",
          "BYOL-Field": "#c92a2a", "BYOL-Lab+Field": "#5c940d"}


def available_backbones():
    """Initialisations whose weights exist (ImageNet always does)."""
    return [n for n, f in BACKBONES.items() if f is None or out("models", f).exists()]


def load_backbone(name):
    if name == "Random":
        return build_backbone(None)
    f = BACKBONES[name]
    if f is None:
        return build_backbone("imagenet")
    bb = build_backbone(None)
    bb.load_state_dict(torch.load(out("models", f), map_location=DEVICE))
    return bb


# ---------------------------------------------------------------------------
# BYOL and SimSiam heads and losses
# ---------------------------------------------------------------------------
def mlp(in_dim, hidden, out_dim, last_bn=False):
    layers = [nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True), nn.Linear(hidden, out_dim)]
    if last_bn:
        layers.append(nn.BatchNorm1d(out_dim, affine=False))
    return nn.Sequential(*layers).to(DEVICE)


def byol_heads():
    """BYOL (Grill et al., 2020): projector 1280-2048-256 and predictor 256-2048-256."""
    return mlp(1280, 2048, 256), mlp(256, 2048, 256)


def simsiam_heads():
    """SimSiam (Chen & He, 2021): projector 1280-2048-2048 (BN on output) and predictor 2048-512-2048."""
    return mlp(1280, 2048, 2048, last_bn=True), mlp(2048, 512, 2048)


def neg_cosine(p, z):
    """Negative cosine similarity with stop-gradient on z (computed in float32)."""
    return -(F.normalize(p.float(), dim=1) * F.normalize(z.detach().float(), dim=1)).sum(1).mean()


# ---------------------------------------------------------------------------
# Supervised fine-tuning (same recipe as 04_finetune.py)
# ---------------------------------------------------------------------------
def finetune(bb, xs, ys, xv, yv, n_classes, epochs, seed, patience=None):
    """Train backbone + classifier head; restore the weights with the best validation accuracy."""
    patience = CONFIG["ft_patience"] if patience is None else patience
    bs = CONFIG["ft_batch"]
    head = build_classifier_head(n_classes)
    params = list(bb.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=CONFIG["ft_lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * math.ceil(len(xs) / bs))
    scaler = torch.amp.GradScaler(enabled=USE_AMP)
    aug = finetune_transform()
    hist = {"loss": [], "accuracy": [], "val_accuracy": []}
    best, best_state, wait = -1.0, None, 0
    t0 = time.time()
    for epoch in range(epochs):
        bb.train()
        head.train()
        tl, tc, tn = 0.0, 0, 0
        for b in batches(len(xs), bs, shuffle=True, seed=seed * 1000 + epoch):
            if len(b) < 2:  # BatchNorm needs at least two samples
                continue
            x = normalize(augment_batch(to_tensor(xs[b]), aug))
            y = torch.from_numpy(ys[b]).to(DEVICE)
            with torch.autocast(DEVICE.type, enabled=USE_AMP):
                logits = head(bb(x))
            loss = F.cross_entropy(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item() * len(b)
            tc += (logits.argmax(1) == y).sum().item()
            tn += len(b)
        val_acc = float((predict_proba(bb, head, xv).argmax(1) == yv).mean())
        hist["loss"].append(tl / max(tn, 1))
        hist["accuracy"].append(tc / max(tn, 1))
        hist["val_accuracy"].append(val_acc)
        if val_acc > best:
            best, wait = val_acc, 0
            best_state = (copy.deepcopy(bb.state_dict()), copy.deepcopy(head.state_dict()))
        else:
            wait += 1
        if epoch + 1 >= epochs // 2 and wait >= patience:
            break
    bb.load_state_dict(best_state[0])
    head.load_state_dict(best_state[1])
    hist["minutes"] = (time.time() - t0) / 60
    return bb, head, hist


# ---------------------------------------------------------------------------
# PlantDoc (field images)
# ---------------------------------------------------------------------------
PLANTDOC_REPO = "pratikkayal/PlantDoc-Dataset"
PLANTDOC_TO_PV = {  # PlantDoc tomato folder -> PlantVillage class folder
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf": "Tomato___healthy",
}  # "Tomato two spotted spider mites leaf" has only 2 images and is left out; PlantDoc has no target spot.


def _plantdoc_dir():
    if os.environ.get("PLANTDOC_DIR"):
        return Path(os.environ["PLANTDOC_DIR"])
    return OUT_DIR.parent / "plantdoc"


def download_plantdoc():
    """Download only the tomato folders of PlantDoc from GitHub (about 230 MB, 750 files)."""
    root = _plantdoc_dir()
    if (root / "train").exists() and any((root / "train").iterdir()):
        return root
    print("Downloading PlantDoc tomato images to", root, flush=True)
    manifest = Path(__file__).with_name("plantdoc_tomato_files.txt")  # file list shipped with the code
    if manifest.exists():
        files = [l for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        api = f"https://api.github.com/repos/{PLANTDOC_REPO}/git/trees/master?recursive=1"
        with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "python"}), timeout=60) as r:
            tree = json.load(r)["tree"]
        files = [t["path"] for t in tree if t["type"] == "blob" and t["path"].count("/") == 2
                 and t["path"].split("/")[0] in ("train", "test") and t["path"].split("/")[1] in PLANTDOC_TO_PV]

    def get(path):
        dst = root / path
        if dst.exists():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{PLANTDOC_REPO}/master/" + urllib.parse.quote(path)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    dst.write_bytes(r.read())
                return
            except Exception:  # noqa: BLE001 - retry network errors
                time.sleep(2 * (attempt + 1))
        print("  could not download", path)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, files))
    print("  done:", len(files), "files", flush=True)
    return root


def load_plantdoc():
    """All PlantDoc tomato images (official train + test pooled), labelled with PlantVillage class indices."""
    size = CONFIG["img_size"]
    cache = out("cache", f"plantdoc_{size}{'_fast' if FAST else ''}.npz")
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    root = download_plantdoc()
    pv = class_names()
    paths, labels = [], []
    for folder, pv_class in PLANTDOC_TO_PV.items():
        files = []
        for split in ("train", "test"):
            d = root / split / folder
            if d.exists():
                files += sorted(str(f) for f in d.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if FAST:
            files = files[:12]
        paths += files
        labels += [pv.index(pv_class)] * len(files)
    x = _load_images(paths, size)
    data = {"x": x, "y": np.array(labels, dtype=np.int64), "paths": np.array(paths)}
    np.savez(cache, **data)
    return data


def stratified_split(y, seed, test=0.3, val=0.1):
    """Per-class random split into train / validation / test indices."""
    rng = np.random.RandomState(2000 + seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        n_te, n_va = max(1, round(test * len(idx))), max(1, round(val * len(idx)))
        te += list(idx[:n_te])
        va += list(idx[n_te:n_te + n_va])
        tr += list(idx[n_te + n_va:])
    return np.array(tr), np.array(va), np.array(te)
