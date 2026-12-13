"""Shared utilities for the SimCLR tomato leaf disease experiments (PyTorch version).

Everything that more than one script needs lives here: configuration, data
loading, the train/validation/test split, augmentations, model builders and
metrics. All scripts read the same CONFIG so that the paper can describe one
set of settings.
"""
import json
import os
import random
from pathlib import Path

import numpy as np

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision  # noqa: E402
from torchvision.transforms import v2 as T  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def _find_data_dir():
    """DATA_DIR env var, else the first folder under /kaggle/input that holds train/ and val/."""
    if os.environ.get("DATA_DIR"):
        return Path(os.environ["DATA_DIR"])
    for root in (Path("/kaggle/input"), Path("/tmp/data")):
        if root.exists():
            for p in sorted(root.rglob("train")):
                if p.is_dir() and (p.parent / "val").is_dir() and any(c.name.startswith("Tomato___") for c in p.iterdir()):
                    return p.parent
    raise FileNotFoundError("Dataset not found: set DATA_DIR to the folder that contains train/ and val/")


DATA_DIR = _find_data_dir()
OUT_DIR = Path(os.environ.get("OUT_DIR", "/kaggle/working/outputs" if Path("/kaggle/working").exists() else "/tmp/work/outputs"))
FAST = os.environ.get("FAST", "0") == "1"  # tiny smoke-test mode
# PROFILE=cpu reproduces the short CPU run; PROFILE=gpu (default) is the longer schedule for the paper.
PROFILE = os.environ.get("PROFILE", "gpu")

CONFIG = {
    "img_size": 128,              # input resolution (as in the original paper)
    "val_per_class": 100,         # held out from the train folder for model selection
    "split_seed": 42,
    # SimCLR pre-training
    "simclr_epochs": 15,
    "simclr_batch": 128,
    "simclr_lr": 3e-4,
    "temperature": 0.5,
    "proj_hidden": 512,
    "proj_dim": 128,
    "proj_dropout": 0.5,
    # Classifier head used for fine-tuning (as in the original paper)
    "head_hidden": 256,
    "head_dropout": 0.5,
    # Fine-tuning
    "ft_lr": 1e-4,
    "ft_batch": 32,
    "ft_max_epochs": {0.01: 30, 0.10: 15, 1.0: 8},
    "ft_patience": 3,
    "ft_fractions": [0.01, 0.10, 1.0],
    "ft_seeds": [0, 1, 2],
    # Linear evaluation (frozen features + logistic regression)
    "lin_fractions": [0.01, 0.05, 0.10, 0.25, 1.0],
    "lin_seeds": [0, 1, 2, 3, 4],
}
if PROFILE == "gpu":
    CONFIG.update(
        img_size=160,              # 2 x 64 views at 160 px fit a 15 GB T4 (224 px ran out of memory)
        simclr_epochs=100,
        simclr_batch=64,
        ft_fractions=[0.01, 0.02, 0.05, 0.10, 1.0],
        ft_max_epochs={0.01: 50, 0.02: 50, 0.05: 40, 0.10: 30, 1.0: 30},
        ft_patience=5,
        ft_seeds=[0, 1, 2, 3, 4],
    )
# Optional overrides without editing the code, e.g. IMG_SIZE=128 SIMCLR_BATCH=32
for _env, _key in (("IMG_SIZE", "img_size"), ("SIMCLR_BATCH", "simclr_batch"), ("SIMCLR_EPOCHS", "simclr_epochs")):
    if os.environ.get(_env):
        CONFIG[_key] = int(os.environ[_env])
if FAST:
    CONFIG.update(simclr_epochs=1, simclr_batch=32, ft_max_epochs={0.01: 1, 0.10: 1, 1.0: 1},
                  ft_fractions=[0.10, 1.0], ft_seeds=[0], lin_seeds=[0, 1], val_per_class=5)


def out(*parts) -> Path:
    p = OUT_DIR.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def class_names():
    return sorted(p.name for p in (DATA_DIR / "train").iterdir() if p.is_dir())


SHORT_NAMES = {
    "Tomato___Bacterial_spot": "Bacterial spot",
    "Tomato___Early_blight": "Early blight",
    "Tomato___Late_blight": "Late blight",
    "Tomato___Leaf_Mold": "Leaf mold",
    "Tomato___Septoria_leaf_spot": "Septoria leaf spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Spider mites",
    "Tomato___Target_Spot": "Target spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Yellow leaf curl virus",
    "Tomato___Tomato_mosaic_virus": "Mosaic virus",
    "Tomato___healthy": "Healthy",
}


def _list_split(split):
    names = class_names()
    paths, labels = [], []
    for i, c in enumerate(names):
        files = sorted(f for f in (DATA_DIR / split / c).iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if FAST:
            files = files[:40 if split == "train" else 10]
        paths += [str(f) for f in files]
        labels += [i] * len(files)
    return paths, np.array(labels, dtype=np.int64)


def _load_images(paths, size):
    from PIL import Image
    arr = np.empty((len(paths), size, size, 3), dtype=np.uint8)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            arr[i] = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR))
    return arr


def load_data():
    """Return dict with x/y/paths for 'train', 'val' (held out from train) and 'test' (the official val folder).

    Images are cached as uint8 arrays so every script sees identical pixels.
    """
    size = CONFIG["img_size"]
    cache = out("cache", f"data_{size}{'_fast' if FAST else ''}.npz")
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}

    tr_paths, tr_y = _list_split("train")
    te_paths, te_y = _list_split("val")

    # Stratified hold-out of `val_per_class` images per class for model selection.
    rng = np.random.RandomState(CONFIG["split_seed"])
    val_idx = []
    for c in np.unique(tr_y):
        idx = np.where(tr_y == c)[0]
        val_idx += list(rng.choice(idx, CONFIG["val_per_class"], replace=False))
    val_mask = np.zeros(len(tr_y), bool)
    val_mask[val_idx] = True

    tr_paths = np.array(tr_paths)
    data = {
        "x_train": _load_images(tr_paths[~val_mask], size), "y_train": tr_y[~val_mask], "p_train": tr_paths[~val_mask],
        "x_val": _load_images(tr_paths[val_mask], size), "y_val": tr_y[val_mask], "p_val": tr_paths[val_mask],
        "x_test": _load_images(te_paths, size), "y_test": te_y, "p_test": np.array(te_paths),
    }
    np.savez(cache, **data)
    return data


def stratified_subset(y, fraction, seed):
    """Indices of a class-balanced subset holding `fraction` of the labels (at least 1 per class)."""
    if fraction >= 1.0:
        return np.arange(len(y))
    rng = np.random.RandomState(1000 + seed)
    idx = []
    for c in np.unique(y):
        cidx = np.where(y == c)[0]
        k = max(1, int(round(fraction * len(cidx))))
        idx += list(rng.choice(cidx, k, replace=False))
    return np.sort(np.array(idx))



def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"  # mixed precision on GPU: faster and half the memory
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(x_uint8):
    """uint8 NHWC numpy batch -> float NCHW tensor in [0, 1] on DEVICE."""
    return torch.from_numpy(np.ascontiguousarray(x_uint8)).to(DEVICE).permute(0, 3, 1, 2).float().div_(255.0)


def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def batches(n, batch_size, shuffle=False, seed=0, drop_last=False):
    idx = np.random.RandomState(seed).permutation(n) if shuffle else np.arange(n)
    stop = n - (n % batch_size) if drop_last else n
    for i in range(0, stop, batch_size):
        yield idx[i:i + batch_size]


# ---------------------------------------------------------------------------
# Augmentations, applied per image on the GPU. Input/output: float in [0, 1].
# SimCLR (Chen et al., 2020): random resized crop, flip, colour jitter (p=0.8),
# grayscale (p=0.2), Gaussian blur (p=0.5).
# ---------------------------------------------------------------------------
def simclr_transform():
    s = CONFIG["img_size"]
    k = max(3, int(0.1 * s) // 2 * 2 + 1)
    return T.Compose([
        T.RandomResizedCrop(s, scale=(0.2, 1.0), ratio=(3 / 4, 4 / 3), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.RandomApply([T.GaussianBlur(k, sigma=(0.1, 2.0))], p=0.5),
    ])


def finetune_transform():
    """Augmentations from the original paper: rotation 30 deg, shift 20%, shear 0.2, zoom 30%, flip."""
    return T.Compose([
        T.RandomAffine(degrees=30, translate=(0.2, 0.2), scale=(0.7, 1.3), shear=(-11.3, 11.3, -11.3, 11.3)),
        T.RandomHorizontalFlip(),
    ])


def augment_batch(x, transform):
    return torch.stack([transform(img) for img in x])


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def build_backbone(weights="imagenet"):
    """EfficientNetB0 feature extractor (global-average-pooled, 1280-d), torchvision."""
    w = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1 if weights == "imagenet" else None
    m = torchvision.models.efficientnet_b0(weights=w)
    m.classifier = nn.Identity()
    return m.to(DEVICE)


def build_projection_head():
    return nn.Sequential(
        nn.Linear(1280, CONFIG["proj_hidden"]), nn.ReLU(inplace=True),
        nn.BatchNorm1d(CONFIG["proj_hidden"]), nn.Dropout(CONFIG["proj_dropout"]),
        nn.Linear(CONFIG["proj_hidden"], CONFIG["proj_dim"]),  # linear output z
    ).to(DEVICE)


def build_classifier_head(n_classes):
    """Outputs logits; softmax is applied in the loss / at prediction time."""
    return nn.Sequential(
        nn.Linear(1280, CONFIG["head_hidden"]), nn.ReLU(inplace=True),
        nn.BatchNorm1d(CONFIG["head_hidden"]), nn.Dropout(CONFIG["head_dropout"]),
        nn.Linear(CONFIG["head_hidden"], n_classes),
    ).to(DEVICE)


def nt_xent_loss(z1, z2, temperature):
    """Normalized temperature-scaled cross-entropy loss (SimCLR), computed in float32."""
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    n = z1.shape[0]
    sim = z @ z.t() / temperature
    sim.fill_diagonal_(-1e9)
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, targets)


@torch.no_grad()
def extract_features(backbone, x_uint8, batch_size=128):
    """Frozen features in full float32 (fp16 overflowed for the random-init backbone)."""
    backbone.eval()
    out_ = []
    for b in batches(len(x_uint8), batch_size):
        out_.append(backbone(normalize(to_tensor(x_uint8[b]))).float().cpu())
    return torch.cat(out_).numpy()


@torch.no_grad()
def predict_proba(backbone, head, x_uint8, batch_size=128):
    backbone.eval()
    head.eval()
    out_ = []
    for b in batches(len(x_uint8), batch_size):
        with torch.autocast(DEVICE.type, enabled=USE_AMP):
            out_.append(F.softmax(head(backbone(normalize(to_tensor(x_uint8[b])))).float(), 1).cpu())
    return torch.cat(out_).numpy()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def classification_metrics(y_true, y_pred, y_prob=None):
    from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                                 precision_score, recall_score, roc_auc_score)
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    if y_prob is not None:
        try:
            m["auc_macro_ovr"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        except ValueError:
            m["auc_macro_ovr"] = float("nan")
    # Specificity (macro, one-vs-rest)
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(np.unique(y_true))))
    tn = cm.sum() - (cm.sum(0) + cm.sum(1) - np.diag(cm))
    fp = cm.sum(0) - np.diag(cm)
    m["specificity_macro"] = float(np.mean(tn / np.maximum(tn + fp, 1)))
    return {k: float(v) for k, v in m.items()}

