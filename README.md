# Self-Supervised Pre-training for Label-Efficient Tomato Leaf Disease Classification

Code and full results for the article
**"Self-Supervised Pre-training for Label-Efficient Tomato Leaf Disease Classification: Comparing SimCLR, BYOL and SimSiam from Laboratory to Field Images"**
(T. Abd El-Hafeez, E. Hassan, M. Elseddik, M. Y. Shams; submitted to *Neural Computing and Applications*).

We pre-train EfficientNet-B0 with SimCLR, BYOL and SimSiam on unlabelled tomato leaf images. We compare them with ImageNet and random initialisation and with frozen foundation models (DINOv2-S/B, CLIP ViT-B/16). The evaluation covers 1–100 % labels, linear probing, fine-tuning and LP-FT, and laboratory-to-field transfer on PlantDoc. It also reports model cost. Every number is the mean of 5 seeds, with paired t-tests and Holm correction.

## Repository layout

| Folder | Content |
|---|---|
| `code/` | All Python scripts (PyTorch), numbered in run order |
| `notebooks/` | Four self-contained Jupyter notebooks that write the scripts and run them step by step (tested on Windows 11, Python 3.12, RTX 2080 Ti) |
| `results/results/` | Raw per-seed results (CSV/JSON) |
| `results/tables/` | All tables of the paper and of Online Resource 1 (CSV + Markdown) |
| `results/figures/` | All figures (PNG) |
| `results/histories/`, `results/predictions/` | Training curves and test-set predictions for each run |

Datasets and trained weights are not stored here (see below).

## Data

* **Tomato leaf (PlantVillage subset, 10 classes)**: <https://www.kaggle.com/datasets/kaustubhb999/tomatoleaf>. Downloaded automatically with `kagglehub`. The official split is used, with 1,000 test images (100 per class).
* **PlantDoc** (field images): <https://github.com/pratikkayal/PlantDoc-Dataset>. The exact files used are listed in `code/plantdoc_tomato_files.txt` (8 tomato classes shared with PlantVillage) and `code/plantdoc_nontomato_files.txt` (1,832 non-tomato images used only for unlabelled field pre-training, so tomato test images are never seen). They are downloaded by `10_field_eval.py` and `18_field_ssl.py`.

## Installation

```bash
pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## How to run

Easiest: open the notebooks in `notebooks/` in order (1 → 4) and run all cells. Each notebook writes into `outputs/` next to it.

Or run the scripts from `code/` (set `DATA_DIR` and `OUT_DIR` as environment variables, or let the scripts find the Kaggle data):

| Step | Script | Produces (paper) |
|---|---|---|
| 1 | `01_check_duplicates.py` | duplicate/leakage check between splits |
| 2 | `02_simclr_pretrain.py`, `08_ssl_pretrain.py` | SimCLR, BYOL, SimSiam pre-training (Fig. 3) |
| 3 | `03_linear_eval.py`, `09_ssl_eval.py` | linear probing and fine-tuning at 1, 2, 5, 10, 100 % labels (Fig. 4) |
| 4 | `04_finetune.py`, `05_report.py`, `06_gradcam.py` | first SimCLR-vs-ImageNet study (Online Resource 1) |
| 5 | `07_stats.py`, `12_stats_comparison.py` | paired t-tests, Holm, bootstrap CI, effect sizes, silhouette |
| 6 | `10_field_eval.py` | lab → field and few-field-label tests on PlantDoc (Fig. 6) |
| 7 | `11_report_extra.py` | comparative tables and figures |
| 8 | `13_foundation_eval.py`, `14_report_foundation.py` | DINOv2 / CLIP frozen baselines (Fig. 7) |
| 9 | `15_figures_comparative.py` | t-SNE and Grad-CAM of all methods (Figs. 5, 10, 11) |
| 10 | `16_efficiency.py` | parameters, size, MACs, CPU/GPU latency |
| 11 | `17_lpft.py` | LP-FT at low labels (Fig. 8) |
| 12 | `18_field_ssl.py` | BYOL pre-training on unlabelled field images (Fig. 9) |
| 13 | `19_report_strength.py` | tables/figures for steps 10–12 |

Main settings: EfficientNet-B0 (timm 1.0.32), 160 × 160 px, SSL batch 64, 100 epochs (200 for field SSL), seeds 0–4.

## License

Code: MIT (see `LICENSE`). The datasets keep their original licenses.

## Citation

See `CITATION.cff`. The DOI and full reference will be added once the article is published.
