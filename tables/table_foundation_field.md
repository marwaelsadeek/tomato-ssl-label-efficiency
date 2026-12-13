**PlantDoc field images with frozen features (8 shared classes, chance 12.5%)**

| Backbone             |   PlantVillage test acc. |   Lab → field acc. |   Lab → field macro-F1 | Few field labels acc.   | Few field labels macro-F1   | Δ few vs BYOL (pp), p   |
|:---------------------|-------------------------:|-------------------:|-----------------------:|:------------------------|:----------------------------|:------------------------|
| ImageNet (EffNet-B0) |                     91.2 |              19.06 |                  11.34 | 47.80 ± 2.09            | 46.05 ± 2.19                | +6.51, 0.002            |
| SimCLR (EffNet-B0)   |                     90.7 |              18.78 |                  10.9  | 38.35 ± 1.58            | 36.76 ± 1.03                | -2.94, 0.211            |
| BYOL (EffNet-B0)     |                     92.9 |              20.72 |                  13.19 | 41.28 ± 3.54            | 39.26 ± 3.47                | nan                     |
| SimSiam (EffNet-B0)  |                     84.2 |              16.99 |                  10.97 | 35.32 ± 2.36            | 34.03 ± 1.76                | -5.96, 0.045            |
| DINOv2 ViT-S/14      |                     96.4 |              32.18 |                  25.95 | 55.60 ± 2.78            | 55.54 ± 2.77                | +14.31, 9.4e-04         |
| DINOv2 ViT-B/14      |                     97.3 |              29.28 |                  19.75 | 59.45 ± 2.65            | 58.75 ± 2.38                | +18.17, 1.0e-04         |
| CLIP ViT-B/16        |                     95.6 |              30.39 |                  24.3  | 55.14 ± 1.54            | 53.89 ± 1.50                | +13.85, 6.4e-04         |

Lab → field: logistic regression trained on all 9,000 PlantVillage images. Few field labels: trained on ~435 PlantDoc images, tested on 218, 5 random splits (same splits as the fine-tuning experiment).
