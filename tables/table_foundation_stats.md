**Foundation models vs in-domain SSL: paired t-tests over the 5 seeds (identical labelled subsets)**

| Comparison                             | Labels   |   Δ (pp) | p (paired t)   | Holm p   |
|:---------------------------------------|:---------|---------:|:---------------|:---------|
| DINOv2 ViT-S/14 − BYOL (EffNet-B0)     | 1%       |    -3.44 | 0.021          | 0.041    |
| DINOv2 ViT-S/14 − BYOL (EffNet-B0)     | 5%       |     1.88 | 0.216          | 0.216    |
| DINOv2 ViT-S/14 − BYOL (EffNet-B0)     | 10%      |     2.64 | 0.001          | 0.003    |
| DINOv2 ViT-S/14 − BYOL (EffNet-B0)     | 25%      |     3.26 | 2.0e-04        | 8.0e-04  |
| DINOv2 ViT-S/14 − BYOL (EffNet-B0)     | 100%     |     3.5  | –              | –        |
| DINOv2 ViT-S/14 − ImageNet (EffNet-B0) | 1%       |     6.2  | 0.013          | 0.014    |
| DINOv2 ViT-S/14 − ImageNet (EffNet-B0) | 5%       |     5.94 | 0.007          | 0.014    |
| DINOv2 ViT-S/14 − ImageNet (EffNet-B0) | 10%      |     4.94 | 2.6e-04        | 0.001    |
| DINOv2 ViT-S/14 − ImageNet (EffNet-B0) | 25%      |     5.1  | 3.1e-04        | 0.001    |
| DINOv2 ViT-S/14 − ImageNet (EffNet-B0) | 100%     |     5.2  | –              | –        |
| DINOv2 ViT-B/14 − BYOL (EffNet-B0)     | 1%       |    -0.02 | 0.980          | 0.980    |
| DINOv2 ViT-B/14 − BYOL (EffNet-B0)     | 5%       |     5.18 | 1.5e-04        | 4.4e-04  |
| DINOv2 ViT-B/14 − BYOL (EffNet-B0)     | 10%      |     5.9  | 7.8e-04        | 0.002    |
| DINOv2 ViT-B/14 − BYOL (EffNet-B0)     | 25%      |     5.52 | 1.4e-05        | 5.5e-05  |
| DINOv2 ViT-B/14 − BYOL (EffNet-B0)     | 100%     |     4.4  | –              | –        |
| DINOv2 ViT-B/14 − ImageNet (EffNet-B0) | 1%       |     9.62 | 0.002          | 0.002    |
| DINOv2 ViT-B/14 − ImageNet (EffNet-B0) | 5%       |     9.24 | 6.8e-04        | 0.001    |
| DINOv2 ViT-B/14 − ImageNet (EffNet-B0) | 10%      |     8.2  | 6.9e-05        | 2.1e-04  |
| DINOv2 ViT-B/14 − ImageNet (EffNet-B0) | 25%      |     7.36 | 4.1e-05        | 1.6e-04  |
| DINOv2 ViT-B/14 − ImageNet (EffNet-B0) | 100%     |     6.1  | –              | –        |
| CLIP ViT-B/16 − BYOL (EffNet-B0)       | 1%       |    -1.5  | 0.092          | 0.092    |
| CLIP ViT-B/16 − BYOL (EffNet-B0)       | 5%       |     3.28 | 0.009          | 0.018    |
| CLIP ViT-B/16 − BYOL (EffNet-B0)       | 10%      |     3.9  | 0.001          | 0.005    |
| CLIP ViT-B/16 − BYOL (EffNet-B0)       | 25%      |     3.28 | 0.002          | 0.007    |
| CLIP ViT-B/16 − BYOL (EffNet-B0)       | 100%     |     2.7  | –              | –        |
| CLIP ViT-B/16 − ImageNet (EffNet-B0)   | 1%       |     8.14 | 0.004          | 0.004    |
| CLIP ViT-B/16 − ImageNet (EffNet-B0)   | 5%       |     7.34 | 6.5e-04        | 0.002    |
| CLIP ViT-B/16 − ImageNet (EffNet-B0)   | 10%      |     6.2  | 2.3e-04        | 9.1e-04  |
| CLIP ViT-B/16 − ImageNet (EffNet-B0)   | 25%      |     5.12 | 5.5e-04        | 0.002    |
| CLIP ViT-B/16 − ImageNet (EffNet-B0)   | 100%     |     4.4  | –              | –        |

Holm correction across label fractions within each comparison. '–': no variation across seeds (100% labels).
