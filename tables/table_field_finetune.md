**Table: fine-tuning on a small PlantDoc training set (accuracy %, mean ± SD over 5 splits)**

| ImageNet     | SimCLR       |   Δ SimCLR (pp) | BYOL         |   Δ BYOL (pp) | SimSiam      |   Δ SimSiam (pp) | Random       |   Δ Random (pp) |   p SimCLR vs ImageNet (Holm) |   p BYOL vs ImageNet (Holm) |   p SimSiam vs ImageNet (Holm) |   p Random vs ImageNet (Holm) |
|:-------------|:-------------|----------------:|:-------------|--------------:|:-------------|-----------------:|:-------------|----------------:|------------------------------:|----------------------------:|-------------------------------:|------------------------------:|
| 44.22 ± 5.26 | 37.52 ± 2.35 |            -6.7 | 42.02 ± 3.62 |          -2.2 | 37.89 ± 1.06 |            -6.33 | 17.71 ± 2.55 |          -26.51 |                         0.048 |                       0.397 |                          0.076 |                       0.00027 |

Paired t-test over splits against ImageNet.
