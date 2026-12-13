**Table: fine-tuning on a small PlantDoc training set (macro-F1 %)**

| ImageNet     | SimCLR       |   Δ SimCLR (pp) | BYOL         |   Δ BYOL (pp) | SimSiam      |   Δ SimSiam (pp) | Random       |   Δ Random (pp) |   p SimCLR vs ImageNet (Holm) |   p BYOL vs ImageNet (Holm) |   p SimSiam vs ImageNet (Holm) |   p Random vs ImageNet (Holm) |
|:-------------|:-------------|----------------:|:-------------|--------------:|:-------------|-----------------:|:-------------|----------------:|------------------------------:|----------------------------:|-------------------------------:|------------------------------:|
| 41.00 ± 5.49 | 34.33 ± 2.06 |           -6.67 | 38.25 ± 4.43 |         -2.75 | 34.04 ± 1.14 |            -6.97 | 10.01 ± 3.82 |             -31 |                         0.056 |                       0.345 |                          0.068 |                       0.00078 |

Paired t-test over splits against ImageNet.
