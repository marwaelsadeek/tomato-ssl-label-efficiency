**Table: models trained on all PlantVillage labels, tested on PlantDoc field images (accuracy %, 8 shared classes)**

| ImageNet     | SimCLR       |   Δ SimCLR (pp) | BYOL         |   Δ BYOL (pp) | SimSiam      |   Δ SimSiam (pp) |   p SimCLR vs ImageNet (Holm) |   p BYOL vs ImageNet (Holm) |   p SimSiam vs ImageNet (Holm) |
|:-------------|:-------------|----------------:|:-------------|--------------:|:-------------|-----------------:|------------------------------:|----------------------------:|-------------------------------:|
| 26.93 ± 2.99 | 20.95 ± 1.78 |           -5.99 | 19.43 ± 1.53 |          -7.5 | 21.73 ± 0.76 |             -5.2 |                          0.16 |                       0.014 |                          0.122 |

Paired t-test over seeds against ImageNet (Holm across methods is not applied: one test per method).
