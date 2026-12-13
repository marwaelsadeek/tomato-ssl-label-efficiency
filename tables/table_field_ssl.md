**BYOL pre-trained on unlabelled field images of other crops vs laboratory BYOL and ImageNet (accuracy %)**

| Initialisation   | PV linear 1%   | PV linear 10%   | PV linear 100%   | Lab→field (fine-tuned)   | Few field labels (fine-tuned)   |   Lab→field (frozen) | Few field labels (frozen)   |
|:-----------------|:---------------|:----------------|:-----------------|:-------------------------|:--------------------------------|---------------------:|:----------------------------|
| ImageNet         | 64.40 ± 2.58   | 85.32 ± 0.77    | 91.20 ± 0.00     | 26.93 ± 2.99             | 44.22 ± 5.26                    |                19.06 | 47.80 ± 2.09                |
| BYOL             | 74.04 ± 3.06   | 87.62 ± 0.69    | 92.90 ± 0.00     | 19.43 ± 1.53             | 42.02 ± 3.62                    |                20.72 | 41.28 ± 3.54                |
| BYOL-Field       | 58.92 ± 2.84   | 77.74 ± 1.18    | 85.60 ± 0.00     | 22.19 ± 1.67             | 45.69 ± 2.73                    |                18.78 | 44.86 ± 2.39                |
| BYOL-Lab+Field   | 65.02 ± 2.94   | 81.38 ± 0.73    | 89.60 ± 0.00     | 23.90 ± 1.13             | 40.37 ± 3.49                    |                20.17 | 41.83 ± 1.67                |

PV = PlantVillage test set. Field = PlantDoc tomato, 8 classes (chance 12.5%). No tomato field image was used for self-supervised pre-training.
