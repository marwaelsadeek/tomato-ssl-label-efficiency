**Table: linear evaluation, paired t-tests over seeds**

| Comparison                  | Labels used   |   Mean Δ accuracy (pp) | Paired t p   | Holm-adjusted p   |
|:----------------------------|:--------------|-----------------------:|:-------------|:------------------|
| SimCLR (ours) − ImageNet    | 1%            |                   6.24 | 0.001        | 0.004             |
| SimCLR (ours) − ImageNet    | 5%            |                   0.28 | 0.734        | 0.734             |
| SimCLR (ours) − ImageNet    | 10%           |                  -1    | 0.258        | 0.517             |
| SimCLR (ours) − ImageNet    | 25%           |                  -2.1  | 0.029        | 0.086             |
| SimCLR (ours) − ImageNet    | 100%          |                  -0.5  | n/a          | n/a               |
| SimCLR (ours) − Random init | 1%            |                  39.44 | 1.32e-05     | 1.32e-05          |
| SimCLR (ours) − Random init | 5%            |                  42.6  | 4.49e-07     | 1.35e-06          |
| SimCLR (ours) − Random init | 10%           |                  42.84 | 2.12e-07     | 8.50e-07          |
| SimCLR (ours) − Random init | 25%           |                  39.44 | 1.27e-06     | 2.53e-06          |
| SimCLR (ours) − Random init | 100%          |                  33.3  | n/a          | n/a               |
| ImageNet − Random init      | 1%            |                  33.2  | 5.48e-06     | 5.48e-06          |
| ImageNet − Random init      | 5%            |                  42.32 | 2.02e-06     | 4.05e-06          |
| ImageNet − Random init      | 10%           |                  43.84 | 2.21e-08     | 8.83e-08          |
| ImageNet − Random init      | 25%           |                  41.54 | 2.83e-08     | 8.83e-08          |
| ImageNet − Random init      | 100%          |                  33.8  | n/a          | n/a               |

Holm-Bonferroni correction within each comparison. At 100% labels the classifier is deterministic (SD = 0), so no test is possible.
