**SSL vs ImageNet initialisation when both use LP-FT**

| Comparison (both LP-FT)   | Labels   |   Δ (pp) |     p |   Holm p |
|:--------------------------|:---------|---------:|------:|---------:|
| SimCLR − ImageNet         | 1%       |     6.3  | 0.008 |    0.023 |
| SimCLR − ImageNet         | 2%       |     1.92 | 0.276 |    0.552 |
| SimCLR − ImageNet         | 5%       |    -0.58 | 0.395 |    0.552 |
| BYOL − ImageNet           | 1%       |     8.62 | 0.002 |    0.005 |
| BYOL − ImageNet           | 2%       |     5.8  | 0.007 |    0.013 |
| BYOL − ImageNet           | 5%       |     3.78 | 0.007 |    0.013 |
| SimSiam − ImageNet        | 1%       |    -0.42 | 0.714 |    0.714 |
| SimSiam − ImageNet        | 2%       |    -4.52 | 0.053 |    0.105 |
| SimSiam − ImageNet        | 5%       |    -4.96 | 0.004 |    0.011 |


