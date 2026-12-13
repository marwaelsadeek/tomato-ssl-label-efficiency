**Table: field-image results, paired tests against ImageNet**

| Setting          | Comparison         |   n |   Mean Δ accuracy (pp) |   Paired t p |   Holm p |
|:-----------------|:-------------------|----:|-----------------------:|-------------:|---------:|
| Lab → field      | SimCLR − ImageNet  |   3 |                  -5.99 |      0.16    |    0.244 |
| Lab → field      | BYOL − ImageNet    |   3 |                  -7.5  |      0.014   |    0.041 |
| Lab → field      | SimSiam − ImageNet |   3 |                  -5.2  |      0.122   |    0.244 |
| Few field labels | SimCLR − ImageNet  |   5 |                  -6.7  |      0.048   |    0.145 |
| Few field labels | BYOL − ImageNet    |   5 |                  -2.2  |      0.397   |    0.397 |
| Few field labels | SimSiam − ImageNet |   5 |                  -6.33 |      0.076   |    0.152 |
| Few field labels | Random − ImageNet  |   5 |                 -26.51 |      0.00027 |    0.001 |

Holm correction across methods within each setting. n = seeds (lab → field) or random splits (few field labels).
