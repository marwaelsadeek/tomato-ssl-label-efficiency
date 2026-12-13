**Table: SimCLR vs ImageNet fine-tuning, significance tests**

| Labels used   |   Mean accuracy difference SimCLR − ImageNet (pp) |   Paired t-test p (over seeds) |   McNemar exact p (seed 0) |   Only ImageNet correct |   Only SimCLR correct |
|:--------------|--------------------------------------------------:|-------------------------------:|---------------------------:|------------------------:|----------------------:|
| 1%            |                                             12.28 |                       0.000278 |                   2.48e-12 |                      79 |                   194 |
| 2%            |                                              3.74 |                       0.00185  |                   0.121    |                      98 |                   122 |
| 5%            |                                              1.98 |                       0.191    |                   0.0309   |                      70 |                    99 |
| 10%           |                                             -0.86 |                       0.259    |                   1        |                      59 |                    59 |
| 100%          |                                             -0.28 |                       0.385    |                   0.0525   |                      16 |                     6 |
