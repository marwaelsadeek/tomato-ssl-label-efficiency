**Backbone size and feature-extraction time**

| model                |   params_millions |   feature_dim |   extraction_minutes |   images |
|:---------------------|------------------:|--------------:|---------------------:|---------:|
| DINOv2 ViT-S/14      |             21.63 |           384 |                 0.58 |    10724 |
| DINOv2 ViT-B/14      |             85.72 |           768 |                 0.85 |    10724 |
| CLIP ViT-B/16        |             85.8  |           768 |                 1.2  |    10724 |
| ImageNet (EffNet-B0) |              4.01 |          1280 |                 0.45 |    10724 |
| SimCLR (EffNet-B0)   |              4.01 |          1280 |                 0.09 |    10724 |
| BYOL (EffNet-B0)     |              4.01 |          1280 |                 0.09 |    10724 |
| SimSiam (EffNet-B0)  |              4.01 |          1280 |                 0.09 |    10724 |


