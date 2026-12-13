**Table: class separation of frozen features (silhouette score)**

| Backbone      |   Silhouette score (test set) |
|:--------------|------------------------------:|
| Random init   |                         -0.09 |
| ImageNet      |                          0.03 |
| SimCLR (ours) |                          0.14 |

Higher is better; range -1 to 1. Cosine distance on standardised 1,280-d features of the 1,000 test images.
