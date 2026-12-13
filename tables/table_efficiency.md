**Model size, compute and speed (backbone + 10-class linear layer)**

| model                    |   input_px |   params_M |   size_fp32_MB |   size_fp16_MB |   GFLOPs (multiply-adds) |   CPU 1 thread, ms/image |   CPU 24 threads, ms/image |   GPU ms/image (batch 1) |   GPU images/s (batch 64) |
|:-------------------------|-----------:|-----------:|---------------:|---------------:|-------------------------:|-------------------------:|---------------------------:|-------------------------:|--------------------------:|
| EfficientNet-B0 (160 px) |        160 |       4.02 |          15.34 |           7.67 |                     0.2  |                    49.89 |                      45.67 |                    17.21 |                   4036.2  |
| EfficientNet-B0 (224 px) |        224 |       4.02 |          15.34 |           7.67 |                     0.38 |                    69.65 |                      49.62 |                    16.75 |                   3112.95 |
| DINOv2 ViT-S/14          |        224 |      21.63 |          82.52 |          41.26 |                     5.51 |                   369.74 |                      70.35 |                    13.55 |                   1687.86 |
| DINOv2 ViT-B/14          |        224 |      85.73 |         327.04 |         163.52 |                    21.94 |                  1380.45 |                     177.48 |                    13.94 |                    677.26 |
| CLIP ViT-B/16            |        224 |      85.81 |         327.33 |         163.66 |                    16.85 |                  1067.77 |                     140.43 |                    11.38 |                    859.88 |

CPU: Intel64 Family 6 Model 85 Stepping 4, GenuineIntel (48 logical cores); GPU: NVIDIA GeForce RTX 2080 Ti; PyTorch 2.11.0+cu128. Median of 50 runs after 10 warm-up runs.
