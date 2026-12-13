"""Model size, compute and speed: EfficientNet-B0 versus the foundation models.

Supports the deployment argument of the paper with measurements instead of a claim.
For every backbone + a 10-class linear layer it reports
  parameters (M), weight file size in float32 and float16 (MB), GFLOPs per image,
  CPU latency for one image (1 thread, like a phone core, and all threads),
  GPU latency for one image and GPU throughput (images/s, batch 64, mixed precision).
Weights do not matter for speed, so no weights are downloaded (random initialisation).
Writes results/efficiency.csv and tables/table_efficiency.{md,csv}.
"""
import os
import platform
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import DEVICE, FAST, build_backbone, out

RUNS = 10 if FAST else 50
WARMUP = 3 if FAST else 10


def models():
    import timm
    yield "EfficientNet-B0 (160 px)", lambda: build_backbone(None), 160, 1280
    yield "EfficientNet-B0 (224 px)", lambda: build_backbone(None), 224, 1280
    yield "DINOv2 ViT-S/14", lambda: timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=False, num_classes=0, img_size=224), 224, 384
    yield "DINOv2 ViT-B/14", lambda: timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=False, num_classes=0, img_size=224), 224, 768
    yield "CLIP ViT-B/16", lambda: timm.create_model("vit_base_patch16_clip_224.openai", pretrained=False, num_classes=0), 224, 768


def gflops(model, size):
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.randn(1, 3, size, size)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            model(x)
    return fc.get_total_flops() / 2 / 1e9  # multiply-adds, the usual "FLOPs" in papers


@torch.no_grad()
def latency(model, x, runs, warmup, sync=False):
    for _ in range(warmup):
        model(x)
    if sync:
        torch.cuda.synchronize()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        if sync:
            torch.cuda.synchronize()
        t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1000)


def main():
    rows = []
    n_threads = torch.get_num_threads()
    for name, make, size, dim in models():
        m = nn.Sequential(make(), nn.Linear(dim, 10)).cpu().eval()
        params = sum(p.numel() for p in m.parameters())
        row = {"model": name, "input_px": size, "params_M": params / 1e6, "size_fp32_MB": params * 4 / 2**20,
               "size_fp16_MB": params * 2 / 2**20, "GFLOPs (multiply-adds)": gflops(m, size)}
        x = torch.randn(1, 3, size, size)
        torch.set_num_threads(1)
        row["CPU 1 thread, ms/image"] = latency(m, x, max(RUNS // 2, 5), WARMUP)
        torch.set_num_threads(n_threads)
        row[f"CPU {n_threads} threads, ms/image"] = latency(m, x, RUNS, WARMUP)
        if DEVICE.type == "cuda":
            g = m.to(DEVICE)
            with torch.autocast("cuda"):
                row["GPU ms/image (batch 1)"] = latency(g, x.to(DEVICE), RUNS, WARMUP, sync=True)
                xb = torch.randn(64, 3, size, size, device=DEVICE)
                ms = latency(g, xb, max(RUNS // 2, 5), WARMUP, sync=True)
            row["GPU images/s (batch 64)"] = 64 / (ms / 1000)
            del g
            torch.cuda.empty_cache()
        rows.append(row)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out("results", "efficiency.csv"), index=False)
    cpu = platform.processor() or platform.machine()
    gpu = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "none"
    t = df.round(2)
    t.to_csv(out("tables", "table_efficiency.csv"), index=False)
    md = (f"**Model size, compute and speed (backbone + 10-class linear layer)**\n\n{t.to_markdown(index=False)}\n\n"
          f"CPU: {cpu} ({os.cpu_count()} logical cores); GPU: {gpu}; PyTorch {torch.__version__}. "
          f"Median of {RUNS} runs after {WARMUP} warm-up runs.\n")
    out("tables", "table_efficiency.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
