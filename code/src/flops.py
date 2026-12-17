# -*- coding: utf-8 -*-
"""
Exact PyTorch FLOPs / Params / RTX 5090 Latency Profiler.
Uses torch.utils.flop_counter.FlopCounterMode (built into PyTorch 2.x) so every Conv2d, Linear,
MatMul, SDPA, and Einsum operation is counted accurately without external package issues.
"""

from typing import Dict
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode


def profile_model_rtx5090(model: nn.Module, img_size: int = 512, warmup: int = 15, repeats: int = 60) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6

    # 1. Exact FLOPs at 1x3xHxW in FP32
    x_dummy = torch.randn(1, 3, img_size, img_size, device=device, dtype=torch.float32)
    with torch.no_grad():
        flop_counter = FlopCounterMode(display=False)
        with flop_counter:
            _ = model(x_dummy)
        gflops = float(flop_counter.get_total_flops()) / 1e9

    # 2. RTX 5090 BF16 single-frame inference latency & FPS
    for _ in range(warmup):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(x_dummy)
    torch.cuda.synchronize()

    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    starter.record()
    for _ in range(repeats):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(x_dummy)
    ender.record()
    torch.cuda.synchronize()
    total_ms = starter.elapsed_time(ender)
    latency_ms = float(total_ms / repeats)
    fps = float(1000.0 / max(latency_ms, 1e-6))

    if was_training:
        model.train()

    return {
        "Params_M": round(params_m, 3),
        "Trainable_Params_M": round(trainable_params_m, 3),
        "GFLOPs": round(gflops, 3),
        "Latency_ms": round(latency_ms, 3),
        "FPS": round(fps, 1),
    }
