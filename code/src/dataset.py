# -*- coding: utf-8 -*-
"""
Leak-free Dataset & High-Throughput GPU Train-Only Online Augmentation Pipeline for RTX 5090.
"""

import math
from typing import List, Dict

from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DaCongDataset(Dataset):
    """
    Loads clean *_original RGB & 3-class masks into RAM once.
    Online augmentation is applied STRICTLY on training batches via `gpu_augment_batch`
    (zero augmentation on Val and Test).
    """
    def __init__(self, records: List[Dict], img_size: int = 512):
        self.records = records
        self.img_size = img_size
        self.images = []
        self.masks = []

        for r in self.records:
            bgr = cv2.imread(str(Path(__file__).resolve().parents[2] / r["image_path"]), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Cannot read image: {r['image_path']}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            lbl = cv2.imread(str(Path(__file__).resolve().parents[2] / r["label_path"]), cv2.IMREAD_UNCHANGED)
            if lbl is None:
                raise FileNotFoundError(f"Cannot read label: {r['label_path']}")
            if lbl.ndim == 3:
                lbl = lbl[..., 0]
            if rgb.shape[0] != img_size or rgb.shape[1] != img_size:
                rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
                lbl = cv2.resize(lbl, (img_size, img_size), interpolation=cv2.INTER_NEAREST)

            cls_mask = np.zeros_like(lbl, dtype=np.uint8)
            cls_mask[lbl == 85] = 1
            cls_mask[lbl == 170] = 2

            self.images.append(torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))))  # uint8 [3,H,W]
            self.masks.append(torch.from_numpy(np.ascontiguousarray(cls_mask)))                 # uint8 [H,W]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        return {
            "image_u8": self.images[idx],
            "mask_u8": self.masks[idx],
            "stem": rec["stem"],
            "scene": rec.get("scene", "unknown"),
        }


def normalize_rgb_gpu(imgs_01: torch.Tensor) -> torch.Tensor:
    mean = imgs_01.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = imgs_01.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (imgs_01 - mean) / std


@torch.no_grad()
def prepare_eval_batch_gpu(img_u8: torch.Tensor, mask_u8: torch.Tensor, device: torch.device):
    imgs = img_u8.to(device, non_blocking=True).float() / 255.0
    masks = mask_u8.to(device, non_blocking=True).long()
    return normalize_rgb_gpu(imgs), masks


@torch.no_grad()
def gpu_augment_train_batch(img_u8: torch.Tensor, mask_u8: torch.Tensor, device: torch.device):
    """
    GPU-accelerated online augmentation applied EXCLUSIVELY to training split:
    1. Random Horizontal Flip (p=0.5)
    2. Random Harvester Camera Affine (p=0.65): scale [0.90, 1.12], translate x ±7%, y ±4%, rotate ±6 deg
       with reflection padding (bilinear for RGB, exact nearest-neighbor for class mask)
    3. Random Brightness / Contrast (±0.22, p=0.55) & Saturation (±0.20, p=0.35)
    """
    imgs = img_u8.to(device, non_blocking=True).float() / 255.0
    masks = mask_u8.to(device, non_blocking=True).float().unsqueeze(1)  # [B,1,H,W]
    B, _, H, W = imgs.shape

    # 1. Horizontal Flip (p=0.5)
    flip_mask = torch.rand(B, device=device) < 0.5
    if flip_mask.any():
        imgs[flip_mask] = torch.flip(imgs[flip_mask], dims=[3])
        masks[flip_mask] = torch.flip(masks[flip_mask], dims=[3])

    # 2. Affine transform (p=0.65)
    do_aff = torch.rand(B, device=device) < 0.65
    if do_aff.any():
        scales = torch.empty(B, device=device).uniform_(0.90, 1.12)
        angles = torch.empty(B, device=device).uniform_(-6.0, 6.0) * (math.pi / 180.0)
        tx = torch.empty(B, device=device).uniform_(-0.07, 0.07) * 2.0
        ty = torch.empty(B, device=device).uniform_(-0.04, 0.04) * 2.0

        scales = torch.where(do_aff, scales, torch.ones_like(scales))
        angles = torch.where(do_aff, angles, torch.zeros_like(angles))
        tx = torch.where(do_aff, tx, torch.zeros_like(tx))
        ty = torch.where(do_aff, ty, torch.zeros_like(ty))

        inv_s = 1.0 / scales
        cos_a = torch.cos(angles) * inv_s
        sin_a = torch.sin(angles) * inv_s

        theta = torch.zeros(B, 2, 3, device=device, dtype=torch.float32)
        theta[:, 0, 0] = cos_a
        theta[:, 0, 1] = sin_a
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = -sin_a
        theta[:, 1, 1] = cos_a
        theta[:, 1, 2] = ty

        grid = F.affine_grid(theta, size=imgs.size(), align_corners=False)
        imgs = F.grid_sample(imgs, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        masks = F.grid_sample(masks, grid, mode="nearest", padding_mode="reflection", align_corners=False)

    # 3. Brightness & Contrast jitter (p=0.55)
    do_bc = (torch.rand(B, 1, 1, 1, device=device) < 0.55).float()
    alpha = 1.0 + do_bc * torch.empty(B, 1, 1, 1, device=device).uniform_(-0.22, 0.22)
    beta = do_bc * torch.empty(B, 1, 1, 1, device=device).uniform_(-0.18, 0.18)
    mean_lum = imgs.mean(dim=(2, 3), keepdim=True)
    imgs = ((imgs - mean_lum) * alpha + mean_lum + beta).clamp_(0.0, 1.0)

    # 4. Saturation jitter (p=0.35)
    do_sat = (torch.rand(B, 1, 1, 1, device=device) < 0.35).float()
    sat = 1.0 + do_sat * torch.empty(B, 1, 1, 1, device=device).uniform_(-0.20, 0.20)
    gray = 0.299 * imgs[:, 0:1] + 0.587 * imgs[:, 1:2] + 0.114 * imgs[:, 2:3]
    imgs = (gray + (imgs - gray) * sat).clamp_(0.0, 1.0)

    return normalize_rgb_gpu(imgs), masks.squeeze(1).round().long().clamp_(0, 2)
