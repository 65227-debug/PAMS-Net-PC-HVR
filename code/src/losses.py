# -*- coding: utf-8 -*-
"""
Unified Segmentation Loss Functions (computed in FP32 for numerical stability under BF16 AMP).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CEDiceLoss(nn.Module):
    """
    Equal-weighted Cross-Entropy + Foreground Multi-Class Soft Dice Loss (classes 1=Target Ridge, 2=Wheel Furrows).
    Used identically across ALL baselines, ablations, and proposed architectures to guarantee strict fairness.
    """
    def __init__(self, smooth: float = 1.0, ce_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.smooth = smooth
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> dict:
        logits_fp32 = logits.float()
        ce = F.cross_entropy(logits_fp32, targets)

        probs = F.softmax(logits_fp32, dim=1)
        one_hot = F.one_hot(targets.clamp(0, logits.shape[1] - 1), num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()

        # Foreground classes: 1 (Target Scallion Ridge) and 2 (Harvester Wheel Furrows)
        dice_losses = []
        for c in (1, 2):
            p = probs[:, c]
            g = one_hot[:, c]
            inter = (p * g).sum()
            denom = p.sum() + g.sum()
            dice_c = (2.0 * inter + self.smooth) / (denom + self.smooth)
            dice_losses.append(1.0 - dice_c)

        fg_dice_loss = 0.5 * (dice_losses[0] + dice_losses[1])
        total = self.ce_weight * ce + self.dice_weight * fg_dice_loss
        return {
            "loss": total,
            "ce_loss": ce.detach(),
            "fg_dice_loss": fg_dice_loss.detach(),
        }
