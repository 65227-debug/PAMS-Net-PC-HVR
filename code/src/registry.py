# -*- coding: utf-8 -*-
"""
Unified Model Builder across Strong Baselines, Proposed Candidates, and Ablation Variants.
"""

import torch.nn as nn
from src.baselines import build_baseline_model
from src.proposed import PROPOSED_MODELS, build_proposed_model


def build_model(name: str, num_classes: int = 3, pretrained: bool = False) -> nn.Module:
    if name in PROPOSED_MODELS:
        return build_proposed_model(name, num_classes=num_classes, pretrained=pretrained)
    return build_baseline_model(name, num_classes=num_classes, pretrained=pretrained)
