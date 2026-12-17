# -*- coding: utf-8 -*-
"""
Comprehensive Strong Baseline Zoo for DaCong Harvester Target Ridge-Furrow Segmentation.

Includes:
1. UNet-Lite — Lightweight encoder-decoder baseline
2. DeepLabV3Plus-MBV2 — Lightweight MobileNetV2 ASPP baseline (widely used in CEA 2024-2026)
3. DeepLabV3Plus-R18 — Standard ResNet-18 ASPP agricultural segmentation baseline
4. FPN-R18 — Multi-scale Feature Pyramid Network strong baseline
5. UNet-R18 — ResNet-18 U-Net strong baseline
6. BiSeNetV2 — Real-time Detail + Semantic bilateral guided baseline (IJCV 2021)
7. PIDNet-S — Real-time P-I-D 3-branch boundary-aware baseline (CVPR 2023 / Agri-PIDNet 2026)
8. SegFormer-B0 — Hierarchical Vision Transformer segmentation baseline (NeurIPS 2021)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


class ConvBNReLU(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1, groups=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


# -------------------------------------------------------------------------
# 1. Lightweight U-Net Baseline
# -------------------------------------------------------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNReLU(in_c, out_c, 3, 1, 1),
            ConvBNReLU(out_c, out_c, 3, 1, 1),
        )

    def forward(self, x):
        return self.block(x)


class UNetLite(nn.Module):
    def __init__(self, num_classes: int = 3, base_c: int = 24):
        super().__init__()
        c1, c2, c3, c4, c5 = base_c, base_c * 2, base_c * 4, base_c * 8, base_c * 12
        self.enc1 = DoubleConv(3, c1)
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c1, c2))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c2, c3))
        self.enc4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c3, c4))
        self.bot = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c4, c5))

        self.dec4 = DoubleConv(c5 + c4, c4)
        self.dec3 = DoubleConv(c4 + c3, c3)
        self.dec2 = DoubleConv(c3 + c2, c2)
        self.dec1 = DoubleConv(c2 + c1, c1)
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.bot(e4)

        d4 = self.dec4(torch.cat([F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        return self.head(d1)


# -------------------------------------------------------------------------
# 2. BiSeNetV2 (Detail + Semantic + Bilateral Guided Aggregation)
# -------------------------------------------------------------------------
class DetailBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.s1 = nn.Sequential(ConvBNReLU(3, 64, 3, 2, 1), ConvBNReLU(64, 64, 3, 1, 1))
        self.s2 = nn.Sequential(ConvBNReLU(64, 64, 3, 2, 1), ConvBNReLU(64, 64, 3, 1, 1), ConvBNReLU(64, 64, 3, 1, 1))
        self.s3 = nn.Sequential(ConvBNReLU(64, 128, 3, 2, 1), ConvBNReLU(128, 128, 3, 1, 1), ConvBNReLU(128, 128, 3, 1, 1))

    def forward(self, x):
        return self.s3(self.s2(self.s1(x)))  # 1/8


class StemBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = ConvBNReLU(3, 16, 3, 2, 1)
        self.left = nn.Sequential(ConvBNReLU(16, 8, 1, 1, 0), ConvBNReLU(8, 16, 3, 2, 1))
        self.right = nn.MaxPool2d(3, 2, 1)
        self.fuse = ConvBNReLU(32, 16, 3, 1, 1)

    def forward(self, x):
        x = self.conv(x)
        return self.fuse(torch.cat([self.left(x), self.right(x)], dim=1))  # 1/4


class GatherExpansion(nn.Module):
    def __init__(self, in_c, out_c, stride=1, exp=6):
        super().__init__()
        mid = in_c * exp
        self.stride = stride
        if stride == 1:
            self.conv = nn.Sequential(
                ConvBNReLU(in_c, in_c, 3, 1, 1),
                ConvBNReLU(in_c, mid, 3, 1, 1, groups=in_c),
                ConvBNReLU(mid, out_c, 1, 1, 0, act=False),
            )
            self.short = nn.Identity() if in_c == out_c else ConvBNReLU(in_c, out_c, 1, 1, 0, act=False)
        else:
            self.conv = nn.Sequential(
                ConvBNReLU(in_c, in_c, 3, 1, 1),
                ConvBNReLU(in_c, mid, 3, 2, 1, groups=in_c, act=False),
                ConvBNReLU(mid, mid, 3, 1, 1, groups=mid),
                ConvBNReLU(mid, out_c, 1, 1, 0, act=False),
            )
            self.short = nn.Sequential(
                ConvBNReLU(in_c, in_c, 3, 2, 1, groups=in_c, act=False),
                ConvBNReLU(in_c, out_c, 1, 1, 0, act=False),
            )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv(x) + self.short(x))


class ContextEmbeddingBlock(nn.Module):
    def __init__(self, in_c=128):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_c)
        self.conv1 = ConvBNReLU(in_c, in_c, 1, 1, 0)
        self.conv2 = ConvBNReLU(in_c, in_c, 3, 1, 1)

    def forward(self, x):
        gap = F.adaptive_avg_pool2d(x, 1)
        gap = self.conv1(self.bn(gap))
        return self.conv2(x + gap)


class BGALayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.left1 = nn.Sequential(
            ConvBNReLU(128, 128, 3, 1, 1, groups=128, act=False),
            nn.Conv2d(128, 128, 1, 1, 0, bias=False),
        )
        self.left2 = nn.Sequential(
            ConvBNReLU(128, 128, 3, 2, 1, act=False),
            nn.AvgPool2d(3, 2, 1),
        )
        self.right1 = ConvBNReLU(128, 128, 3, 1, 1, act=False)
        self.right2 = nn.Sequential(
            ConvBNReLU(128, 128, 3, 1, 1, groups=128, act=False),
            nn.Conv2d(128, 128, 1, 1, 0, bias=False),
        )
        self.conv = ConvBNReLU(128, 128, 3, 1, 1)

    def forward(self, x_d, x_s):
        dsize = x_d.shape[-2:]
        l1 = self.left1(x_d)
        l2 = self.left2(x_d)
        r1 = F.interpolate(self.right1(x_s), size=dsize, mode="bilinear", align_corners=False)
        r2 = self.right2(x_s)
        out_l = l1 * torch.sigmoid(r1)
        out_r = F.interpolate(l2 * torch.sigmoid(r2), size=dsize, mode="bilinear", align_corners=False)
        return self.conv(out_l + out_r)


class BiSeNetV2(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.detail = DetailBranch()
        self.stem = StemBlock()
        self.s3 = nn.Sequential(GatherExpansion(16, 32, 2), GatherExpansion(32, 32, 1))
        self.s4 = nn.Sequential(GatherExpansion(32, 64, 2), GatherExpansion(64, 64, 1))
        self.s5 = nn.Sequential(
            GatherExpansion(64, 128, 2),
            GatherExpansion(128, 128, 1),
            GatherExpansion(128, 128, 1),
            GatherExpansion(128, 128, 1),
            ContextEmbeddingBlock(128),
        )
        self.bga = BGALayer()
        self.head = nn.Sequential(
            ConvBNReLU(128, 128, 3, 1, 1),
            nn.Conv2d(128, num_classes, 1),
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        xd = self.detail(x)
        xs = self.s5(self.s4(self.s3(self.stem(x))))
        feat = self.bga(xd, xs)
        out = self.head(feat)
        return F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)


# -------------------------------------------------------------------------
# 3. PIDNet-S (Proportional-Integral-Derivative 3-Branch Network, CVPR 2023)
# -------------------------------------------------------------------------
class BasicBlockPID(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = ConvBNReLU(in_c, out_c, 3, stride, 1)
        self.conv2 = ConvBNReLU(out_c, out_c, 3, 1, 1, act=False)
        self.down = None if (stride == 1 and in_c == out_c) else ConvBNReLU(in_c, out_c, 1, stride, 0, act=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        ident = x if self.down is None else self.down(x)
        return self.act(self.conv2(self.conv1(x)) + ident)


class PagFM(nn.Module):
    """Pixel-attention-guided fusion between P (detail) and I (context) branches."""
    def __init__(self, in_c, mid_c):
        super().__init__()
        self.f_p = ConvBNReLU(in_c, mid_c, 1, 1, 0, act=False)
        self.f_i = ConvBNReLU(in_c, mid_c, 1, 1, 0, act=False)
        self.up_i = ConvBNReLU(in_c, in_c, 1, 1, 0, act=False)

    def forward(self, p, i):
        i_up = F.interpolate(i, size=p.shape[-2:], mode="bilinear", align_corners=False)
        sim = torch.sigmoid((self.f_p(p) * self.f_i(i_up)).sum(dim=1, keepdim=True))
        return (1.0 - sim) * p + sim * self.up_i(i_up)


class LightBag(nn.Module):
    """Boundary-attention-guided fusion of P, I, and D branches."""
    def __init__(self, in_c):
        super().__init__()
        self.conv_p = ConvBNReLU(in_c, in_c, 1, 1, 0, act=False)
        self.conv_i = ConvBNReLU(in_c, in_c, 1, 1, 0, act=False)
        self.out = ConvBNReLU(in_c, in_c, 3, 1, 1)

    def forward(self, p, i, d):
        edge_att = torch.sigmoid(d)
        p_feat = self.conv_p((1.0 - edge_att) * i + p)
        i_feat = self.conv_i(i + edge_att * p)
        return self.out(p_feat + i_feat)


class DAPPM(nn.Module):
    """Deep Aggregation Pyramid Pooling Module used in PIDNet-S."""
    def __init__(self, in_c, branch_c, out_c):
        super().__init__()
        self.scale0 = ConvBNReLU(in_c, branch_c, 1, 1, 0)
        self.scale1 = nn.Sequential(nn.AvgPool2d(5, 2, 2), ConvBNReLU(in_c, branch_c, 1, 1, 0))
        self.scale2 = nn.Sequential(nn.AvgPool2d(9, 4, 4), ConvBNReLU(in_c, branch_c, 1, 1, 0))
        self.scale3 = nn.Sequential(nn.AvgPool2d(17, 8, 8), ConvBNReLU(in_c, branch_c, 1, 1, 0))
        self.scale4 = nn.Sequential(nn.AdaptiveAvgPool2d(1), ConvBNReLU(in_c, branch_c, 1, 1, 0))
        self.proc1 = ConvBNReLU(branch_c, branch_c, 3, 1, 1)
        self.proc2 = ConvBNReLU(branch_c, branch_c, 3, 1, 1)
        self.proc3 = ConvBNReLU(branch_c, branch_c, 3, 1, 1)
        self.proc4 = ConvBNReLU(branch_c, branch_c, 3, 1, 1)
        self.comp = ConvBNReLU(branch_c * 5, out_c, 1, 1, 0)
        self.short = ConvBNReLU(in_c, out_c, 1, 1, 0)

    def forward(self, x):
        h, w = x.shape[-2:]
        x0 = self.scale0(x)
        x1 = self.proc1(F.interpolate(self.scale1(x), size=(h, w), mode="bilinear", align_corners=False) + x0)
        x2 = self.proc2(F.interpolate(self.scale2(x), size=(h, w), mode="bilinear", align_corners=False) + x1)
        x3 = self.proc3(F.interpolate(self.scale3(x), size=(h, w), mode="bilinear", align_corners=False) + x2)
        x4 = self.proc4(F.interpolate(self.scale4(x), size=(h, w), mode="bilinear", align_corners=False) + x3)
        return self.comp(torch.cat([x0, x1, x2, x3, x4], dim=1)) + self.short(x)


class BottleneckPID(nn.Module):
    def __init__(self, in_c, mid_c, out_c, stride=1):
        super().__init__()
        self.conv1 = ConvBNReLU(in_c, mid_c, 1, 1, 0)
        self.conv2 = ConvBNReLU(mid_c, mid_c, 3, stride, 1)
        self.conv3 = ConvBNReLU(mid_c, out_c, 1, 1, 0, act=False)
        self.down = None if (stride == 1 and in_c == out_c) else ConvBNReLU(in_c, out_c, 1, stride, 0, act=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        ident = x if self.down is None else self.down(x)
        return self.act(self.conv3(self.conv2(self.conv1(x))) + ident)


class PIDNetS(nn.Module):
    def __init__(self, num_classes: int = 3, planes: int = 32):
        super().__init__()
        # Stem -> 1/4
        self.stem = nn.Sequential(
            ConvBNReLU(3, planes, 3, 2, 1),
            ConvBNReLU(planes, planes, 3, 2, 1),
        )
        self.layer1 = self._make_layer(planes, planes, 2, stride=1)          # 1/4
        self.layer2 = self._make_layer(planes, planes * 2, 2, stride=2)      # 1/8
        # I-branch (Context: 1/16 -> 1/32 -> 1/64 using official Bottleneck in stage 5)
        self.layer3_i = self._make_layer(planes * 2, planes * 4, 3, stride=2)  # 1/16
        self.layer4_i = self._make_layer(planes * 4, planes * 8, 3, stride=2)  # 1/32
        self.layer5_i = nn.Sequential(
            BottleneckPID(planes * 8, planes * 8, planes * 16, stride=2),
            BottleneckPID(planes * 16, planes * 8, planes * 16, stride=1),
        )
        self.spp = DAPPM(planes * 16, 96, planes * 4)

        # P-branch (Proportional detail @ 1/8)
        self.layer3_p = self._make_layer(planes * 2, planes * 2, 2, stride=1)
        self.compr3 = ConvBNReLU(planes * 4, planes * 2, 1, 1, 0)
        self.pag3 = PagFM(planes * 2, planes)

        self.layer4_p = self._make_layer(planes * 2, planes * 2, 2, stride=1)
        self.compr4 = ConvBNReLU(planes * 8, planes * 2, 1, 1, 0)
        self.pag4 = PagFM(planes * 2, planes)
        self.layer5_p = BottleneckPID(planes * 2, planes * 2, planes * 4, stride=1)

        # D-branch (Derivative boundary @ 1/8)
        self.layer3_d = BasicBlockPID(planes * 2, planes, stride=1)
        self.diff3 = ConvBNReLU(planes * 4, planes, 3, 1, 1)
        self.layer4_d = BasicBlockPID(planes, planes, stride=1)
        self.diff4 = ConvBNReLU(planes * 8, planes * 2, 3, 1, 1)
        self.layer5_d = BottleneckPID(planes, planes, planes * 4, stride=1)

        self.dfm = LightBag(planes * 4)
        self.head = nn.Sequential(
            ConvBNReLU(planes * 4, 128, 3, 1, 1),
            nn.Conv2d(128, num_classes, 1),
        )

    @staticmethod
    def _make_layer(in_c, out_c, blocks, stride=1):
        layers = [BasicBlockPID(in_c, out_c, stride=stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlockPID(out_c, out_c, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = self.layer2(self.layer1(self.stem(x)))  # 1/8, 64c
        h8, w8 = x.shape[-2:]

        x_p = self.layer3_p(x)
        x_d = self.layer3_d(x)
        x_i = self.layer3_i(x)  # 1/16

        x_p = self.pag3(x_p, self.compr3(x_i))
        x_d = x_d + F.interpolate(self.diff3(x_i), size=(h8, w8), mode="bilinear", align_corners=False)

        x_p = self.layer4_p(x_p)
        x_d = self.layer4_d(x_d)
        x_i = self.layer4_i(x_i)  # 1/32

        x_p = self.pag4(x_p, self.compr4(x_i))
        x_d_up4 = F.interpolate(self.diff4(x_i), size=(h8, w8), mode="bilinear", align_corners=False)
        x_p_5 = self.layer5_p(x_p)
        x_d_5 = self.layer5_d(x_d) + F.pad(x_d_up4, (0, 0, 0, 0, 0, x_p_5.shape[1] - x_d_up4.shape[1]))

        x_i_5 = self.spp(self.layer5_i(x_i))
        x_i_up = F.interpolate(x_i_5, size=(h8, w8), mode="bilinear", align_corners=False)

        fused = self.dfm(x_p_5, x_i_up, x_d_5)
        out = self.head(fused)
        return F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)


def build_baseline_model(name: str, num_classes: int = 3, pretrained: bool = False) -> nn.Module:
    weights = "imagenet" if pretrained else None
    if name == "unet_lite":
        if pretrained:
            raise ValueError("unet_lite is custom lightweight scratch architecture without ImageNet weights")
        return UNetLite(num_classes=num_classes, base_c=24)
    elif name == "deeplabv3p_mbv2":
        return smp.DeepLabV3Plus(encoder_name="mobilenet_v2", encoder_weights=weights, in_channels=3, classes=num_classes)
    elif name == "deeplabv3p_r18":
        return smp.DeepLabV3Plus(encoder_name="resnet18", encoder_weights=weights, in_channels=3, classes=num_classes)
    elif name == "fpn_r18":
        return smp.FPN(encoder_name="resnet18", encoder_weights=weights, in_channels=3, classes=num_classes)
    elif name == "unet_r18":
        return smp.Unet(encoder_name="resnet18", encoder_weights=weights, in_channels=3, classes=num_classes)
    elif name == "segformer_b0":
        return smp.Segformer(encoder_name="mit_b0", encoder_weights=weights, in_channels=3, classes=num_classes)
    elif name == "bisenetv2":
        if pretrained:
            raise ValueError("bisenetv2 has no standard ImageNet backbone")
        return BiSeNetV2(num_classes=num_classes)
    elif name == "pidnet_s":
        if pretrained:
            raise ValueError("pidnet_s has no standard ImageNet backbone in SMP")
        return PIDNetS(num_classes=num_classes, planes=32)
    else:
        raise KeyError(f"Unknown baseline model: {name}")
