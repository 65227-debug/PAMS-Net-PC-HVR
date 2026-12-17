# -*- coding: utf-8 -*-
"""
Problem-Driven Cohesive Architectures & Equal-Budget Ablation Suite for
Autonomous Scallion Harvester Target Ridge & Dual Wheel-Furrow Perception.

Contains 3 distinct candidate paradigms for Autoresearch hypothesis screening on Val:
  1. Candidate A (`wpac_net`): Wavelet-Perspective Axial-Corridor Network (WPAC-Net)
     - M1: Subband-Preserving Haar Wavelet Downsampling (prevents Nyquist loss of 2-4px far-field furrows)
     - M2: Perspective-Coordinate Routed Poly-Kernel Block (calibrates scale RF by depth y & breaks multi-row symmetry via |x|)
     - M3: Directional Wavelet Leaf-Clutter Disentangling Skip Filter (suppresses HH diagonal leaf overhang clutter via LH/HL rut support)
     - M4: Coordinate-Aware Vertical-Horizontal Cross-Attention + Multi-Scale Adaptive Selection Decoder
           (scanline WxW neighbor-row competition + column HxH perspective continuity)
  2. Candidate B (`freqcirc_net`): Block-Circulant FFT Global & Anisotropic TV-PDE Network (FreqCirc-Net)
  3. Candidate C (`dualedge_skelnet`): Oriented-Edge Dual-Stream & Differentiable Skeleton Network (DualEdge-SkelNet)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

PROPOSED_MODELS = {}


def register_proposed(name: str):
    def decorator(fn):
        PROPOSED_MODELS[name] = fn
        return fn
    return decorator


def build_proposed_model(name: str, num_classes: int = 3, pretrained: bool = False) -> nn.Module:
    if name not in PROPOSED_MODELS:
        raise KeyError(f"Unknown proposed model: {name}. Available: {list(PROPOSED_MODELS.keys())}")
    return PROPOSED_MODELS[name](num_classes=num_classes, pretrained=pretrained)


# =========================================================================
# Shared Pure-PyTorch Mathematical Primitives (100% RTX 5090 sm_120 Native)
# =========================================================================

class ConvBNAct(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=None, d=1, g=1, act=True):
        super().__init__()
        if p is None:
            p = ((k - 1) * d // 2) if isinstance(k, int) else ((k[0] - 1) * d // 2, (k[1] - 1) * d // 2)
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, dilation=d, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.GELU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


def make_perspective_coord_grid(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    Returns [1, 4, H, W] physical camera perspective coordinate features:
      c0 = x in [-1, 1] (lateral offset from image center)
      c1 = y in [-1, 1] (perspective depth: -1 = far horizon, +1 = near harvester)
      c2 = |x| in [0, 1] (radial corridor distance from central target axis)
      c3 = x / (0.65 + 0.35 * (y + 1)) (perspective vanishing-ray slope coordinate!)
    """
    yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1).expand(1, 1, h, w)
    xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).view(1, 1, 1, w).expand(1, 1, h, w)
    abs_x = xx.abs()
    ray_slope = xx / (0.45 + 0.55 * (yy + 1.0) * 0.5 + 0.25)
    return torch.cat([xx, yy, abs_x, ray_slope], dim=1)


class HaarDWT2D(nn.Module):
    """Exact orthogonal 2D Haar Discrete Wavelet Transform in pure PyTorch."""
    def __init__(self):
        super().__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        lh = torch.tensor([[0.5, -0.5], [0.5, -0.5]])  # Vertical edges (horizontal diff) -> ridge/furrow flanks!
        hl = torch.tensor([[0.5, 0.5], [-0.5, -0.5]])  # Horizontal edges (vertical diff)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])  # Diagonal high-freq clutter -> crisscrossing scallion leaves!
        filt = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)  # [4, 1, 2, 2]
        self.register_buffer("filt", filt)

    def forward(self, x: torch.Tensor):
        B, C, H, W = x.shape
        ph, pw = H % 2, W % 2
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        w = self.filt.to(dtype=x.dtype).repeat(C, 1, 1, 1)
        y = F.conv2d(x, w, stride=2, groups=C).view(B, C, 4, (H + ph) // 2, (W + pw) // 2)
        return y[:, :, 0], y[:, :, 1], y[:, :, 2], y[:, :, 3], (H, W)


class HaarIDWT2D(nn.Module):
    """Exact inverse 2D Haar Discrete Wavelet Transform."""
    def __init__(self):
        super().__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        lh = torch.tensor([[0.5, -0.5], [0.5, -0.5]])
        hl = torch.tensor([[0.5, 0.5], [-0.5, -0.5]])
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
        filt = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer("filt", filt)

    def forward(self, ll, lh, hl, hh, out_size=None):
        B, C, H, W = ll.shape
        x = torch.stack([ll, lh, hl, hh], dim=2).view(B, C * 4, H, W)
        w = self.filt.to(dtype=x.dtype).repeat(C, 1, 1, 1)
        y = F.conv_transpose2d(x, w, stride=2, groups=C)
        if out_size is not None:
            y = y[:, :, :out_size[0], :out_size[1]]
        return y


# =========================================================================
# Candidate A: WPAC-Net (Wavelet-Perspective Axial-Corridor Network)
# =========================================================================

class SubbandWaveletDownsample(nn.Module):
    """
    M1: Lossless Subband-Preserving Wavelet Downsampling.
    Preserves all 4 Haar wavelet subbands [LL, LH, HL, HH] during spatial 2x downsampling
    and uses high-frequency furrow edge magnitude to modulate low-frequency bed structure,
    preventing 2-4 px far-field wheel furrows from being washed out by strided pooling.
    """
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.dwt = HaarDWT2D()
        self.edge_gate = nn.Sequential(
            ConvBNAct(in_c * 3, in_c, k=1),
            nn.Conv2d(in_c, in_c, kernel_size=3, padding=1, groups=in_c, bias=True),
            nn.Sigmoid(),
        )
        self.fuse = nn.Sequential(
            ConvBNAct(in_c * 4, out_c, k=1),
            ConvBNAct(out_c, out_c, k=3, g=out_c),
            ConvBNAct(out_c, out_c, k=1, act=False),
        )
        self.short = ConvBNAct(in_c, out_c, k=3, s=2, act=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ll, lh, hl, hh, _ = self.dwt(x)
        highs = torch.cat([lh, hl, hh], dim=1)
        g = self.edge_gate(highs)
        ll_enh = ll * (1.0 + g)
        out = self.fuse(torch.cat([ll_enh, lh, hl, hh], dim=1))
        return self.act(out + self.short(x))


class PerspectivePolyScopeBlock(nn.Module):
    """
    M2: Perspective-Coordinate Routed Poly-Kernel Scope Block.
    Directly couples camera perspective geometry (x, y, |x|, ray_slope) with 3 complementary
    receptive-field scopes:
      - Micro scope (3x3 DW): captures 2-5 px far-field furrow tips near vanishing point (y -> -1)
      - Medium dilated scope (5x5 DW, d=2, RF=9): captures mid-field ridge-furrow shoulder transitions
      - Anisotropic Corridor Strip scope (1x11 + 11x1 DW): captures wide near-field longitudinal ruts (y -> +1)
    Perspective coordinates predict both per-pixel Softmax scale routing weights AND lateral corridor modulation.
    """
    def __init__(self, dim: int, strip_k: int = 11):
        super().__init__()
        self.pre = ConvBNAct(dim, dim, k=1)
        self.b_micro = ConvBNAct(dim, dim, k=3, g=dim)
        self.b_med = ConvBNAct(dim, dim, k=5, d=2, g=dim)
        self.b_strip = nn.Sequential(
            nn.Conv2d(dim, dim, (strip_k, 1), padding=(strip_k // 2, 0), groups=dim, bias=False),
            nn.Conv2d(dim, dim, (1, strip_k), padding=(0, strip_k // 2), groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        mid_c = max(dim // 4, 16)
        self.coord_router = nn.Sequential(
            nn.Conv2d(4, mid_c, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(mid_c, 3 * dim, kernel_size=1, bias=True),
        )
        self.coord_corridor_bias = nn.Sequential(
            nn.Conv2d(4, mid_c, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(mid_c, dim, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.post = ConvBNAct(dim, dim, k=1, act=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        feat = self.pre(x)
        f1 = self.b_micro(feat)
        f2 = self.b_med(feat)
        f3 = self.b_strip(feat)

        coords = make_perspective_coord_grid(H, W, x.device, x.dtype)  # [1, 4, H, W]
        route_w = self.coord_router(coords).view(1, 3, C, H, W).softmax(dim=1)
        corridor_gate = self.coord_corridor_bias(coords)  # [1, C, H, W]

        fused = route_w[:, 0] * f1 + route_w[:, 1] * f2 + route_w[:, 2] * f3
        fused = fused * (0.5 + corridor_gate)
        return self.act(x + self.post(fused))


class IsotropicResidualBlock(nn.Module):
    """Ablation control for M2: standard parameter-matched isotropic 3x3 depthwise-separable block without perspective routing or strip scopes."""
    def __init__(self, dim: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNAct(dim, dim * 2, k=1),
            ConvBNAct(dim * 2, dim * 2, k=3, g=dim * 2),
            ConvBNAct(dim * 2, dim, k=1, act=False),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class WaveletLeafDisentangleSkip(nn.Module):
    """
    M3: Directional Wavelet Leaf-Clutter Disentangling Filter on Skip Connections.
    Inspired by TGRS 2025 WDFN-DEM & CVPR 2026 REM:
    - LH captures vertical ridge-furrow longitudinal step edges -> enhanced via (7,1) longitudinal strip conv.
    - HL captures horizontal texture transitions -> enhanced via (1,7) lateral conv.
    - HH captures diagonal high-frequency overhanging scallion leaf clutter -> suppressed unless supported by
      co-located LH/HL furrow boundary energy: HH_clean = HH * sigmoid(Conv1x1(|LH'| + |HL'|)).
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dwt = HaarDWT2D()
        self.idwt = HaarIDWT2D()
        self.ll_conv = ConvBNAct(dim, dim, k=3, g=dim)
        self.lh_strip = nn.Sequential(
            nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            ConvBNAct(dim, dim, k=1),
        )
        self.hl_strip = nn.Sequential(
            nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            ConvBNAct(dim, dim, k=1),
        )
        self.hh_gate = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.hh_conv = ConvBNAct(dim, dim, k=3, g=dim)
        self.out_proj = ConvBNAct(dim, dim, k=1, act=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ll, lh, hl, hh, out_sz = self.dwt(x)
        ll_o = self.ll_conv(ll)
        lh_o = self.lh_strip(lh)
        hl_o = self.hl_strip(hl)
        support_gate = self.hh_gate(lh_o.abs() + hl_o.abs())
        hh_o = self.hh_conv(hh) * support_gate
        rec = self.idwt(ll_o, lh_o, hl_o, hh_o, out_size=out_sz)
        return self.act(x + self.out_proj(rec))


class PerspectiveAxialCompetition(nn.Module):
    """
    M4: Coordinate-Injected Vertical-Horizontal Cross-Attention (Perspective Axial Competition).
    - Injects 4D perspective coordinate embedding so queries/keys carry explicit scanline depth y & azimuth x.
    - Horizontal Row-Competition Branch (WxW per row y): compares all periodic parallel ridges/furrows across
      the horizontal scanline to suppress non-target background rows!
    - Vertical Ray-Continuity Branch (HxH per column x): propagates high-confidence near-field furrow/ridge
      features toward the far-field vanishing point!
    """
    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.coord_emb = nn.Conv2d(4, dim, kernel_size=1, bias=True)
        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.out_proj = nn.Sequential(
            ConvBNAct(dim * 2, dim, k=1, act=False),
        )
        self.ffn = nn.Sequential(
            ConvBNAct(dim, dim * 2, k=1),
            ConvBNAct(dim * 2, dim * 2, k=3, g=dim * 2),
            ConvBNAct(dim * 2, dim, k=1, act=False),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        coords = make_perspective_coord_grid(H, W, x.device, x.dtype)
        xk = x + self.coord_emb(coords)

        q = self.q_proj(xk)
        k = self.k_proj(xk)
        v = self.v_proj(x)

        # 1. Horizontal scanline competition: [B*H, heads, W, head_dim]
        qh = q.permute(0, 2, 1, 3).reshape(B * H, self.num_heads, self.head_dim, W).transpose(-1, -2)
        kh = k.permute(0, 2, 1, 3).reshape(B * H, self.num_heads, self.head_dim, W).transpose(-1, -2)
        vh = v.permute(0, 2, 1, 3).reshape(B * H, self.num_heads, self.head_dim, W).transpose(-1, -2)
        out_h = F.scaled_dot_product_attention(qh, kh, vh)  # Flash/Memory-efficient SDPA on RTX 5090!
        out_h = out_h.transpose(-1, -2).reshape(B, H, C, W).permute(0, 2, 1, 3)

        # 2. Vertical perspective trajectory continuity: [B*W, heads, H, head_dim]
        qv = q.permute(0, 3, 1, 2).reshape(B * W, self.num_heads, self.head_dim, H).transpose(-1, -2)
        kv = k.permute(0, 3, 1, 2).reshape(B * W, self.num_heads, self.head_dim, H).transpose(-1, -2)
        vv = v.permute(0, 3, 1, 2).reshape(B * W, self.num_heads, self.head_dim, H).transpose(-1, -2)
        out_v = F.scaled_dot_product_attention(qv, kv, vv)
        out_v = out_v.transpose(-1, -2).reshape(B, W, C, H).permute(0, 2, 3, 1)

        x = self.act(x + self.out_proj(torch.cat([out_h, out_v], dim=1)))
        x = self.act(x + self.ffn(x))
        return x


class MultiScaleAdaptiveFeatureSelector(nn.Module):
    """
    Adaptive Scale-Arbitrated Feature Selector (inspired by TGRS 2025 MADSNet-MFS).
    Fuses multi-resolution decoder stages [1/4, 1/8, 1/16] via a shared master context gate
    so 2px far-field furrow tips and 60px near-field beds select their optimal scale representation.
    """
    def __init__(self, dims, mid_c: int = 64):
        super().__init__()
        self.projs = nn.ModuleList([ConvBNAct(d, mid_c, k=1) for d in dims])
        self.master_fuse = ConvBNAct(mid_c * len(dims), mid_c, k=3)
        self.gate_mas = nn.Conv2d(mid_c, mid_c, 1, bias=False)
        self.gate_sub = nn.Conv2d(mid_c, mid_c, 1, bias=False)
        self.gate_out = nn.Sequential(nn.GELU(), nn.Conv2d(mid_c, mid_c, 1, bias=True), nn.Sigmoid())
        self.out_conv = ConvBNAct(mid_c * len(dims), mid_c, k=3)

    def forward(self, feats):
        target_sz = feats[0].shape[-2:]
        aligned = [
            p(f) if f.shape[-2:] == target_sz else F.interpolate(p(f), size=target_sz, mode="bilinear", align_corners=False)
            for p, f in zip(self.projs, feats)
        ]
        f_mas = self.master_fuse(torch.cat(aligned, dim=1))
        g_m = self.gate_mas(f_mas)
        selected = []
        for fi in aligned:
            gi = self.gate_out(g_m + self.gate_sub(fi))
            selected.append(fi + gi * f_mas)
        return self.out_conv(torch.cat(selected, dim=1))


class WPACNet(nn.Module):
    """
    Wavelet-Perspective Axial-Corridor Network (WPAC-Net).
    Supports clean, equal-capacity component toggles for rigorous ablation studies:
      - use_wavedown (M1): SubbandWaveletDownsample vs standard strided Conv3x3
      - use_persp_pks (M2): PerspectivePolyScopeBlock vs isotropic 3x3 DW-separable block
      - use_wavelet_skip (M3): WaveletLeafDisentangleSkip vs identity skip
      - use_vhca (M4): PerspectiveAxialCompetition vs local 3x3 residual blocks
    Also supports optional ImageNet-pretrained ResNet-18 hybrid encoder (`pretrained=True`) for the
    supplementary pretrained comparison table!
    """
    def __init__(
        self,
        num_classes: int = 3,
        dims=(48, 96, 160, 256),
        use_wavedown: bool = True,
        use_persp_pks: bool = True,
        use_wavelet_skip: bool = True,
        use_vhca: bool = True,
        pretrained_backbone: bool = False,
    ):
        super().__init__()
        self.pretrained_backbone = pretrained_backbone
        c1, c2, c3, c4 = dims

        if pretrained_backbone:
            # Hybrid Pretrained ResNet-18 Encoder + WPAC Perspective-Wavelet-Axial Decoder/Context
            r18 = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
            self.stem = nn.Sequential(r18.conv1, r18.bn1, r18.relu)  # 1/2, 64c
            self.enc1 = nn.Sequential(r18.maxpool, r18.layer1)       # 1/4, 64c
            self.enc2 = r18.layer2                                   # 1/8, 128c
            self.enc3 = r18.layer3                                   # 1/16, 256c
            self.enc4 = r18.layer4                                   # 1/32, 512c
            c0, c1, c2, c3, c4 = 64, 64, 128, 256, 512
            self.p3_adapt = PerspectivePolyScopeBlock(c3, strip_k=9) if use_persp_pks else nn.Identity()
            self.p4_adapt = PerspectivePolyScopeBlock(c4, strip_k=7) if use_persp_pks else nn.Identity()
        else:
            c0 = 32
            self.stem = nn.Sequential(
                ConvBNAct(3, c0, k=3, s=2),
                ConvBNAct(c0, c0, k=3, s=1),
            )  # 1/2
            down_cls = SubbandWaveletDownsample if use_wavedown else (lambda ic, oc: ConvBNAct(ic, oc, k=3, s=2))
            blk_fn = (lambda d, sk: PerspectivePolyScopeBlock(d, strip_k=sk)) if use_persp_pks else (lambda d, sk: IsotropicResidualBlock(d))

            self.down1 = down_cls(c0, c1)  # 1/4
            self.stage1 = nn.Sequential(blk_fn(c1, 13), blk_fn(c1, 13))

            self.down2 = down_cls(c1, c2)  # 1/8
            self.stage2 = nn.Sequential(blk_fn(c2, 11), blk_fn(c2, 11))

            self.down3 = down_cls(c2, c3)  # 1/16
            self.stage3 = nn.Sequential(blk_fn(c3, 9), blk_fn(c3, 9))

            self.down4 = down_cls(c3, c4)  # 1/32
            self.stage4 = nn.Sequential(blk_fn(c4, 7), blk_fn(c4, 7))

        # M3: Wavelet Leaf-Clutter Disentangling on spatial skip connections (1/2, 1/4, 1/8)
        self.skip0 = WaveletLeafDisentangleSkip(c0) if use_wavelet_skip else nn.Identity()
        self.skip1 = WaveletLeafDisentangleSkip(c1) if use_wavelet_skip else nn.Identity()
        self.skip2 = WaveletLeafDisentangleSkip(c2) if use_wavelet_skip else nn.Identity()

        # M4: Perspective Axial Row-Column Competition at 1/16 and 1/32
        if use_vhca:
            self.ctx3 = PerspectiveAxialCompetition(c3, num_heads=4)
            self.ctx4 = PerspectiveAxialCompetition(c4, num_heads=8)
        else:
            self.ctx3 = IsotropicResidualBlock(c3)
            self.ctx4 = IsotropicResidualBlock(c4)

        # Top-down Progressive Decoder + Adaptive Multi-Scale Selection at 1/4 + Sharp 1/2 Boundary Fusion
        dec_c = 64
        self.up4_3 = ConvBNAct(c4 + c3, c3, k=3)
        self.up3_2 = ConvBNAct(c3 + c2, c2, k=3)
        self.up2_1 = ConvBNAct(c2 + c1, c1, k=3)
        self.mfs_feat = MultiScaleAdaptiveFeatureSelector([c1, c2, c3], mid_c=dec_c)
        self.up1_0 = ConvBNAct(dec_c + c0, c0, k=3)
        self.final_head = nn.Sequential(
            ConvBNAct(c0, c0, k=3),
            nn.Conv2d(c0, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2:]
        s0 = self.stem(x)  # 1/2
        if self.pretrained_backbone:
            s1 = self.enc1(s0)
            s2 = self.enc2(s1)
            s3 = self.p3_adapt(self.enc3(s2))
            s4 = self.p4_adapt(self.enc4(s3))
        else:
            s1 = self.stage1(self.down1(s0))  # 1/4
            s2 = self.stage2(self.down2(s1))  # 1/8
            s3 = self.stage3(self.down3(s2))  # 1/16
            s4 = self.stage4(self.down4(s3))  # 1/32

        s3 = self.ctx3(s3)
        s4 = self.ctx4(s4)

        k0 = self.skip0(s0)
        k1 = self.skip1(s1)
        k2 = self.skip2(s2)

        d3 = self.up4_3(torch.cat([F.interpolate(s4, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], dim=1))
        d2 = self.up3_2(torch.cat([F.interpolate(d3, size=k2.shape[-2:], mode="bilinear", align_corners=False), k2], dim=1))
        d1 = self.up2_1(torch.cat([F.interpolate(d2, size=k1.shape[-2:], mode="bilinear", align_corners=False), k1], dim=1))

        # Adaptive Multi-Scale Selection at 1/4 resolution (128x128) + high-res 1/2 wavelet-clean boundary fusion
        mfs_q = self.mfs_feat([d1, d2, d3])  # [B, 64, H/4, W/4]
        d0 = self.up1_0(torch.cat([F.interpolate(mfs_q, size=k0.shape[-2:], mode="bilinear", align_corners=False), k0], dim=1))
        logits_half = self.final_head(d0)
        return F.interpolate(logits_half, size=(H, W), mode="bilinear", align_corners=False)


# =========================================================================
# Candidate B: FreqCirc-Net (Block-Circulant FFT & Anisotropic TV-PDE Network)
# =========================================================================

class StripGatingBlock(nn.Module):
    """Inspired by Strip R-CNN (AAAI 2026)."""
    def __init__(self, dim: int, k_strip: int = 17):
        super().__init__()
        self.p1 = nn.Conv2d(dim, dim, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(dim)
        self.act = nn.GELU()
        self.dw0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim, bias=False)
        self.dw1 = nn.Conv2d(dim, dim, (1, k_strip), padding=(0, k_strip // 2), groups=dim, bias=False)
        self.dw2 = nn.Conv2d(dim, dim, (k_strip, 1), padding=(k_strip // 2, 0), groups=dim, bias=False)
        self.pw = nn.Conv2d(dim, dim, 1, bias=False)
        self.p2 = ConvBNAct(dim, dim, k=1, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.act(self.bn1(self.p1(x)))
        gate = self.pw(self.dw2(self.dw1(self.dw0(u))))
        return self.act(x + self.p2(u * gate))


class CirculantFFTGlobalBlock(nn.Module):
    """2D FFT Block-Circulant Global Attention (AAAI 2026) — float32 safe under BF16 AMP."""
    def __init__(self, dim: int):
        super().__init__()
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.gate = nn.Sequential(nn.Conv2d(dim, dim, 1), nn.SiLU())
        self.proj = ConvBNAct(dim, dim, k=1, act=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            B, C, H, W = xf.shape
            g = self.gate(xf)
            q, k, v = torch.chunk(self.qkv(xf), 3, dim=1)

            qf = torch.fft.rfft2(q, dim=(-2, -1), norm="ortho")
            kf = torch.fft.rfft2(k, dim=(-2, -1), norm="ortho")
            vf = torch.fft.rfft2(v, dim=(-2, -1), norm="ortho")

            corr = torch.fft.irfft2(torch.conj(qf) * kf, s=(H, W), dim=(-2, -1), norm="ortho")
            attn = corr.view(B, C, H * W).softmax(dim=-1).view(B, C, H, W)
            af = torch.fft.rfft2(attn, dim=(-2, -1))
            out = torch.fft.irfft2(torch.conj(af) * vf, s=(H, W), dim=(-2, -1), norm="ortho")
            out = (out * g).to(orig_dtype)
        return self.act(x + self.proj(out))


class AnisotropicTVRefiner(nn.Module):
    """Unrolled Perona-Malik / Total Variation PDE Module (inspired by TGRS 2025 IOVarNet-TVIM)."""
    def __init__(self, dim: int, steps: int = 3):
        super().__init__()
        self.steps = steps
        self.step_size = nn.Parameter(torch.full((1, dim, 1, 1), 0.12))
        self.fidelity = ConvBNAct(dim * 2, dim, k=1, act=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x
        tau = self.step_size.clamp(0.01, 0.24)
        for _ in range(self.steps):
            up = F.pad(u, (1, 1, 1, 1), mode="replicate")
            dn = up[:, :, :-2, 1:-1] - u
            ds = up[:, :, 2:, 1:-1] - u
            dw = up[:, :, 1:-1, :-2] - u
            de = up[:, :, 1:-1, 2:] - u
            gn = torch.rsqrt(dn * dn + 1e-4)
            gs = torch.rsqrt(ds * ds + 1e-4)
            gw = torch.rsqrt(dw * dw + 1e-4)
            ge = torch.rsqrt(de * de + 1e-4)
            div = gn * dn + gs * ds + gw * dw + ge * de
            u = u + tau * div
        return self.act(u + self.fidelity(torch.cat([u, x], dim=1)))


class FreqCircNet(nn.Module):
    def __init__(self, num_classes: int = 3, dims=(48, 96, 160, 256)):
        super().__init__()
        c0, c1, c2, c3, c4 = 32, dims[0], dims[1], dims[2], dims[3]
        self.stem = nn.Sequential(ConvBNAct(3, c0, 3, 2), ConvBNAct(c0, c0, 3, 1))
        self.s1 = nn.Sequential(ConvBNAct(c0, c1, 3, 2), StripGatingBlock(c1, 19), StripGatingBlock(c1, 19))
        self.s2 = nn.Sequential(ConvBNAct(c1, c2, 3, 2), StripGatingBlock(c2, 15), StripGatingBlock(c2, 15))
        self.s3 = nn.Sequential(ConvBNAct(c2, c3, 3, 2), StripGatingBlock(c3, 11), CirculantFFTGlobalBlock(c3))
        self.s4 = nn.Sequential(ConvBNAct(c3, c4, 3, 2), CirculantFFTGlobalBlock(c4), CirculantFFTGlobalBlock(c4))

        self.d3 = ConvBNAct(c4 + c3, c3, 3)
        self.d2 = nn.Sequential(ConvBNAct(c3 + c2, c2, 3), AnisotropicTVRefiner(c2, steps=2))
        self.d1 = nn.Sequential(ConvBNAct(c2 + c1, c1, 3), AnisotropicTVRefiner(c1, steps=2))
        self.d0 = nn.Sequential(ConvBNAct(c1 + c0, c0, 3), AnisotropicTVRefiner(c0, steps=3))
        self.head = nn.Conv2d(c0, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2:]
        e0 = self.stem(x)
        e1 = self.s1(e0)
        e2 = self.s2(e1)
        e3 = self.s3(e2)
        e4 = self.s4(e3)

        u3 = self.d3(torch.cat([F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        u0 = self.d0(torch.cat([F.interpolate(u1, size=e0.shape[-2:], mode="bilinear", align_corners=False), e0], dim=1))
        return F.interpolate(self.head(u0), size=(H, W), mode="bilinear", align_corners=False)


# =========================================================================
# Candidate C: DualEdge-SkelNet (Oriented-Edge Dual-Stream + Soft Skeleton Head)
# =========================================================================

class SmoothMorphSkeletonRefiner(nn.Module):
    """Differentiable Fenchel-Legendre Log-Sum-Exp Morphological Skeleton Gate (inspired by TGRS 2025 MorSP)."""
    def __init__(self, dim: int):
        super().__init__()
        self.alpha = 0.25
        self.fuse = ConvBNAct(dim + 3, dim, k=3)

    def _soft_erode(self, u: torch.Tensor) -> torch.Tensor:
        # Smooth min via -alpha * logsumexp(-u/alpha) over 3x3 neighborhood
        patches = F.unfold(u, kernel_size=3, padding=1).view(u.shape[0], u.shape[1], 9, u.shape[2], u.shape[3])
        return -self.alpha * torch.logsumexp(-patches / self.alpha, dim=2)

    def _soft_dilate(self, u: torch.Tensor) -> torch.Tensor:
        patches = F.unfold(u, kernel_size=3, padding=1).view(u.shape[0], u.shape[1], 9, u.shape[2], u.shape[3])
        return self.alpha * torch.logsumexp(patches / self.alpha, dim=2)

    def forward(self, feat: torch.Tensor, coarse_logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(coarse_logits.float(), dim=1)
        e1 = self._soft_erode(probs)
        o1 = self._soft_dilate(e1)
        skel_res = (probs - o1).clamp(0.0, 1.0).to(feat.dtype)
        return self.fuse(torch.cat([feat, skel_res], dim=1))


class DualEdgeSkelNet(nn.Module):
    def __init__(self, num_classes: int = 3, dims=(48, 96, 160, 256)):
        super().__init__()
        c0, c1, c2, c3, c4 = 32, dims[0], dims[1], dims[2], dims[3]
        self.stem = ConvBNAct(3, c0, 3, 2)  # 1/2

        # Oriented Residual Edge Stream at 1/4 resolution (inspired by EGCM-UNet ORCEB)
        self.edge_branch = nn.Sequential(
            ConvBNAct(c0, c1, 3, 2),
            StripGatingBlock(c1, 15),
            StripGatingBlock(c1, 15),
        )
        self.edge_head = nn.Conv2d(c1, 1, kernel_size=1)

        # Semantic stream
        self.s1 = nn.Sequential(ConvBNAct(c0, c1, 3, 2), IsotropicResidualBlock(c1))
        self.s2 = nn.Sequential(ConvBNAct(c1, c2, 3, 2), IsotropicResidualBlock(c2), IsotropicResidualBlock(c2))
        self.s3 = nn.Sequential(ConvBNAct(c2, c3, 3, 2), IsotropicResidualBlock(c3), PerspectiveAxialCompetition(c3, 4))
        self.s4 = nn.Sequential(ConvBNAct(c3, c4, 3, 2), PerspectiveAxialCompetition(c4, 8))

        self.d3 = ConvBNAct(c4 + c3, c3, 3)
        self.d2 = ConvBNAct(c3 + c2, c2, 3)
        self.d1 = ConvBNAct(c2 + c1, c1, 3)
        self.coarse_head = nn.Conv2d(c1, num_classes, 1)
        self.skel_refiner = SmoothMorphSkeletonRefiner(c1)
        self.final_head = nn.Sequential(ConvBNAct(c1 + c0, c0, 3), nn.Conv2d(c0, num_classes, 1))

    def forward(self, x: torch.Tensor):
        H, W = x.shape[-2:]
        e0 = self.stem(x)
        edge_feat = self.edge_branch(e0)
        edge_logits_q = self.edge_head(edge_feat)
        edge_att = torch.sigmoid(edge_logits_q)

        f1 = self.s1(e0) * (1.0 + edge_att)
        f2 = self.s2(f1) * (1.0 + F.avg_pool2d(edge_att, 2))
        f3 = self.s3(f2)
        f4 = self.s4(f3)

        u3 = self.d3(torch.cat([F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False), f3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u3, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1 + edge_feat], dim=1))

        coarse_q = self.coarse_head(u1)
        u1_ref = self.skel_refiner(u1, coarse_q)
        u0 = F.interpolate(u1_ref, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        logits = F.interpolate(self.final_head(torch.cat([u0, e0], dim=1)), size=(H, W), mode="bilinear", align_corners=False)

        if self.training:
            edge_up = F.interpolate(edge_logits_q.float(), size=(H, W), mode="bilinear", align_corners=False)
            coarse_up = F.interpolate(coarse_q.float(), size=(H, W), mode="bilinear", align_corners=False)

            def _aux_loss(gt_masks: torch.Tensor):
                # Morphological ground-truth foreground boundary
                fg = (gt_masks > 0).float().unsqueeze(1)
                dil = F.max_pool2d(fg, kernel_size=5, stride=1, padding=2)
                ero = -F.max_pool2d(-fg, kernel_size=5, stride=1, padding=2)
                gt_edge = (dil - ero).clamp(0.0, 1.0)
                bce_e = F.binary_cross_entropy_with_logits(edge_up, gt_edge)
                ce_c = F.cross_entropy(coarse_up, gt_masks)
                return 0.25 * bce_e + 0.20 * ce_c

            return {"logits": logits, "aux_loss_fn": _aux_loss}
        return logits


class FullResDetailGate(nn.Module):
    """
    Lightweight 1/1 (512x512) Detail-Guided Boundary Refinement Module.
    Uses full-resolution shallow features (16ch) + upsampled 1/2 wavelet-clean decoder features (32ch)
    to resolve 2-4px far-field furrow tips and 6px ridge-furrow shoulder transitions without 4x bilinear blur.
    """
    def __init__(self, c_full: int = 16, c_half: int = 32, num_classes: int = 3):
        super().__init__()
        self.spatial_gate = nn.Sequential(
            ConvBNAct(c_full + c_half, c_full, k=3),
            nn.Conv2d(c_full, c_full, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            ConvBNAct(c_full + c_half, c_half, k=3),
            nn.Conv2d(c_half, num_classes, kernel_size=1),
        )

    def forward(self, f_full: torch.Tensor, d_half: torch.Tensor) -> torch.Tensor:
        d_up = F.interpolate(d_half, size=f_full.shape[-2:], mode="bilinear", align_corners=False)
        g = self.spatial_gate(torch.cat([f_full, d_up], dim=1))
        return self.head(torch.cat([f_full * (1.0 + g), d_up], dim=1))


class WPACHRNet(nn.Module):
    """
    Full-Resolution Wavelet-Perspective Axial-Corridor Network (WPAC-HRNet).
    """
    def __init__(
        self,
        num_classes: int = 3,
        dims=(48, 96, 160, 256),
        use_wavedown: bool = True,
        use_persp_pks: bool = True,
        use_wavelet_skip: bool = True,
        use_vhca: bool = True,
        pretrained_backbone: bool = False,
    ):
        super().__init__()
        self.pretrained_backbone = pretrained_backbone
        c_full = 16
        c0 = 32
        c1, c2, c3, c4 = dims

        # Lightweight full-res 512x512 detail stem (preserves 2px far-field furrow tips & sharp shoulder step)
        self.full_stem = nn.Sequential(
            ConvBNAct(3, c_full, k=3, s=1),
            ConvBNAct(c_full, c_full, k=3, s=1),
        )

        down_cls = SubbandWaveletDownsample if use_wavedown else (lambda ic, oc: ConvBNAct(ic, oc, k=3, s=2))
        blk_fn = (lambda d, sk: PerspectivePolyScopeBlock(d, strip_k=sk)) if use_persp_pks else (lambda d, sk: IsotropicResidualBlock(d))

        if pretrained_backbone:
            r18 = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
            self.stem_half = nn.Sequential(r18.conv1, r18.bn1, r18.relu)  # 1/2, 64c
            self.enc1 = nn.Sequential(r18.maxpool, r18.layer1)            # 1/4, 64c
            self.enc2 = r18.layer2                                        # 1/8, 128c
            self.enc3 = r18.layer3                                        # 1/16, 256c
            self.enc4 = r18.layer4                                        # 1/32, 512c
            c0, c1, c2, c3, c4 = 64, 64, 128, 256, 512
            self.p2_adapt = PerspectivePolyScopeBlock(c2, strip_k=11) if use_persp_pks else nn.Identity()
            self.p3_adapt = PerspectivePolyScopeBlock(c3, strip_k=9) if use_persp_pks else nn.Identity()
        else:
            self.down0 = down_cls(c_full, c0)  # 1/2
            self.stage0 = blk_fn(c0, 15)

            self.down1 = down_cls(c0, c1)      # 1/4
            self.stage1 = nn.Sequential(blk_fn(c1, 13), blk_fn(c1, 13))

            self.down2 = down_cls(c1, c2)      # 1/8
            self.stage2 = nn.Sequential(blk_fn(c2, 11), blk_fn(c2, 11))

            self.down3 = down_cls(c2, c3)      # 1/16
            self.stage3 = nn.Sequential(blk_fn(c3, 9), blk_fn(c3, 9))

            self.down4 = down_cls(c3, c4)      # 1/32
            self.stage4 = nn.Sequential(blk_fn(c4, 7), blk_fn(c4, 7))

        # M3: Wavelet Leaf-Clutter Disentangling on spatial skips (1/2, 1/4, 1/8)
        self.skip0 = WaveletLeafDisentangleSkip(c0) if use_wavelet_skip else nn.Identity()
        self.skip1 = WaveletLeafDisentangleSkip(c1) if use_wavelet_skip else nn.Identity()
        self.skip2 = WaveletLeafDisentangleSkip(c2) if use_wavelet_skip else nn.Identity()

        # M4: Perspective Axial Competition at 1/16 and 1/32
        if use_vhca:
            self.ctx3 = PerspectiveAxialCompetition(c3, num_heads=4)
            self.ctx4 = PerspectiveAxialCompetition(c4, num_heads=8)
        else:
            self.ctx3 = IsotropicResidualBlock(c3)
            self.ctx4 = IsotropicResidualBlock(c4)

        dec_c = 64
        self.up4_3 = ConvBNAct(c4 + c3, c3, k=3)
        self.up3_2 = ConvBNAct(c3 + c2, c2, k=3)
        self.up2_1 = ConvBNAct(c2 + c1, c1, k=3)
        self.mfs_feat = MultiScaleAdaptiveFeatureSelector([c1, c2, c3], mid_c=dec_c)
        self.up1_0 = ConvBNAct(dec_c + c0, c0, k=3)
        self.full_head = FullResDetailGate(c_full=c_full, c_half=c0, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_full = self.full_stem(x)  # 1/1 (512x512)
        if self.pretrained_backbone:
            s0 = self.stem_half(x)
            s1 = self.enc1(s0)
            s2 = self.p2_adapt(self.enc2(s1))
            s3 = self.p3_adapt(self.enc3(s2))
            s4 = self.enc4(s3)
        else:
            s0 = self.stage0(self.down0(f_full))  # 1/2
            s1 = self.stage1(self.down1(s0))      # 1/4
            s2 = self.stage2(self.down2(s1))      # 1/8
            s3 = self.stage3(self.down3(s2))      # 1/16
            s4 = self.stage4(self.down4(s3))      # 1/32

        s3 = self.ctx3(s3)
        s4 = self.ctx4(s4)

        k0 = self.skip0(s0)
        k1 = self.skip1(s1)
        k2 = self.skip2(s2)

        d3 = self.up4_3(torch.cat([F.interpolate(s4, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], dim=1))
        d2 = self.up3_2(torch.cat([F.interpolate(d3, size=k2.shape[-2:], mode="bilinear", align_corners=False), k2], dim=1))
        d1 = self.up2_1(torch.cat([F.interpolate(d2, size=k1.shape[-2:], mode="bilinear", align_corners=False), k1], dim=1))

        mfs_q = self.mfs_feat([d1, d2, d3])
        d0 = self.up1_0(torch.cat([F.interpolate(mfs_q, size=k0.shape[-2:], mode="bilinear", align_corners=False), k0], dim=1))
        return self.full_head(f_full, d0)


# =========================================================================
# Candidate D (Round-2 Autoresearch Synthesis):
# PAMS-Net — Perspective-Axial Morphological-Skeleton & Wavelet-Edge Network
# =========================================================================

class WaveletOrientedBoundaryStream(nn.Module):
    """
    Pillar 1 (WD-OSB): Wavelet-Disentangled Oriented Strip Boundary Stream.
    1. Exact 2D Haar DWT decomposes 1/2-scale features (256x256) to 1/4-scale (128x128) subbands [LL, LH, HL, HH].
    2. Suppresses diagonal overhanging scallion-leaf clutter (HH) using directional furrow-rut edge support (|LH|+|HL|).
    3. Applies anisotropic longitudinal/transverse StripGatingBlocks (1x15, 15x1) to extract continuous ridge-furrow boundaries.
    """
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.dwt = HaarDWT2D()
        self.lh_conv = nn.Sequential(
            nn.Conv2d(in_c, in_c, (7, 1), padding=(3, 0), groups=in_c, bias=False),
            nn.BatchNorm2d(in_c),
            nn.GELU(),
        )
        self.hl_conv = nn.Sequential(
            nn.Conv2d(in_c, in_c, (1, 7), padding=(0, 3), groups=in_c, bias=False),
            nn.BatchNorm2d(in_c),
            nn.GELU(),
        )
        self.hh_gate = nn.Sequential(nn.Conv2d(in_c, in_c, 1, bias=True), nn.Sigmoid())
        self.fuse = ConvBNAct(in_c * 4, out_c, k=1)
        self.strip1 = StripGatingBlock(out_c, k_strip=15)
        self.strip2 = StripGatingBlock(out_c, k_strip=15)

    def forward(self, x_half: torch.Tensor) -> torch.Tensor:
        ll, lh, hl, hh, _ = self.dwt(x_half)  # 1/4 scale
        lh_e = self.lh_conv(lh)
        hl_e = self.hl_conv(hl)
        hh_clean = hh * self.hh_gate(lh_e.abs() + hl_e.abs())
        feat = self.fuse(torch.cat([ll, lh_e, hl_e, hh_clean], dim=1))
        return self.strip2(self.strip1(feat))


class PerspectiveCoordModulatedBlock(nn.Module):
    """
    Lightweight Perspective-Calibrated Residual Block for Semantic Corridor Stream.
    Modulates multi-dilation features using physical camera perspective coordinates (x, y, |x|, ray_slope).
    """
    def __init__(self, dim: int):
        super().__init__()
        self.pre = ConvBNAct(dim, dim * 2, k=1)
        self.dw_local = ConvBNAct(dim, dim, k=3, g=dim)
        self.dw_dil = ConvBNAct(dim, dim, k=3, d=2, g=dim)
        mid = max(dim // 4, 16)
        self.coord_gate = nn.Sequential(
            nn.Conv2d(4, mid, 1, bias=True),
            nn.GELU(),
            nn.Conv2d(mid, dim * 2, 1, bias=True),
            nn.Sigmoid(),
        )
        self.post = ConvBNAct(dim * 2, dim, k=1, act=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2:]
        u1, u2 = torch.chunk(self.pre(x), 2, dim=1)
        f = torch.cat([self.dw_local(u1), self.dw_dil(u2)], dim=1)
        coords = make_perspective_coord_grid(H, W, x.device, x.dtype)
        g = self.coord_gate(coords)
        return self.act(x + self.post(f * (0.5 + g)))


class MultiScaleSkeletonDecoderRefiner(nn.Module):
    """
    Pillar 3 (FL-MSD): Multi-Scale Fenchel-Legendre Differentiable Morphological Skeleton Refiner.
    Computes smooth log-sum-exp morphological skeleton residuals at two neighborhood scales (3x3 and 5x5)
    to preserve thin 2-4px far-field wheel-furrow centerlines and sharp boundary topology.
    """
    def __init__(self, dim: int, num_classes: int = 3):
        super().__init__()
        self.alpha = 0.22
        self.fuse = nn.Sequential(
            ConvBNAct(dim + num_classes * 2, dim, k=3),
            ConvBNAct(dim, dim, k=3),
        )

    def _soft_open_residual(self, probs: torch.Tensor, k: int) -> torch.Tensor:
        pad = k // 2
        B, C, H, W = probs.shape
        p_unf = F.unfold(probs, kernel_size=k, padding=pad).view(B, C, k * k, H, W)
        eroded = -self.alpha * torch.logsumexp(-p_unf / self.alpha, dim=2)
        e_unf = F.unfold(eroded, kernel_size=k, padding=pad).view(B, C, k * k, H, W)
        opened = self.alpha * torch.logsumexp(e_unf / self.alpha, dim=2)
        return (probs - opened).clamp(0.0, 1.0)

    def forward(self, feat: torch.Tensor, coarse_logits: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            probs = F.softmax(coarse_logits.float(), dim=1)
            skel3 = self._soft_open_residual(probs, k=3)
            skel5 = self._soft_open_residual(probs, k=5)
        skel_cat = torch.cat([skel3, skel5], dim=1).to(feat.dtype)
        return feat + self.fuse(torch.cat([feat, skel_cat], dim=1))


class SymmetricWaveletFullResStem(nn.Module):
    """
    Lossless 512->256 Orthogonal Haar Wavelet Entry Stem.
    Extracts lightweight 16-ch full-resolution (512x512) fine contrast f_full, then applies exact 2D Haar DWT
    to preserve all 4 subbands (LL0, LH0, HL0, HH0) at 256x256 without strided Nyquist aliasing.
    """
    def __init__(self, c_full: int = 16, c_half: int = 32):
        super().__init__()
        self.full_conv = nn.Sequential(
            ConvBNAct(3, c_full, k=3, s=1),
            ConvBNAct(c_full, c_full, k=3, s=1),
        )
        self.dwt = HaarDWT2D()
        self.proj_half = ConvBNAct(c_full * 4, c_half, k=3, s=1)

    def forward(self, x: torch.Tensor):
        f_full = self.full_conv(x)                     # [B, 16, 512, 512]
        ll0, lh0, hl0, hh0, sz = self.dwt(f_full)      # each [B, 16, 256, 256]
        e0 = self.proj_half(torch.cat([ll0, lh0, hl0, hh0], dim=1))  # [B, c_half, 256, 256]
        return f_full, (ll0, lh0, hl0, hh0, sz), e0


class SymmetricWaveletFullResHead(nn.Module):
    """
    Exact 256->512 Inverse Haar Wavelet Boundary Reconstruction Head.
    Replaces blurry 2x bilinear logit interpolation with lossless HaarIDWT2D reconstruction:
    - Predicts semantic low-frequency subband LL0_hat from decoded u0 (256x256),
    - Gates high-frequency subbands (LH0, HL0) with semantic boundary confidence while suppressing
      diagonal overhanging leaf noise (HH0),
    - Inverts via HaarIDWT2D to 512x512 and fuses with f_full to resolve 1-2px far-field furrows & 6px shoulders.
    """
    def __init__(self, c_half: int = 32, c_full: int = 16, num_classes: int = 3, use_wavelet_rec: bool = True):
        super().__init__()
        self.use_wavelet_rec = use_wavelet_rec
        if use_wavelet_rec:
            self.idwt = HaarIDWT2D()
            self.ll_pred = ConvBNAct(c_half, c_full, k=3)
            self.hf_gate = nn.Sequential(ConvBNAct(c_half, c_full, k=1), nn.Conv2d(c_full, c_full, 1), nn.Sigmoid())
            self.hh_suppress = nn.Sequential(nn.Conv2d(c_full, c_full, 1), nn.Sigmoid())
        else:
            self.up_plain = ConvBNAct(c_half, c_full, k=3)

        self.refine_full = nn.Sequential(
            ConvBNAct(c_full * 2, 24, k=3),
            ConvBNAct(24, 24, k=3),
            nn.Conv2d(24, num_classes, kernel_size=1),
        )

    def forward(self, u0: torch.Tensor, f_full: torch.Tensor, subbands0):
        ll0, lh0, hl0, hh0, sz = subbands0
        if self.use_wavelet_rec:
            ll_hat = self.ll_pred(u0) + ll0
            g_hf = self.hf_gate(u0)
            lh_hat = lh0 * (0.5 + g_hf)
            hl_hat = hl0 * (0.5 + g_hf)
            hh_hat = hh0 * g_hf * self.hh_suppress(lh_hat.abs() + hl_hat.abs())
            rec_full = self.idwt(ll_hat, lh_hat, hl_hat, hh_hat, out_size=sz)
        else:
            rec_full = F.interpolate(self.up_plain(u0), size=sz, mode="bilinear", align_corners=False)

        return self.refine_full(torch.cat([rec_full, f_full], dim=1))


class PAMSNet(nn.Module):
    """
    Full-Resolution Symmetric Wavelet, Perspective-Axial & Morphological-Skeleton Network (PAMS-Net).
    Four-component ablation design:
      - use_wavelet_edge (C1): Symmetric Haar Wavelet DWT/IDWT Full-Res Reconstruction + Wavelet-Disentangled Oriented Boundary Stream
      - use_persp_axial  (C2): Perspective-Coordinate Modulation + Coordinate Axial Row-Column Competition
      - use_morph_skel   (C3): Differentiable Fenchel-Legendre Multi-Scale Morphological Skeleton Refiner
      - use_aux_sup      (C4): Explicit Multi-Class Boundary + Coarse Topological Supervision (0 inference cost)
    """
    def __init__(
        self,
        num_classes: int = 3,
        dims=(48, 96, 160, 256),
        use_sw_fr: bool = True,
        use_wavelet_edge: bool = True,
        use_persp_axial: bool = True,
        use_morph_skel: bool = True,
        use_aux_sup: bool = False,
        pretrained_backbone: bool = False,
    ):
        super().__init__()
        self.use_sw_fr = use_sw_fr
        self.use_wavelet_edge = use_wavelet_edge
        self.use_morph_skel = use_morph_skel
        self.use_aux_sup = use_aux_sup
        self.pretrained_backbone = pretrained_backbone

        c_full = 16
        c0 = 32
        c1, c2, c3, c4 = dims

        if pretrained_backbone:
            if use_sw_fr:
                self.wave_stem = SymmetricWaveletFullResStem(c_full=c_full, c_half=64)
            r18 = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
            self.r18_stem = nn.Sequential(r18.conv1, r18.bn1, r18.relu)  # 1/2, 64c
            c0, c1, c2, c3, c4 = 64, 64, 128, 256, 512
            self.s1 = nn.Sequential(r18.maxpool, r18.layer1)             # 1/4
            self.s2 = r18.layer2                                         # 1/8
            self.s3_base = r18.layer3                                    # 1/16
            self.s4_base = r18.layer4                                    # 1/32
            self.ctx3 = PerspectiveAxialCompetition(c3, 4) if use_persp_axial else IsotropicResidualBlock(c3)
            self.ctx4 = PerspectiveAxialCompetition(c4, 8) if use_persp_axial else IsotropicResidualBlock(c4)
        else:
            if use_sw_fr:
                self.wave_stem = SymmetricWaveletFullResStem(c_full=c_full, c_half=c0)
            else:
                self.plain_stem = nn.Sequential(ConvBNAct(3, c0, 3, 2), ConvBNAct(c0, c0, 3, 1))
            sem_blk = PerspectiveCoordModulatedBlock if use_persp_axial else IsotropicResidualBlock
            self.s1 = nn.Sequential(ConvBNAct(c0, c1, 3, 2), sem_blk(c1), sem_blk(c1))
            self.s2 = nn.Sequential(ConvBNAct(c1, c2, 3, 2), sem_blk(c2), sem_blk(c2))
            self.s3_base = nn.Sequential(ConvBNAct(c2, c3, 3, 2), sem_blk(c3))
            self.s4_base = nn.Sequential(ConvBNAct(c3, c4, 3, 2), sem_blk(c4))
            self.ctx3 = PerspectiveAxialCompetition(c3, 4) if use_persp_axial else IsotropicResidualBlock(c3)
            self.ctx4 = PerspectiveAxialCompetition(c4, 8) if use_persp_axial else IsotropicResidualBlock(c4)

        if use_wavelet_edge:
            self.edge_branch = WaveletOrientedBoundaryStream(c0, c1)
            self.edge_head = nn.Conv2d(c1, 1, kernel_size=1)
        else:
            self.edge_branch = nn.Sequential(ConvBNAct(c0, c1, 3, 2), IsotropicResidualBlock(c1))
            self.edge_head = nn.Conv2d(c1, 1, kernel_size=1)

        self.d3 = ConvBNAct(c4 + c3, c3, 3)
        self.d2 = ConvBNAct(c3 + c2, c2, 3)
        self.d1 = ConvBNAct(c2 + c1, c1, 3)

        self.coarse_head = nn.Conv2d(c1, num_classes, 1)
        self.skel_refiner = MultiScaleSkeletonDecoderRefiner(c1, num_classes=num_classes) if use_morph_skel else IsotropicResidualBlock(c1)
        self.up1_0 = ConvBNAct(c1 + c0, c0, 3)
        if use_sw_fr:
            self.wave_head = SymmetricWaveletFullResHead(c_half=c0, c_full=c_full, num_classes=num_classes, use_wavelet_rec=True)
        else:
            self.plain_head = nn.Sequential(ConvBNAct(c0, c0, 3), nn.Conv2d(c0, num_classes, 1))

    def forward(self, x: torch.Tensor):
        H, W = x.shape[-2:]
        if self.use_sw_fr:
            f_full, subbands0, e0_wave = self.wave_stem(x)
            e0 = (0.5 * e0_wave + 0.5 * self.r18_stem(x)) if self.pretrained_backbone else e0_wave
        else:
            f_full, subbands0 = None, None
            e0 = self.r18_stem(x) if self.pretrained_backbone else self.plain_stem(x)

        edge_feat = self.edge_branch(e0)  # 1/4
        edge_logits_q = self.edge_head(edge_feat)
        edge_att = torch.sigmoid(edge_logits_q) if self.use_wavelet_edge else 0.0

        f1 = self.s1(e0)
        if self.use_wavelet_edge:
            f1 = f1 * (1.0 + edge_att)
        f2 = self.s2(f1)
        if self.use_wavelet_edge:
            f2 = f2 * (1.0 + F.avg_pool2d(edge_att, 2))

        f3 = self.ctx3(self.s3_base(f2))
        f4 = self.ctx4(self.s4_base(f3))

        u3 = self.d3(torch.cat([F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False), f3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u3, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1 + edge_feat], dim=1))

        coarse_q = self.coarse_head(u1)
        u1_ref = self.skel_refiner(u1, coarse_q) if self.use_morph_skel else self.skel_refiner(u1)

        u0 = self.up1_0(torch.cat([F.interpolate(u1_ref, size=e0.shape[-2:], mode="bilinear", align_corners=False), e0], dim=1))
        if self.use_sw_fr:
            logits = self.wave_head(u0, f_full, subbands0)
        else:
            logits = F.interpolate(self.plain_head(u0), size=(H, W), mode="bilinear", align_corners=False)

        if self.training and self.use_aux_sup:
            edge_up = F.interpolate(edge_logits_q.float(), size=(H, W), mode="bilinear", align_corners=False)
            coarse_up = F.interpolate(coarse_q.float(), size=(H, W), mode="bilinear", align_corners=False)

            def _aux_loss(gt_masks: torch.Tensor):
                r_m = (gt_masks == 1).float().unsqueeze(1)
                f_m = (gt_masks == 2).float().unsqueeze(1)
                r_b = F.max_pool2d(r_m, 5, 1, 2) - (-F.max_pool2d(-r_m, 5, 1, 2))
                f_b = F.max_pool2d(f_m, 5, 1, 2) - (-F.max_pool2d(-f_m, 5, 1, 2))
                gt_edge = (r_b + f_b).clamp(0.0, 1.0)
                bce_e = F.binary_cross_entropy_with_logits(edge_up, gt_edge)
                ce_c = F.cross_entropy(coarse_up, gt_masks)
                return 0.25 * bce_e + 0.20 * ce_c

            return {"logits": logits, "aux_loss_fn": _aux_loss}
        return logits


@register_proposed("pams_net")
def _build_pams_full(num_classes=3, pretrained=False):
    return PAMSNet(
        num_classes=num_classes,
        use_wavelet_edge=True, use_persp_axial=True, use_morph_skel=True, use_aux_sup=True,
        pretrained_backbone=pretrained,
    )


@register_proposed("pams_net_noaux")
def _build_pams_noaux(num_classes=3, pretrained=False):
    return PAMSNet(
        num_classes=num_classes,
        use_wavelet_edge=True, use_persp_axial=True, use_morph_skel=True, use_aux_sup=False,
        pretrained_backbone=pretrained,
    )


# Equal-Budget Progressive & Leave-One-Out Ablation Variants for PAMS-Net
@register_proposed("pams_abl_base")
def _build_pams_abl_base(num_classes=3, pretrained=False):
    """Ablation 0: Plain Backbone (all 4 mechanisms off)."""
    return PAMSNet(num_classes=num_classes, use_wavelet_edge=False, use_persp_axial=False, use_morph_skel=False, use_aux_sup=False)


@register_proposed("pams_abl_c1")
def _build_pams_abl_c1(num_classes=3, pretrained=False):
    """Ablation +C1: + Wavelet-Disentangled Oriented Strip Boundary Stream."""
    return PAMSNet(num_classes=num_classes, use_wavelet_edge=True, use_persp_axial=False, use_morph_skel=False, use_aux_sup=False)


@register_proposed("pams_abl_c1_c2")
def _build_pams_abl_c1_c2(num_classes=3, pretrained=False):
    """Ablation +C1+C2: + Wavelet Oriented Boundary + Perspective-Coordinate Axial Competition."""
    return PAMSNet(num_classes=num_classes, use_wavelet_edge=True, use_persp_axial=True, use_morph_skel=False, use_aux_sup=False)


@register_proposed("pams_no_waveedge")
def _build_pams_no_c1(num_classes=3, pretrained=False):
    """Leave-One-Out: Full PAMS-Net w/o C1 Wavelet-Disentangled Oriented Boundary Stream."""
    return PAMSNet(num_classes=num_classes, use_wavelet_edge=False, use_persp_axial=True, use_morph_skel=True, use_aux_sup=True)


@register_proposed("pams_no_perspaxial")
def _build_pams_no_c2(num_classes=3, pretrained=False):
    """Leave-One-Out: Full PAMS-Net w/o C2 Perspective-Coordinate Axial Competition."""
    return PAMSNet(num_classes=num_classes, use_wavelet_edge=True, use_persp_axial=False, use_morph_skel=True, use_aux_sup=True)


@register_proposed("pams_no_morphskel")
def _build_pams_no_c3(num_classes=3, pretrained=False):
    """Leave-One-Out: Full PAMS-Net w/o C3 Fenchel-Legendre Morphological Skeleton Refiner."""
    return PAMSNet(num_classes=num_classes, use_wavelet_edge=True, use_persp_axial=True, use_morph_skel=False, use_aux_sup=True)


# Pure-Loss (Zero AuxLoss, 100% Identical CEDiceLoss) Clean Ablation Variants for PAMS-Net
@register_proposed("pams_pure_plain_strided")
def _build_pams_pure_plain(num_classes=3, pretrained=False):
    """True Base Backbone: Strided 1/2 Stem + Isotropic 3x3 Blocks + Bilinear 2x Head (All 4 modules OFF)."""
    return PAMSNet(
        num_classes=num_classes,
        use_sw_fr=False, use_wavelet_edge=False, use_persp_axial=False, use_morph_skel=False, use_aux_sup=False,
        pretrained_backbone=pretrained,
    )


@register_proposed("pams_pure_no_swfr")
def _build_pams_pure_no_swfr(num_classes=3, pretrained=False):
    """Leave-One-Out: Pure PAMS-Net w/o M1 Symmetric Wavelet Full-Res Stem/Head."""
    return PAMSNet(
        num_classes=num_classes,
        use_sw_fr=False, use_wavelet_edge=True, use_persp_axial=True, use_morph_skel=True, use_aux_sup=False,
        pretrained_backbone=pretrained,
    )


@register_proposed("pams_pure_no_wdosb")
def _build_pams_pure_no_wdosb(num_classes=3, pretrained=False):
    """Leave-One-Out: Pure PAMS-Net w/o M2 Wavelet-Disentangled Oriented Boundary Stream."""
    return PAMSNet(
        num_classes=num_classes,
        use_sw_fr=True, use_wavelet_edge=False, use_persp_axial=True, use_morph_skel=True, use_aux_sup=False,
        pretrained_backbone=pretrained,
    )


@register_proposed("pams_pure_no_pcace")
def _build_pams_pure_no_pcace(num_classes=3, pretrained=False):
    """Leave-One-Out: Pure PAMS-Net w/o M3 Perspective-Coordinate Axial Competition."""
    return PAMSNet(
        num_classes=num_classes,
        use_sw_fr=True, use_wavelet_edge=True, use_persp_axial=False, use_morph_skel=True, use_aux_sup=False,
        pretrained_backbone=pretrained,
    )


# =========================================================================
# Register Candidates & Complete Equal-Budget Ablation Variants
# =========================================================================

@register_proposed("wpac_net")
def _build_wpac_full(num_classes=3, pretrained=False):
    return WPACNet(
        num_classes=num_classes,
        use_wavedown=True, use_persp_pks=True, use_wavelet_skip=True, use_vhca=True,
        pretrained_backbone=pretrained,
    )


@register_proposed("wpac_hr_net")
def _build_wpac_hr_full(num_classes=3, pretrained=False):
    return WPACHRNet(
        num_classes=num_classes,
        use_wavedown=True, use_persp_pks=True, use_wavelet_skip=True, use_vhca=True,
        pretrained_backbone=pretrained,
    )


@register_proposed("wpac_hr_abl_base")
def _build_wpac_hr_abl_base(num_classes=3, pretrained=False):
    return WPACHRNet(num_classes=num_classes, use_wavedown=False, use_persp_pks=False, use_wavelet_skip=False, use_vhca=False)


@register_proposed("wpac_hr_abl_m1")
def _build_wpac_hr_abl_m1(num_classes=3, pretrained=False):
    return WPACHRNet(num_classes=num_classes, use_wavedown=True, use_persp_pks=False, use_wavelet_skip=False, use_vhca=False)


@register_proposed("wpac_hr_abl_m1_m2")
def _build_wpac_hr_abl_m1_m2(num_classes=3, pretrained=False):
    return WPACHRNet(num_classes=num_classes, use_wavedown=True, use_persp_pks=True, use_wavelet_skip=False, use_vhca=False)


@register_proposed("wpac_hr_abl_m1_m2_m3")
def _build_wpac_hr_abl_m1_m2_m3(num_classes=3, pretrained=False):
    return WPACHRNet(num_classes=num_classes, use_wavedown=True, use_persp_pks=True, use_wavelet_skip=True, use_vhca=False)


@register_proposed("wpac_hr_no_wavedown")
def _build_wpac_hr_no_m1(num_classes=3, pretrained=False):
    return WPACHRNet(num_classes=num_classes, use_wavedown=False, use_persp_pks=True, use_wavelet_skip=True, use_vhca=True)


@register_proposed("wpac_hr_no_persppks")
def _build_wpac_hr_no_m2(num_classes=3, pretrained=False):
    return WPACHRNet(num_classes=num_classes, use_wavedown=True, use_persp_pks=False, use_wavelet_skip=True, use_vhca=True)


@register_proposed("wpac_hr_no_waveskip")
def _build_wpac_hr_no_m3(num_classes=3, pretrained=False):
    return WPACHRNet(num_classes=num_classes, use_wavedown=True, use_persp_pks=True, use_wavelet_skip=False, use_vhca=True)


@register_proposed("freqcirc_net")
def _build_freqcirc(num_classes=3, pretrained=False):
    if pretrained:
        raise ValueError("freqcirc_net is scratch-only candidate")
    return FreqCircNet(num_classes=num_classes)


@register_proposed("dualedge_skelnet")
def _build_dualedge_skel(num_classes=3, pretrained=False):
    if pretrained:
        raise ValueError("dualedge_skelnet is scratch-only candidate")
    return DualEdgeSkelNet(num_classes=num_classes)


# Progressive & Leave-One-Out Equal-Budget Ablation Variants for WPAC-Net
@register_proposed("wpac_abl_base")
def _build_wpac_abl_base(num_classes=3, pretrained=False):
    """Ablation 0 (Plain Backbone): All 4 innovations disabled (Isotropic 3x3 blocks + Conv stride-2 + Plain Skips)."""
    return WPACNet(num_classes=num_classes, use_wavedown=False, use_persp_pks=False, use_wavelet_skip=False, use_vhca=False)


@register_proposed("wpac_abl_m1")
def _build_wpac_abl_m1(num_classes=3, pretrained=False):
    """Ablation +M1 only: + SubbandWaveletDownsample."""
    return WPACNet(num_classes=num_classes, use_wavedown=True, use_persp_pks=False, use_wavelet_skip=False, use_vhca=False)


@register_proposed("wpac_abl_m1_m2")
def _build_wpac_abl_m1_m2(num_classes=3, pretrained=False):
    """Ablation +M1+M2: + SubbandWaveletDownsample + PerspectivePolyScopeBlock."""
    return WPACNet(num_classes=num_classes, use_wavedown=True, use_persp_pks=True, use_wavelet_skip=False, use_vhca=False)


@register_proposed("wpac_abl_m1_m2_m3")
def _build_wpac_abl_m1_m2_m3(num_classes=3, pretrained=False):
    """Ablation +M1+M2+M3 (i.e. w/o M4 PerspectiveAxialCompetition)."""
    return WPACNet(num_classes=num_classes, use_wavedown=True, use_persp_pks=True, use_wavelet_skip=True, use_vhca=False)


@register_proposed("wpac_abl_no_wavedown")
def _build_wpac_no_m1(num_classes=3, pretrained=False):
    """Leave-One-Out: Full WPAC-Net w/o M1 SubbandWaveletDownsample."""
    return WPACNet(num_classes=num_classes, use_wavedown=False, use_persp_pks=True, use_wavelet_skip=True, use_vhca=True)


@register_proposed("wpac_abl_no_persppks")
def _build_wpac_no_m2(num_classes=3, pretrained=False):
    """Leave-One-Out: Full WPAC-Net w/o M2 PerspectivePolyScopeBlock."""
    return WPACNet(num_classes=num_classes, use_wavedown=True, use_persp_pks=False, use_wavelet_skip=True, use_vhca=True)


@register_proposed("wpac_abl_no_waveskip")
def _build_wpac_no_m3(num_classes=3, pretrained=False):
    """Leave-One-Out: Full WPAC-Net w/o M3 WaveletLeafDisentangleSkip."""
    return WPACNet(num_classes=num_classes, use_wavedown=True, use_persp_pks=True, use_wavelet_skip=False, use_vhca=True)
