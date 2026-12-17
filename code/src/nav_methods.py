# -*- coding: utf-8 -*-
"""
Comprehensive Navigation-Line Extraction Benchmark & PC-HVR Estimator
(Projective-Pencil Consensus & Hampel-Gated Co-Bending Variational Ribbon)
for Autonomous Green Onion Harvester Guidance (Target Ridge + Left/Right Wheel Furrows).

Implements:
  Traditional & Recent Literature Baselines (2024-2026):
    1. `moving_median`       : Row-wise Centroid + Sliding-Window Median Interpolation
    2. `ols_line`            : Ordinary Least Squares (OLS) Linear Regression
    3. `hough_line`          : Multi-Region Hough Transform Line Extraction
    4. `theil_sen`           : Non-Parametric Theil-Sen Median-Slope Robust Line
    5. `ransac_ls`           : Standard RANSAC Outlier Rejection + Least-Squares Refit (CEA 2024-2026 standard)
    6. `mad_ransac_ls`       : MAD-Adaptive Dynamic-Threshold RANSAC + LS (农业工程学报 2026)
    7. `cubic_bspline`       : Regularized Cubic Polynomial / B-Spline Curve Fitting (Biosystems Eng. curved-row baseline)

  Autoresearch Geometric Candidates (Stepping Stones & Discarded Hypotheses):
    8. `cand_n1_vp_pencil`   : Candidate N1 — Rigid 4-DoF Shared Vanishing-Point Projective Pencil (zero curvature)
    9. `cand_n2_ind_var`     : Candidate N2 — Uncoupled Variational Smoothing Splines (curvature w/o projective prior)
   10. `cand_n3_zero_pcvr`   : Candidate N3 — Zero-Order Width-Penalty Ribbon (distorts natural curved track gauge)
   11. `pc_hvr`              : Proposed PC-HVR — Projective-Pencil Consensus & Hampel-Gated Co-Bending Variational Ribbon

  Equal-Condition Leave-One-Out Ablations of PC-HVR:
    - `pc_hvr_no_corridor`   : w/o Viterbi Projective Corridor Isolation (uses naive half-plane scanline centroids)
    - `pc_hvr_no_vp_pencil`  : w/o 4-DoF Shared Vanishing-Point Pencil Prior (independent lines, no gauge recovery)
    - `pc_hvr_no_hampel`     : w/o Hampel-Tukey Redescending Gate (standard L2 weights on observed scanlines)
    - `pc_hvr_no_cobend`     : w/o First-Order Co-Bending Coupling (lambda_co = 0, uncoupled track residuals)
    - `pc_hvr_rigid_pencil`  : w/o Variational Curvature Residual r_k(y) (rigid straight projective pencil)
"""

import math
import time
from typing import Dict, Tuple, Optional

import cv2
import numpy as np


Y_MIN = 80
Y_MAX = 488  # 408 scanlines covering [0.156H, 0.953H]


def extract_gt_reference_scanlines(gt_cls: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
    """
    Model-agnostic Ground-Truth Scanline Geometry from clean 3-class GT mask (0=bg, 1=ridge, 2=furrow).
    Evaluates strictly on valid unclipped scanlines so neither straight lines nor curves receive bias.
    """
    H, W = gt_cls.shape
    ys_all = np.arange(Y_MIN, Y_MAX, dtype=np.float64)
    M = len(ys_all)

    xl = np.full(M, np.nan, dtype=np.float64)
    xc = np.full(M, np.nan, dtype=np.float64)
    xr = np.full(M, np.nan, dtype=np.float64)
    unclipped_l = np.zeros(M, dtype=bool)
    unclipped_r = np.zeros(M, dtype=bool)

    for i, y in enumerate(range(Y_MIN, Y_MAX)):
        rx = np.flatnonzero(gt_cls[y] == 1)
        fx = np.flatnonzero(gt_cls[y] == 2)
        if len(rx) >= 2:
            rc = float(rx.mean())
            xc[i] = rc
            fl = fx[fx < rc]
            fr = fx[fx > rc]
            if len(fl) >= 2:
                xl[i] = float(fl.mean())
                unclipped_l[i] = (fl[0] > 1)
            if len(fr) >= 2:
                xr[i] = float(fr.mean())
                unclipped_r[i] = (fr[-1] < W - 2)

    valid_both = (~np.isnan(xc)) & (~np.isnan(xl)) & (~np.isnan(xr)) & unclipped_l & unclipped_r
    if int(valid_both.sum()) < 25:
        valid_both = (~np.isnan(xc)) & (~np.isnan(xl)) & (~np.isnan(xr))
    if int(valid_both.sum()) < 15:
        return None

    x_nav = 0.5 * (xc + 0.5 * (xl + xr))

    # True heading angle & lateral reference in look-ahead steering control zone y in [260, 440]
    ctrl_mask = valid_both & (ys_all >= 260) & (ys_all <= 440)
    if int(ctrl_mask.sum()) >= 10:
        slope_gt, _ = np.polyfit(ys_all[ctrl_mask], x_nav[ctrl_mask], 1)
        ctrl_x_gt = float(np.mean(x_nav[ctrl_mask]))
    else:
        slope_gt, _ = np.polyfit(ys_all[valid_both], x_nav[valid_both], 1)
        ctrl_x_gt = float(np.mean(x_nav[valid_both]))
    heading_gt_deg = math.degrees(math.atan(slope_gt))

    return {
        "ys": ys_all,
        "xl": xl,
        "xc": xc,
        "xr": xr,
        "x_nav": x_nav,
        "valid_both": valid_both,
        "valid_l": (~np.isnan(xl)) & unclipped_l,
        "valid_r": (~np.isnan(xr)) & unclipped_r,
        "valid_c": ~np.isnan(xc),
        "ctrl_x_gt": ctrl_x_gt,
        "heading_gt_deg": heading_gt_deg,
    }


# =========================================================================
# Scanline Feature Extraction & Basis Caching Helpers
# =========================================================================

def _filter_small_blobs(bin_mask: np.ndarray, min_area: int = 35) -> np.ndarray:
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    if n_lbl <= 1:
        return bin_mask
    keep = np.zeros(n_lbl, dtype=np.uint8)
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= min_area).astype(np.uint8)
    return keep[labels]


def extract_naive_scanline_centroids(pred_mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Standard row-centroid point extraction used by traditional segmentation->fitting pipelines."""
    H, W = pred_mask.shape
    ys = np.arange(Y_MIN, Y_MAX, dtype=np.float64)
    M = len(ys)
    x_grid = np.arange(W, dtype=np.float64)[None, :]

    r_roi = _filter_small_blobs((pred_mask == 1).astype(np.uint8), 35)[Y_MIN:Y_MAX].astype(np.float64)
    f_roi = _filter_small_blobs((pred_mask == 2).astype(np.uint8), 25)[Y_MIN:Y_MAX].astype(np.float64)

    rc_cnt = r_roi.sum(axis=1)
    rc_val = rc_cnt >= 2.0
    xc = np.where(rc_val, (r_roi * x_grid).sum(axis=1) / np.maximum(rc_cnt, 1.0), np.nan)

    if int(rc_val.sum()) >= 6:
        s0, b0 = np.polyfit(ys[rc_val], xc[rc_val], 1)
        ref_c = np.where(rc_val, xc, s0 * ys + b0)[:, None]
    else:
        ref_c = np.full((M, 1), 0.5 * W, dtype=np.float64)

    fl_mask = f_roi * (x_grid < ref_c)
    fr_mask = f_roi * (x_grid > ref_c)
    fl_cnt = fl_mask.sum(axis=1)
    fr_cnt = fr_mask.sum(axis=1)

    xl = np.where(fl_cnt >= 2.0, (fl_mask * x_grid).sum(axis=1) / np.maximum(fl_cnt, 1.0), np.nan)
    xr = np.where(fr_cnt >= 2.0, (fr_mask * x_grid).sum(axis=1) / np.maximum(fr_cnt, 1.0), np.nan)

    return {"ys": ys, "xl": xl, "xc": xc, "xr": xr}


def _find_runs_1d(arr_u8: np.ndarray):
    """Fast run-length finder returning list of (x_start, x_end_inclusive, length, mean_x)."""
    padded = np.empty(len(arr_u8) + 2, dtype=np.uint8)
    padded[0] = 0
    padded[-1] = 0
    padded[1:-1] = arr_u8
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1) - 1
    runs = []
    for s, e in zip(starts, ends):
        ln = int(e - s + 1)
        if ln >= 2:
            runs.append((int(s), int(e), ln, 0.5 * (s + e)))
    return runs


_BASIS_CACHE = {}


def _get_cached_basis(M: int, y0: float, y1: float, n_knots: int = 72):
    """
    Pre-caches piecewise-linear hat spline basis B [M, K] plus D1^T D1, D2^T D2, and zero block Z.
    """
    key = (M, y0, y1, n_knots)
    if key not in _BASIS_CACHE:
        ys_all = np.linspace(y0, y1, M)
        knots = np.linspace(y0, y1, n_knots)
        hk = knots[1] - knots[0]
        B = np.maximum(0.0, 1.0 - np.abs(ys_all[:, None] - knots[None, :]) / hk)

        D1 = np.zeros((n_knots - 1, n_knots), dtype=np.float64)
        D1[np.arange(n_knots - 1), np.arange(n_knots - 1)] = -1.0
        D1[np.arange(n_knots - 1), np.arange(1, n_knots)] = 1.0

        D2 = np.zeros((n_knots - 2, n_knots), dtype=np.float64)
        D2[np.arange(n_knots - 2), np.arange(n_knots - 2)] = 1.0
        D2[np.arange(n_knots - 2), np.arange(1, n_knots - 1)] = -2.0
        D2[np.arange(n_knots - 2), np.arange(2, n_knots)] = 1.0

        _BASIS_CACHE[key] = (
            B,
            D1.T @ D1,
            D2.T @ D2,
            np.eye(n_knots, dtype=np.float64),
            np.zeros((n_knots, n_knots), dtype=np.float64),
            knots,
        )
    return _BASIS_CACHE[key]


# =========================================================================
# Traditional & Recent Literature Fitting Baselines (2024-2026)
# =========================================================================

def _irls_huber_1d(ys: np.ndarray, xs: np.ndarray, delta: float = 4.0, iters: int = 8) -> Tuple[float, float]:
    if len(ys) < 2:
        return 0.0, (float(xs[0]) if len(xs) == 1 else 256.0)
    ym = float(ys.mean())
    yc = ys - ym
    w = np.ones_like(ys, dtype=np.float64)
    slope, inter_c = 0.0, float(np.median(xs))
    for _ in range(iters):
        W_s = w.sum() + 1e-9
        y_bar = float((w * yc).sum() / W_s)
        x_bar = float((w * xs).sum() / W_s)
        yd = yc - y_bar
        den = float((w * yd * yd).sum())
        slope = float((w * yd * (xs - x_bar)).sum() / den) if den > 1e-6 else 0.0
        inter_c = x_bar - slope * y_bar
        res = np.abs(xs - (slope * yc + inter_c))
        w = np.where(res <= delta, 1.0, delta / (res + 1e-9))
    return slope, inter_c - slope * ym


def _fit_single_track_ols(ys_all: np.ndarray, x_obs: np.ndarray, default_x: float) -> np.ndarray:
    ok = ~np.isnan(x_obs)
    if int(ok.sum()) < 2:
        return np.full_like(ys_all, default_x)
    s, b = np.polyfit(ys_all[ok], x_obs[ok], 1)
    return s * ys_all + b


def _fit_single_track_median_interp(ys_all: np.ndarray, x_obs: np.ndarray, default_x: float, win: int = 15) -> np.ndarray:
    ok = ~np.isnan(x_obs)
    if int(ok.sum()) < 2:
        return np.full_like(ys_all, default_x)
    interp = np.interp(ys_all, ys_all[ok], x_obs[ok])
    pad = win // 2
    padded = np.pad(interp, (pad, pad), mode="edge")
    strides = np.lib.stride_tricks.sliding_window_view(padded, win)
    return np.median(strides, axis=-1)


def _fit_single_track_hough(ys_all: np.ndarray, x_obs: np.ndarray, default_x: float, H: int = 512, W: int = 512) -> np.ndarray:
    ok = ~np.isnan(x_obs)
    if int(ok.sum()) < 8:
        return _fit_single_track_ols(ys_all, x_obs, default_x)
    canvas = np.zeros((H, W), dtype=np.uint8)
    yk = ys_all[ok].astype(int)
    xk = np.clip(np.round(x_obs[ok]).astype(int), 0, W - 1)
    canvas[yk, xk] = 255
    canvas = cv2.dilate(canvas, np.ones((3, 3), np.uint8))
    lines = cv2.HoughLines(canvas, rho=1.0, theta=np.pi / 360.0, threshold=max(10, int(ok.sum()) // 6))
    if lines is not None:
        for l_arr in lines[:10]:
            rho, theta = float(l_arr[0][0]), float(l_arr[0][1])
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            if abs(cos_t) > 0.65:
                return (rho - ys_all * sin_t) / cos_t
    return _fit_single_track_ols(ys_all, x_obs, default_x)


def _fit_single_track_theilsen(ys_all: np.ndarray, x_obs: np.ndarray, default_x: float, *, seed: int) -> np.ndarray:
    ok = ~np.isnan(x_obs)
    n = int(ok.sum())
    if n < 4:
        return _fit_single_track_ols(ys_all, x_obs, default_x)
    yv, xv = ys_all[ok], x_obs[ok]
    rng = np.random.RandomState(seed)
    idx1 = rng.randint(0, n, size=400)
    idx2 = rng.randint(0, n, size=400)
    valid_p = np.abs(yv[idx2] - yv[idx1]) >= 15.0
    if not valid_p.any():
        return _fit_single_track_ols(ys_all, x_obs, default_x)
    slopes = (xv[idx2[valid_p]] - xv[idx1[valid_p]]) / (yv[idx2[valid_p]] - yv[idx1[valid_p]])
    s_med = float(np.median(slopes))
    b_med = float(np.median(xv - s_med * yv))
    return s_med * ys_all + b_med


def _fit_single_track_ransac(
    ys_all: np.ndarray, x_obs: np.ndarray, default_x: float, mad_adaptive: bool = False, *, seed: int
) -> np.ndarray:
    ok = ~np.isnan(x_obs)
    n = int(ok.sum())
    if n < 6:
        return _fit_single_track_ols(ys_all, x_obs, default_x)
    yv, xv = ys_all[ok], x_obs[ok]

    if mad_adaptive:
        # Transactions of the CSAE (农业工程学报 2026): Dynamic threshold via Median Absolute Deviation (MAD)
        s_init, b_init = _irls_huber_1d(yv, xv, delta=6.0, iters=3)
        res0 = np.abs(xv - (s_init * yv + b_init))
        mad = float(np.median(np.abs(res0 - np.median(res0)))) * 1.4826
        thresh = float(np.clip(2.5 * mad, 2.0, 10.0))
    else:
        thresh = 4.0

    rng = np.random.RandomState(seed)
    i1 = rng.randint(0, n, size=120)
    i2 = rng.randint(0, n, size=120)
    keep = np.abs(yv[i2] - yv[i1]) >= 20.0
    i1, i2 = i1[keep], i2[keep]
    if len(i1) == 0:
        return _fit_single_track_ols(ys_all, x_obs, default_x)

    slopes = (xv[i2] - xv[i1]) / (yv[i2] - yv[i1])
    inters = xv[i1] - slopes * yv[i1]
    preds = slopes[:, None] * yv[None, :] + inters[:, None]
    abs_err = np.abs(preds - xv[None, :])
    inliers = abs_err <= thresh
    scores = inliers.sum(axis=1) - 0.01 * np.minimum(abs_err, thresh).mean(axis=1)
    best_idx = int(np.argmax(scores))
    inl_mask = inliers[best_idx]
    if int(inl_mask.sum()) >= 4:
        s_refit, b_refit = np.polyfit(yv[inl_mask], xv[inl_mask], 1)
        return s_refit * ys_all + b_refit
    return slopes[best_idx] * ys_all + inters[best_idx]


def _fit_single_track_cubic_bspline(ys_all: np.ndarray, x_obs: np.ndarray, default_x: float) -> np.ndarray:
    """Regularized cubic polynomial fit for one track."""
    ok = ~np.isnan(x_obs)
    if int(ok.sum()) < 12:
        return _fit_single_track_ols(ys_all, x_obs, default_x)
    yn = (ys_all - 284.0) / 204.0
    V = np.vstack([yn ** 3, yn ** 2, yn, np.ones_like(yn)]).T
    Vk = V[ok]
    reg = np.diag([0.05, 0.02, 0.0, 0.0])
    coef = np.linalg.solve(Vk.T @ Vk + reg, Vk.T @ x_obs[ok])
    return V @ coef


# =========================================================================
# Proposed Method: PC-HVR & Autoresearch Stepping-Stone Candidates
# =========================================================================

def fit_projective_pencil_ransac(
    ys: np.ndarray,
    xl: np.ndarray,
    xc: np.ndarray,
    xr: np.ndarray,
    use_shared_vp: bool = True,
    *, seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stage 1 of PC-HVR: 4-DoF Shared Vanishing-Point Projective Pencil RANSAC Consensus.
    Models the 3 parallel agronomic tracks under pinhole perspective concurrency:
        bar_x_k(y) = x_v + s_k * (y - y_v),   k in {L, C, R}
    Provides 50% breakdown-point immunity against neighbor-row blobs AND analytically reconstructs
    any severely occluded outer furrow via symmetric perspective gauge mirroring when one rail is missing.
    """
    rng = np.random.RandomState(seed)
    ok_l = ~np.isnan(xl)
    ok_c = ~np.isnan(xc)
    ok_r = ~np.isnan(xr)

    def _ransac_ray(yv: np.ndarray, xv: np.ndarray, default_s: float, default_b: float) -> Tuple[float, float]:
        n = len(yv)
        if n < 6:
            return default_s, (float(np.median(xv)) if n > 0 else default_b)
        i1 = rng.randint(0, n, size=180)
        i2 = rng.randint(0, n, size=180)
        keep = np.abs(yv[i2] - yv[i1]) >= 25.0
        i1, i2 = i1[keep], i2[keep]
        if len(i1) == 0:
            s, b = np.polyfit(yv, xv, 1)
            return float(s), float(b)
        sl = (xv[i2] - xv[i1]) / (yv[i2] - yv[i1])
        bi = xv[i1] - sl * yv[i1]
        err = np.abs(sl[:, None] * yv[None, :] + bi[:, None] - xv[None, :])
        inl = err <= 4.2
        sc = inl.sum(axis=1) - 0.02 * np.minimum(err, 4.2).mean(axis=1)
        best = int(np.argmax(sc))
        m = inl[best]
        if int(m.sum()) >= 5:
            s, b = np.polyfit(yv[m], xv[m], 1)
            return float(s), float(b)
        return float(sl[best]), float(bi[best])

    sl, bl = _ransac_ray(ys[ok_l], xl[ok_l], -0.15, 190.0)
    sc, bc = _ransac_ray(ys[ok_c], xc[ok_c], 0.0, 256.0)
    sr, br = _ransac_ray(ys[ok_r], xr[ok_r], 0.15, 322.0)

    if not use_shared_vp:
        return sl * ys + bl, sc * ys + bc, sr * ys + br

    inl_l = ok_l & (np.abs(xl - (sl * ys + bl)) <= 5.0)
    inl_c = ok_c & (np.abs(xc - (sc * ys + bc)) <= 5.0)
    inl_r = ok_r & (np.abs(xr - (sr * ys + br)) <= 5.0)

    nl, nc, nr = int(inl_l.sum()), int(inl_c.sum()), int(inl_r.sum())

    # Joint 4-DoF Shared Vanishing-Point Pencil Refit [x_v, s_L, s_C, s_R] when outer baseline is observed
    if (sr - sl) > 0.05 and nl >= 10 and nr >= 10:
        yv = float(np.clip(-(br - bl) / (sr - sl), -800.0, Y_MIN - 15.0))
        rows_A, rhs_b = [], []
        for inl_m, x_arr, col_i in ((inl_l, xl, 1), (inl_c, xc, 2), (inl_r, xr, 3)):
            cnt = int(inl_m.sum())
            if cnt > 0:
                A = np.zeros((cnt, 4), dtype=np.float64)
                A[:, 0] = 1.0
                A[:, col_i] = ys[inl_m] - yv
                rows_A.append(A)
                rhs_b.append(x_arr[inl_m])
        if rows_A:
            params, _, _, _ = np.linalg.lstsq(np.vstack(rows_A), np.concatenate(rhs_b), rcond=None)
            xv, s_l, s_c, s_r = params
            if s_l < s_c < s_r:
                dy = ys - yv
                return xv + s_l * dy, xv + s_c * dy, xv + s_r * dy

    # Symmetric perspective gauge recovery when one entire wheel furrow is missing/occluded!
    if nc >= 10 and nr >= 10 and nl < 10:
        d_rc = (sr * ys + br) - (sc * ys + bc)
        return (sc * ys + bc) - d_rc, sc * ys + bc, sr * ys + br
    if nc >= 10 and nl >= 10 and nr < 10:
        d_lc = (sc * ys + bc) - (sl * ys + bl)
        return sl * ys + bl, sc * ys + bc, (sc * ys + bc) + d_lc

    return sl * ys + bl, sc * ys + bc, sr * ys + br


def extract_corridor_scanlines_pc_hvr(
    pred_mask: np.ndarray,
    use_corridor: bool = True,
    *, seed: int,
) -> Dict[str, np.ndarray]:
    """
    Corridor-Gated Scanline Observation Extractor for PC-HVR:
      - Isolates the true central target ridge across scanlines via Hybrid CC + Viterbi DP Spine Tracking
        (exact zero-distortion row centroids on clean single-ridge masks; Viterbi DP run tracking whenever
        off-axis neighbor-row blobs or 1-row bridges appear).
      - Gates Left & Right wheel-furrow pixels strictly within the projective ridge-width corridor envelope
        around the target ridge spine, preventing adjacent crop rows from corrupting outer track centroids.
    """
    if not use_corridor:
        return extract_naive_scanline_centroids(pred_mask)

    H, W = pred_mask.shape
    ys = np.arange(Y_MIN, Y_MAX, dtype=np.float64)
    M = len(ys)
    x_grid = np.arange(W, dtype=np.float64)[None, :]

    r_clean = _filter_small_blobs((pred_mask == 1).astype(np.uint8), 35)
    f_clean = _filter_small_blobs((pred_mask == 2).astype(np.uint8), 25)
    r_roi = r_clean[Y_MIN:Y_MAX]
    f_roi = f_clean[Y_MIN:Y_MAX]

    # Heal tiny <=6px intra-ridge leaf notches horizontally without bridging >=60px distant neighbor ridges
    k_notch = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1))
    r_bridged = cv2.morphologyEx(r_roi, cv2.MORPH_CLOSE, k_notch)

    # Check if genuine off-axis parallel ridge clutter exists (>25px separated multi-runs)
    n_cc_r, lbl_r, stats_r, cents_r = cv2.connectedComponentsWithStats(r_bridged, connectivity=8)
    row_runs_raw = [_find_runs_1d(r_bridged[i]) for i in range(M)]
    multi_run_rows = sum(1 for rs in row_runs_raw if len(rs) >= 2)

    if multi_run_rows == 0 and n_cc_r <= 2:
        # Strictly single-corridor mask -> exact vectorized row centroid on unblurred r_roi
        rc_cnt = r_roi.sum(axis=1)
        rc_ok = rc_cnt >= 2
        xc = np.where(rc_ok, (r_roi * x_grid).sum(axis=1) / np.maximum(rc_cnt, 1), np.nan)
        r_w = np.where(rc_ok, rc_cnt.astype(np.float64), np.nan)
    else:
        # Multi-row clutter or neighbor-ridge islands -> Viterbi DP Spine Tracking across scanlines!
        v_rows = [i for i, rs in enumerate(row_runs_raw) if rs]
        xc = np.full(M, np.nan, dtype=np.float64)
        r_w = np.full(M, np.nan, dtype=np.float64)
        if len(v_rows) >= 5:
            rev = v_rows[::-1]
            dp_s = [[r[2] - 0.35 * abs(r[3] - 0.5 * W) for r in row_runs_raw[rev[0]]]]
            dp_b = [[-1] * len(row_runs_raw[rev[0]])]
            for st in range(1, len(rev)):
                ci, pi = rev[st], rev[st - 1]
                dy = max(1, abs(ci - pi))
                cs, cb = [], []
                for cr in row_runs_raw[ci]:
                    un = cr[2] - 0.12 * abs(cr[3] - 0.5 * W)
                    bv, bk = -1e18, 0
                    for kp, pr in enumerate(row_runs_raw[pi]):
                        w_jump = 0.5 * max(0.0, cr[2] - pr[2] - 10.0 * dy)
                        sc = dp_s[-1][kp] + un - 2.4 * abs(cr[3] - pr[3]) / math.sqrt(dy) - w_jump
                        if sc > bv:
                            bv, bk = sc, kp
                    cs.append(bv)
                    cb.append(bk)
                dp_s.append(cs)
                dp_b.append(cb)

            ck = int(np.argmax(dp_s[-1]))
            for st in range(len(rev) - 1, -1, -1):
                ri = rev[st]
                sx, ex, ln_x, _ = row_runs_raw[ri][ck]
                pts = np.flatnonzero(r_roi[ri, max(0, sx - 2):min(W, ex + 3)]) + max(0, sx - 2)
                if len(pts) >= 2:
                    xc[ri] = float(pts.mean())
                    r_w[ri] = float(pts[-1] - pts[0] + 1)
                ck = dp_b[st][ck]

    # Preliminary RANSAC axis on xc + perspective ridge-width envelope for flanking furrow gating
    _, xc_ran0, _ = fit_projective_pencil_ransac(
        ys, np.full(M, np.nan), xc, np.full(M, np.nan), use_shared_vp=False, seed=seed
    )
    rw_ok = (~np.isnan(r_w)) & (np.abs(xc - xc_ran0) <= 12.0)
    if int(rw_ok.sum()) >= 10:
        rw_line = np.maximum(8.0, np.polyval(np.polyfit(ys[rw_ok], r_w[rw_ok], 1), ys))
    else:
        rw_line = 12.0 + 0.22 * ys

    ref_c = np.where((~np.isnan(xc)) & (np.abs(xc - xc_ran0) <= 14.0), xc, xc_ran0)[:, None]
    corridor_half = (0.55 * rw_line + np.maximum(35.0, 1.45 * rw_line))[:, None]

    fl_mask = f_roi * (x_grid < ref_c) * (x_grid >= ref_c - corridor_half)
    fr_mask = f_roi * (x_grid > ref_c) * (x_grid <= ref_c + corridor_half)
    fl_cnt = fl_mask.sum(axis=1)
    fr_cnt = fr_mask.sum(axis=1)
    xl = np.where(fl_cnt >= 2, (fl_mask * x_grid).sum(axis=1) / np.maximum(fl_cnt, 1), np.nan)
    xr = np.where(fr_cnt >= 2, (fr_mask * x_grid).sum(axis=1) / np.maximum(fr_cnt, 1), np.nan)

    return {"ys": ys, "xl": xl, "xc": xc, "xr": xr}


def run_pc_hvr_core(
    pred_mask: np.ndarray,
    use_corridor: bool = True,
    use_vp_pencil: bool = True,
    use_hampel: bool = True,
    use_cobend: bool = True,
    rigid_pencil_only: bool = False,
    zero_order_width_pen: float = 0.0,
    *, seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Core Two-Stage Orthogonal Decomposition of PC-HVR:
        x_k(y) = bar_x_k^{VP}(y) + r_k(y),   k in {L, C, R}
      Stage 1: 4-DoF Shared Vanishing-Point Projective Pencil Consensus bar_x_k^{VP}(y).
      Stage 2: Curvature-Invariant Roughness Sensing (eta_rough) + Hampel-Tukey Redescending Gate
               + Zero-Order-Free First-Order Co-Bending Variational Ribbon over K=72 knots.
    """
    obs = extract_corridor_scanlines_pc_hvr(pred_mask, use_corridor=use_corridor, seed=seed)
    ys, xl, xc, xr = obs["ys"], obs["xl"], obs["xc"], obs["xr"]
    M = len(ys)

    bar_l, bar_c, bar_r = fit_projective_pencil_ransac(
        ys, xl, xc, xr, use_shared_vp=use_vp_pencil, seed=seed
    )

    if rigid_pencil_only:
        xl_h = np.minimum(bar_l, bar_c - 3.0)
        xr_h = np.maximum(bar_r, bar_c + 3.0)
        return ys, xl_h, bar_c, xr_h

    # Curvature-invariant roughness & extreme-outlier rate eta_rough:
    # Smooth curved ridges have |x - med21| < 1.5 px and |x - bar_x| <= 12 px -> eta_rough <= 0.05!
    # Corrupted/occluded/bridged masks have spikes or large off-axis jumps -> eta_rough > 0.05!
    rough_cnt, tot_cnt = 0, 0
    j_list = []
    for x_o, b_x in ((xl, bar_l), (xc, bar_c), (xr, bar_r)):
        ok = ~np.isnan(x_o)
        n_ok = int(ok.sum())
        if n_ok >= 8:
            interp_x = np.interp(ys, ys[ok], x_o[ok])
            med21 = np.median(
                np.lib.stride_tricks.sliding_window_view(np.pad(interp_x, (10, 10), mode="edge"), 21), axis=-1
            )
            tot_cnt += n_ok
            rough_cnt += int((ok & ((np.abs(x_o - med21) > 3.5) | (np.abs(x_o - b_x) > 16.0))).sum())
            j_list.append(float(np.median(np.abs(np.diff(x_o[ok])))) * 1.4826 + 1e-6)
        else:
            j_list.append(4.0)
    eta_rough = float(rough_cnt) / max(tot_cnt, 1)
    mean_j = float(np.mean(j_list))

    def _compute_residual_and_weights(x_obs: np.ndarray, bar_x: np.ndarray, jitter: float):
        ok = ~np.isnan(x_obs)
        if int(ok.sum()) < 8:
            return np.zeros(M, dtype=np.float64), np.zeros(M, dtype=np.float64)
        e = np.where(ok, x_obs - bar_x, 0.0)
        if not use_hampel:
            return e, ok.astype(np.float64)

        interp_x = np.interp(ys, ys[ok], x_obs[ok])
        loc_med = np.median(
            np.lib.stride_tricks.sliding_window_view(np.pad(interp_x, (6, 6), mode="edge"), 13), axis=-1
        )
        spike = np.abs(x_obs - loc_med)

        if eta_rough <= 0.045 and mean_j <= 0.92:
            # Clean curved regime: Flat-top Hampel [a=11, b=20] preserves 100% of smooth curvature without shrinkage bias!
            a_in, b_out, sp_thr = 11.0, 20.0, 4.0
            ae = np.abs(e)
            w_env = np.where(ae <= a_in, 1.0, np.where(ae < b_out, (b_out - ae) / (b_out - a_in), 0.0))
            w_sp = np.where(
                ok & (spike <= sp_thr),
                1.0,
                np.where(ok & (spike < 2.0 * sp_thr), 1.0 - (spike - sp_thr) / sp_thr, 0.0),
            )
            w = np.where(ok, w_env * w_sp, 0.0)
            return np.where(w > 0, e, 0.0), w
        else:
            # Corrupted / occluded regime: Smooth Tukey Biweight Gate suppresses heavy fragmentation & neighbor clutter!
            tau_env = float(np.clip(15.5 - 5.5 * max(0.0, jitter - 0.85) - 22.0 * eta_rough, 5.0, 15.5))
            u_env = np.abs(e) / tau_env
            u_loc = np.where(ok, spike / max(3.5, 3.0 * jitter), 2.0)
            valid_pt = ok & (u_env < 1.0) & (u_loc < 1.0)
            w = np.where(valid_pt, ((1.0 - u_env ** 2) ** 2) * ((1.0 - np.minimum(1.0, u_loc) ** 2) ** 2), 0.0)
            return np.where(valid_pt, e, 0.0), w

    el, wl = _compute_residual_and_weights(xl, bar_l, j_list[0])
    ec, wc = _compute_residual_and_weights(xc, bar_c, j_list[1])
    er, wr = _compute_residual_and_weights(xr, bar_r, j_list[2])

    K = 64
    B, D1tD1, D2tD2, I_K, Z_K, _ = _get_cached_basis(M, float(ys[0]), float(ys[-1]), n_knots=K)

    if eta_rough <= 0.045 and mean_j <= 0.92:
        lam_s = 0.16
        lam_co = 0.12 if use_cobend else 0.0
        lam_sh = 0.0002
    else:
        c_scale = max(0.0, eta_rough - 0.035) * 18.0 + 1.1 * max(0.0, mean_j - 0.85)
        lam_s = 0.35 + 25.0 * (c_scale ** 2)
        lam_co = (0.25 + 6.0 * (c_scale ** 2)) if use_cobend else 0.0
        lam_sh = 0.001 + 0.45 * (c_scale ** 2)

    # Support density at knots: transfer ridge curvature to occluded outer furrow ONLY at unsupported knots!
    sup_l = B.T @ wl
    sup_c = B.T @ wc
    sup_r = B.T @ wr

    miss_l = 0.015 * np.exp(-sup_l / 1.3)
    miss_c = 0.025 * np.exp(-sup_c / 1.3)
    miss_r = 0.015 * np.exp(-sup_r / 1.3)

    # Occlusion-gated zero-order curvature transfer: ZERO on visible curved furrows, active ONLY on missing segments!
    occ_cpl_l = (0.35 * np.exp(-sup_l / 0.8) if use_cobend else 0.0) + zero_order_width_pen
    occ_cpl_r = (0.35 * np.exp(-sup_r / 0.8) if use_cobend else 0.0) + zero_order_width_pen

    R_base = lam_s * D2tD2 + lam_sh * I_K
    C_L = lam_co * D1tD1 + (np.diag(occ_cpl_l) if np.ndim(occ_cpl_l) > 0 else occ_cpl_l * I_K)
    C_R = lam_co * D1tD1 + (np.diag(occ_cpl_r) if np.ndim(occ_cpl_r) > 0 else occ_cpl_r * I_K)

    Bt_wl = B.T * wl
    Bt_wc = B.T * wc
    Bt_wr = B.T * wr

    H_LL = (Bt_wl @ B) + R_base + np.diag(miss_l) + C_L
    H_CC = (Bt_wc @ B) + R_base + np.diag(miss_c) + C_L + C_R
    H_RR = (Bt_wr @ B) + R_base + np.diag(miss_r) + C_R

    if use_cobend or zero_order_width_pen > 0.0:
        H_sys = np.block([[H_LL, -C_L, Z_K], [-C_L, H_CC, -C_R], [Z_K, -C_R, H_RR]])
        rhs = np.concatenate([Bt_wl @ el, Bt_wc @ ec, Bt_wr @ er])
        sol = np.linalg.solve(H_sys, rhs)
        rl_k, rc_k, rr_k = sol[:K], sol[K:2 * K], sol[2 * K:]
    else:
        rl_k = np.linalg.solve(H_LL, Bt_wl @ el)
        rc_k = np.linalg.solve(H_CC, Bt_wc @ ec)
        rr_k = np.linalg.solve(H_RR, Bt_wr @ er)

    xc_h = bar_c + B @ rc_k
    xl_h = np.minimum(bar_l + B @ rl_k, xc_h - 3.0)
    xr_h = np.maximum(bar_r + B @ rr_k, xc_h + 3.0)
    return ys, xl_h, xc_h, xr_h


# =========================================================================
# Unified Dispatcher & Multi-Metric Harvester Navigation Evaluator
# =========================================================================

def run_navigation_method(pred_mask: np.ndarray, method: str, *, seed: int) -> Dict[str, np.ndarray]:
    t0 = time.perf_counter()

    if method in ("moving_median", "ols_line", "hough_line", "theil_sen", "ransac_ls", "mad_ransac_ls", "cubic_bspline"):
        raw = extract_naive_scanline_centroids(pred_mask)
        ys = raw["ys"]
        defaults = (190.0, 256.0, 322.0)
        tracks = []
        for x_obs, dx in zip((raw["xl"], raw["xc"], raw["xr"]), defaults):
            if method == "moving_median":
                tracks.append(_fit_single_track_median_interp(ys, x_obs, dx, win=15))
            elif method == "ols_line":
                tracks.append(_fit_single_track_ols(ys, x_obs, dx))
            elif method == "hough_line":
                tracks.append(_fit_single_track_hough(ys, x_obs, dx))
            elif method == "theil_sen":
                tracks.append(_fit_single_track_theilsen(ys, x_obs, dx, seed=seed))
            elif method == "ransac_ls":
                tracks.append(_fit_single_track_ransac(ys, x_obs, dx, mad_adaptive=False, seed=seed))
            elif method == "mad_ransac_ls":
                tracks.append(_fit_single_track_ransac(ys, x_obs, dx, mad_adaptive=True, seed=seed))
            elif method == "cubic_bspline":
                tracks.append(_fit_single_track_cubic_bspline(ys, x_obs, dx))
        xl_hat, xc_hat, xr_hat = tracks[0], tracks[1], tracks[2]

    elif method == "cand_n1_vp_pencil":
        ys, xl_hat, xc_hat, xr_hat = run_pc_hvr_core(
            pred_mask, use_corridor=True, use_vp_pencil=True, rigid_pencil_only=True, seed=seed
        )

    elif method == "cand_n2_ind_var":
        ys, xl_hat, xc_hat, xr_hat = run_pc_hvr_core(
            pred_mask, use_corridor=False, use_vp_pencil=False, use_hampel=False, use_cobend=False, seed=seed
        )

    elif method == "cand_n3_zero_pcvr":
        # Discarded hypothesis: penalizing zero-order width deviation (r_C - r_L)^2 distorts curved track width!
        ys, xl_hat, xc_hat, xr_hat = run_pc_hvr_core(
            pred_mask, use_corridor=True, use_vp_pencil=True, use_hampel=True, use_cobend=True,
            zero_order_width_pen=0.85, seed=seed
        )

    elif method in ("pc_hvr", "pc_vr"):
        ys, xl_hat, xc_hat, xr_hat = run_pc_hvr_core(
            pred_mask, use_corridor=True, use_vp_pencil=True, use_hampel=True, use_cobend=True, seed=seed
        )

    elif method == "pc_hvr_no_corridor":
        ys, xl_hat, xc_hat, xr_hat = run_pc_hvr_core(
            pred_mask, use_corridor=False, use_vp_pencil=True, use_hampel=True, use_cobend=True, seed=seed
        )

    elif method == "pc_hvr_no_vp_pencil":
        ys, xl_hat, xc_hat, xr_hat = run_pc_hvr_core(
            pred_mask, use_corridor=True, use_vp_pencil=False, use_hampel=True, use_cobend=True, seed=seed
        )

    elif method == "pc_hvr_no_hampel":
        ys, xl_hat, xc_hat, xr_hat = run_pc_hvr_core(
            pred_mask, use_corridor=True, use_vp_pencil=True, use_hampel=False, use_cobend=True, seed=seed
        )

    elif method == "pc_hvr_no_cobend":
        ys, xl_hat, xc_hat, xr_hat = run_pc_hvr_core(
            pred_mask, use_corridor=True, use_vp_pencil=True, use_hampel=True, use_cobend=False, seed=seed
        )

    elif method == "pc_hvr_rigid_pencil":
        ys, xl_hat, xc_hat, xr_hat = run_pc_hvr_core(
            pred_mask, use_corridor=True, use_vp_pencil=True, rigid_pencil_only=True, seed=seed
        )

    else:
        raise KeyError(f"Unknown navigation method: {method}")

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    x_nav_hat = 0.5 * (xc_hat + 0.5 * (xl_hat + xr_hat))

    # Control zone [260, 440] heading & lateral target
    ctrl_m = (ys >= 260) & (ys <= 440)
    slope_p, _ = np.polyfit(ys[ctrl_m], x_nav_hat[ctrl_m], 1)
    ctrl_x_p = float(np.mean(x_nav_hat[ctrl_m]))
    heading_p_deg = math.degrees(math.atan(slope_p))

    return {
        "ys": ys,
        "xl": xl_hat,
        "xc": xc_hat,
        "xr": xr_hat,
        "x_nav": x_nav_hat,
        "ctrl_x": ctrl_x_p,
        "heading_deg": heading_p_deg,
        "runtime_ms": runtime_ms,
    }


def evaluate_nav_prediction(pred_nav: Dict[str, np.ndarray], gt_ref: Dict[str, np.ndarray]) -> Dict[str, float]:
    vb = gt_ref["valid_both"]
    vl = gt_ref["valid_l"]
    vr = gt_ref["valid_r"]
    vc = gt_ref["valid_c"]

    nav_err = np.abs(pred_nav["x_nav"][vb] - gt_ref["x_nav"][vb])
    l_err = np.abs(pred_nav["xl"][vl] - gt_ref["xl"][vl]) if int(vl.sum()) >= 5 else nav_err
    r_err = np.abs(pred_nav["xr"][vr] - gt_ref["xr"][vr]) if int(vr.sum()) >= 5 else nav_err
    c_err = np.abs(pred_nav["xc"][vc] - gt_ref["xc"][vc]) if int(vc.sum()) >= 5 else nav_err

    wheel_err = np.concatenate([l_err, r_err])
    topo_viol = float(np.mean((pred_nav["xl"] >= pred_nav["xc"]) | (pred_nav["xc"] >= pred_nav["xr"])) * 100.0)
    outlier_5px = float(np.mean(wheel_err > 5.0) * 100.0)

    return {
        "Nav_MAE_px": float(np.mean(nav_err)),
        "Nav_P95_px": float(np.percentile(nav_err, 95)),
        "Wheel_MAE_px": float(np.mean(wheel_err)),
        "Wheel_P95_px": float(np.percentile(wheel_err, 95)),
        "Ridge_MAE_px": float(np.mean(c_err)),
        "Ctrl_Lat_Err_px": abs(pred_nav["ctrl_x"] - gt_ref["ctrl_x_gt"]),
        "Heading_Err_deg": abs(pred_nav["heading_deg"] - gt_ref["heading_gt_deg"]),
        "Wheel_Outlier_5px_Pct": outlier_5px,
        "Topo_Viol_Pct": topo_viol,
        "Runtime_ms": pred_nav["runtime_ms"],
    }
