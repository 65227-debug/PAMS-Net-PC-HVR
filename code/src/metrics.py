# -*- coding: utf-8 -*-
"""
Fast Vectorized Evaluation Suite for Target Ridge-Furrow Segmentation & Harvester Visual Navigation.
"""

import math
from typing import Dict, Tuple

import cv2
import numpy as np


def _extract_boundary(binary_mask: np.ndarray, radius: int = 1) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    dil = cv2.dilate(binary_mask.astype(np.uint8), k)
    ero = cv2.erode(binary_mask.astype(np.uint8), k)
    return (dil ^ ero) > 0


def compute_boundary_f1_counts(pred_cls: np.ndarray, gt_cls: np.ndarray, tol_px: int = 2) -> Tuple[int, int, int, int]:
    k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
    tp_p_sum, tot_p_sum, tp_g_sum, tot_g_sum = 0, 0, 0, 0
    for c in (1, 2):
        pb = _extract_boundary(pred_cls == c, radius=1)
        gb = _extract_boundary(gt_cls == c, radius=1)
        tot_p = int(pb.sum())
        tot_g = int(gb.sum())
        if tot_p > 0 and tot_g > 0:
            gb_dil = cv2.dilate(gb.astype(np.uint8), k_tol) > 0
            pb_dil = cv2.dilate(pb.astype(np.uint8), k_tol) > 0
            tp_p = int((pb & gb_dil).sum())
            tp_g = int((gb & pb_dil).sum())
        else:
            tp_p, tp_g = 0, 0
        tp_p_sum += tp_p
        tot_p_sum += tot_p
        tp_g_sum += tp_g
        tot_g_sum += tot_g
    return tp_p_sum, tot_p_sum, tp_g_sum, tot_g_sum


def _irls_huber_line(ys: np.ndarray, xs: np.ndarray, delta: float = 4.0, iters: int = 8) -> Tuple[float, float]:
    if len(ys) < 4:
        if len(ys) == 0:
            return 0.0, 256.0
        return 0.0, float(np.median(xs))
    y_mean = float(ys.mean())
    yc = ys - y_mean
    w = np.ones_like(ys, dtype=np.float64)
    slope, intercept_c = 0.0, float(np.median(xs))
    for _ in range(iters):
        W_sum = w.sum() + 1e-9
        ym = float((w * yc).sum() / W_sum)
        xm = float((w * xs).sum() / W_sum)
        yd = yc - ym
        denom = float((w * yd * yd).sum())
        slope = float((w * yd * (xs - xm)).sum() / denom) if denom > 1e-6 else 0.0
        intercept_c = xm - slope * ym
        res = np.abs(xs - (slope * yc + intercept_c))
        w = np.where(res <= delta, 1.0, delta / (res + 1e-9))
    return slope, intercept_c - slope * y_mean


def _filter_small_cc(bin_mask: np.ndarray, min_area: int = 40) -> np.ndarray:
    """Fast C++ OpenCV connectedComponentsWithStats to remove tiny 1-5px isolated speckle noise."""
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    if num_l <= 1:
        return bin_mask
    keep = np.zeros(num_l, dtype=np.uint8)
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= min_area).astype(np.uint8)
    return keep[labels]


def extract_navigation_geometry(mask: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Fast vectorized extraction of Target Ridge centerline, Left/Right Wheel Furrow tracks,
    and Joint Harvester Guidance Line from a 3-class segmentation mask (0=bg, 1=ridge, 2=furrow).
    Uses ZERO ground-truth information when called on predicted masks.
    """
    H, W = mask.shape
    y0, y1 = int(0.20 * H), int(0.95 * H)
    ys = np.arange(y0, y1, dtype=np.float64)
    x_coords = np.arange(W, dtype=np.float64)[None, :]  # [1, W]

    # Clean tiny <40px isolated speckle while keeping real adjacent-row false positives (>40px)
    ridge_roi = _filter_small_cc((mask == 1).astype(np.uint8), min_area=40)[y0:y1].astype(np.float64)
    furrow_roi = _filter_small_cc((mask == 2).astype(np.uint8), min_area=30)[y0:y1].astype(np.float64)

    # Vectorized row-wise ridge centroid
    r_cnt = ridge_roi.sum(axis=1)
    r_valid = r_cnt >= 2.0
    ridge_x = np.where(r_valid, (ridge_roi * x_coords).sum(axis=1) / np.maximum(r_cnt, 1.0), np.nan)

    r_slope, r_inter = _irls_huber_line(ys[r_valid], ridge_x[r_valid])
    ref_cx = np.where(r_valid, ridge_x, r_slope * ys + r_inter)[:, None]  # [N_rows, 1]

    # Vectorized left & right wheel furrow separation relative to predicted ridge axis
    left_mask = furrow_roi * (x_coords < ref_cx)
    right_mask = furrow_roi * (x_coords > ref_cx)

    l_cnt = left_mask.sum(axis=1)
    r_cnt_f = right_mask.sum(axis=1)
    l_valid = l_cnt >= 2.0
    rf_valid = r_cnt_f >= 2.0

    left_f_x = np.where(l_valid, (left_mask * x_coords).sum(axis=1) / np.maximum(l_cnt, 1.0), np.nan)
    right_f_x = np.where(rf_valid, (right_mask * x_coords).sum(axis=1) / np.maximum(r_cnt_f, 1.0), np.nan)

    f_both = l_valid & rf_valid
    f_mid = np.where(f_both, 0.5 * (left_f_x + right_f_x), np.nan)

    joint_x = np.where(
        r_valid & f_both,
        0.5 * (ridge_x + f_mid),
        np.where(r_valid, ridge_x, f_mid)
    )
    j_valid = ~np.isnan(joint_x)

    j_slope, j_inter = _irls_huber_line(ys[j_valid], joint_x[j_valid])
    lf_slope, lf_inter = _irls_huber_line(ys[l_valid], left_f_x[l_valid])
    rf_slope, rf_inter = _irls_huber_line(ys[rf_valid], right_f_x[rf_valid])

    heading_deg = math.degrees(math.atan(j_slope))

    return {
        "ys": ys,
        "joint_line_x": j_slope * ys + j_inter,
        "left_furrow_line_x": lf_slope * ys + lf_inter,
        "right_furrow_line_x": rf_slope * ys + rf_inter,
        "raw_ridge_x": ridge_x,
        "raw_left_f_x": left_f_x,
        "raw_right_f_x": right_f_x,
        "heading_deg": heading_deg,
        "has_left_furrow": int(l_valid.sum()) >= 10,
        "has_right_furrow": int(rf_valid.sum()) >= 10,
        "has_corridor": int(j_valid.sum()) >= 10,
    }


def compute_adj_row_fp_count(pred_cls: np.ndarray, gt_cls: np.ndarray, margin_px: int = 15) -> Tuple[int, int]:
    gt_fg = (gt_cls > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin_px + 1, 2 * margin_px + 1))
    corridor_zone = cv2.dilate(gt_fg, k) > 0
    pred_fg = pred_cls > 0
    outside_fp = int((pred_fg & (~corridor_zone)).sum())
    total_pred_fg = int(pred_fg.sum())
    return outside_fp, total_pred_fg


class SegmentationNavigationEvaluator:
    def __init__(self, num_classes: int = 3):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        self.conf_all = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.conf_scene = {}
        self.conf_upper = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.bf1_counts = np.zeros(4, dtype=np.int64)
        self.outside_fp = 0
        self.total_pred_fg = 0
        self.corridor_maes = []
        self.furrow_maes = []
        self.heading_errs = []
        self.per_image_records = []

    @staticmethod
    def _fast_hist(pred: np.ndarray, gt: np.ndarray, n: int = 3) -> np.ndarray:
        k = (gt >= 0) & (gt < n)
        return np.bincount(n * gt[k].astype(np.int64) + pred[k].astype(np.int64), minlength=n * n).reshape(n, n)

    def update(self, pred_cls: np.ndarray, gt_cls: np.ndarray, stem: str = "", scene: str = "all"):
        H, W = gt_cls.shape
        hist = self._fast_hist(pred_cls, gt_cls, self.num_classes)
        self.conf_all += hist
        if scene not in self.conf_scene:
            self.conf_scene[scene] = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.conf_scene[scene] += hist

        self.conf_upper += self._fast_hist(pred_cls[:H // 2], gt_cls[:H // 2], self.num_classes)

        tp_p, tot_p, tp_g, tot_g = compute_boundary_f1_counts(pred_cls, gt_cls, tol_px=2)
        self.bf1_counts += np.array([tp_p, tot_p, tp_g, tot_g], dtype=np.int64)

        ofp, tpfg = compute_adj_row_fp_count(pred_cls, gt_cls, margin_px=15)
        self.outside_fp += ofp
        self.total_pred_fg += tpfg

        gt_nav = extract_navigation_geometry(gt_cls)
        pr_nav = extract_navigation_geometry(pred_cls)

        if gt_nav["has_corridor"]:
            if pr_nav["has_corridor"]:
                c_mae = float(np.mean(np.abs(pr_nav["joint_line_x"] - gt_nav["joint_line_x"])))
                h_err = float(abs(pr_nav["heading_deg"] - gt_nav["heading_deg"]))
            else:
                c_mae, h_err = 128.0, 45.0
            self.corridor_maes.append(c_mae)
            self.heading_errs.append(h_err)
        else:
            c_mae, h_err = 0.0, 0.0

        f_errs = []
        if gt_nav["has_left_furrow"]:
            f_errs.append(
                float(np.mean(np.abs(pr_nav["left_furrow_line_x"] - gt_nav["left_furrow_line_x"])))
                if pr_nav["has_left_furrow"] else 128.0
            )
        if gt_nav["has_right_furrow"]:
            f_errs.append(
                float(np.mean(np.abs(pr_nav["right_furrow_line_x"] - gt_nav["right_furrow_line_x"])))
                if pr_nav["has_right_furrow"] else 128.0
            )
        f_mae = float(np.mean(f_errs)) if f_errs else 0.0
        if f_errs:
            self.furrow_maes.append(f_mae)

        ious_img = []
        for c in (1, 2):
            inter = hist[c, c]
            union = hist[c, :].sum() + hist[:, c].sum() - inter
            if union > 0:
                ious_img.append(float(inter / union))
        img_fg_miou = float(np.mean(ious_img)) * 100.0 if ious_img else 0.0

        self.per_image_records.append({
            "stem": stem,
            "scene": scene,
            "fg_miou_pct": img_fg_miou,
            "corridor_mae_px": c_mae,
            "furrow_mae_px": f_mae,
            "heading_err_deg": h_err,
            "outside_fp_px": ofp,
        })

    @staticmethod
    def _ious_from_conf(conf: np.ndarray) -> np.ndarray:
        inter = np.diag(conf).astype(np.float64)
        union = conf.sum(axis=1) + conf.sum(axis=0) - inter
        return np.where(union > 0, inter / np.maximum(union, 1), 0.0)

    @staticmethod
    def _f1s_from_conf(conf: np.ndarray) -> np.ndarray:
        inter = np.diag(conf).astype(np.float64)
        denom = conf.sum(axis=1) + conf.sum(axis=0)
        return np.where(denom > 0, 2.0 * inter / np.maximum(denom, 1), 0.0)

    def compute(self) -> Dict[str, float]:
        ious = self._ious_from_conf(self.conf_all) * 100.0
        f1s = self._f1s_from_conf(self.conf_all) * 100.0
        upper_ious = self._ious_from_conf(self.conf_upper) * 100.0

        fg_miou = float(0.5 * (ious[1] + ious[2]))
        miou_3cls = float(ious.mean())
        fg_f1 = float(0.5 * (f1s[1] + f1s[2]))

        scene_fg_list = []
        scene_metrics = {}
        for sc, sc_conf in sorted(self.conf_scene.items()):
            sc_ious = self._ious_from_conf(sc_conf) * 100.0
            sc_fg = float(0.5 * (sc_ious[1] + sc_ious[2]))
            scene_fg_list.append(sc_fg)
            scene_metrics[f"{sc}_FG_mIoU"] = round(sc_fg, 4)
            scene_metrics[f"{sc}_Ridge_IoU"] = round(float(sc_ious[1]), 4)
            scene_metrics[f"{sc}_Furrow_IoU"] = round(float(sc_ious[2]), 4)

        macro_scene_fg_miou = float(np.mean(scene_fg_list)) if scene_fg_list else fg_miou

        tp_p, tot_p, tp_g, tot_g = self.bf1_counts
        b_prec = float(tp_p / max(tot_p, 1))
        b_rec = float(tp_g / max(tot_g, 1))
        bf1_2px = (2.0 * b_prec * b_rec / max(b_prec + b_rec, 1e-9)) * 100.0

        adj_row_fp_pct = float(self.outside_fp / max(self.total_pred_fg, 1)) * 100.0

        res = {
            "FG_mIoU": round(fg_miou, 4),
            "Macro_Scene_FG_mIoU": round(macro_scene_fg_miou, 4),
            "mIoU_3cls": round(miou_3cls, 4),
            "Bg_IoU": round(float(ious[0]), 4),
            "Ridge_IoU": round(float(ious[1]), 4),
            "Furrow_IoU": round(float(ious[2]), 4),
            "FG_F1": round(fg_f1, 4),
            "Boundary_F1_2px": round(bf1_2px, 4),
            "UpperHalf_Furrow_IoU": round(float(upper_ious[2]), 4),
            "UpperHalf_Ridge_IoU": round(float(upper_ious[1]), 4),
            "AdjRow_FP_Pct": round(adj_row_fp_pct, 4),
            "Corridor_Center_MAE_px": round(float(np.mean(self.corridor_maes)) if self.corridor_maes else 0.0, 4),
            "Wheel_Furrow_MAE_px": round(float(np.mean(self.furrow_maes)) if self.furrow_maes else 0.0, 4),
            "Heading_MAE_deg": round(float(np.mean(self.heading_errs)) if self.heading_errs else 0.0, 4),
        }
        res.update(scene_metrics)
        return res
