#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Val-Only Autoresearch Screening & Geometric Law Verification for Navigation-Line Extraction.
Strictly evaluates ONLY on `Val` (75 images) + `Train/Val` GT projective laws BEFORE touching `Test`.
Writes `results/nav_autoresearch/val_ledger.tsv` and `results/nav_autoresearch/val_summary.json`.
"""

import csv
import json
import sys
import argparse
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.nav_methods import (
    extract_gt_reference_scanlines,
    run_navigation_method,
    evaluate_nav_prediction,
)


METHODS_VAL_SCREEN = [
    ("ols_line", "baseline", "Ordinary Least Squares (OLS) Linear Fit"),
    ("hough_line", "baseline", "Multi-Region Hough Transform Line"),
    ("theil_sen", "baseline", "Non-Parametric Theil-Sen Median-Slope Line"),
    ("ransac_ls", "baseline", "Standard RANSAC + Least-Squares Refit (CEA 2024-2026)"),
    ("mad_ransac_ls", "baseline", "MAD-Adaptive Dynamic RANSAC + LS (农业工程学报 2026)"),
    ("moving_median", "baseline", "Scanline Centroid + Sliding-Window Median Curve"),
    ("cubic_bspline", "baseline", "Regularized cubic polynomial"),
    ("cand_n1_vp_pencil", "candidate", "Autoresearch N1: Rigid 4-DoF Shared Vanishing-Point Pencil (zero curvature)"),
    ("cand_n2_ind_var", "candidate", "Autoresearch N2: Uncoupled Variational Smoothing Spline (no projective prior)"),
    ("cand_n3_zero_pcvr", "candidate", "Autoresearch N3: Zero-Order Width-Penalty Ribbon (shrinks natural curve width)"),
    ("pc_hvr", "candidate", "Proposed PC-HVR: Projective-Pencil Consensus + Hampel Co-Bending Variational Ribbon"),
]


def load_gt_mask(label_path: str) -> np.ndarray:
    raw = cv2.imread(str(PROJECT_ROOT.parent / label_path), cv2.IMREAD_GRAYSCALE)
    return np.where(raw == 85, 1, np.where(raw == 170, 2, 0)).astype(np.uint8)


def verify_projective_laws_train_val(splits: dict, seed: int) -> dict:
    """Quantifies Pinhole Gauge Linearity R^2, Shared Vanishing-Point Concurrency, and Curvature Floor on Train+Val GT."""
    recs = splits["train"] + splits["val"]
    r2_list = []
    vp_err_list = []
    straight_floor_nav = []
    straight_floor_wheel = []
    curve_floor_nav = []

    for r in recs:
        gt_cls = load_gt_mask(r["label_path"])
        gt_ref = extract_gt_reference_scanlines(gt_cls)
        if gt_ref is None:
            continue
        ys = gt_ref["ys"]
        vb = gt_ref["valid_both"]
        if int(vb.sum()) >= 40:
            yv = ys[vb]
            w_lr = gt_ref["xr"][vb] - gt_ref["xl"][vb]
            s_w, b_w = np.polyfit(yv, w_lr, 1)
            pred_w = s_w * yv + b_w
            ss_res = float(np.sum((w_lr - pred_w) ** 2))
            ss_tot = float(np.sum((w_lr - np.mean(w_lr)) ** 2)) + 1e-9
            if ss_tot > 20.0:
                r2_list.append(max(0.0, 1.0 - ss_res / ss_tot))

            sl, bl = np.polyfit(yv, gt_ref["xl"][vb], 1)
            sc, bc = np.polyfit(yv, gt_ref["xc"][vb], 1)
            sr, br = np.polyfit(yv, gt_ref["xr"][vb], 1)
            if abs(sr - sl) > 0.05:
                y_vp = -(br - bl) / (sr - sl)
                x_vp = sl * y_vp + bl
                # Distance of central ridge ray at y_vp from outer-rail vanishing point (normalized by perspective)
                x_c_at_mid = sc * y_vp + bc
                # Perpendicular distance from (x_vp, y_vp) to line x - sc*y - bc = 0
                perp_dist = abs(x_vp - x_c_at_mid) / np.sqrt(1.0 + sc * sc)
                vp_err_list.append(float(perp_dist))

        # Oracle straight-line floor vs smooth curve floor on 100% clean GT mask!
        m_ransac = evaluate_nav_prediction(run_navigation_method(gt_cls, "ransac_ls", seed=seed), gt_ref)
        m_pchvr = evaluate_nav_prediction(run_navigation_method(gt_cls, "pc_hvr", seed=seed), gt_ref)
        straight_floor_nav.append(m_ransac["Nav_MAE_px"])
        straight_floor_wheel.append(m_ransac["Wheel_MAE_px"])
        curve_floor_nav.append(m_pchvr["Nav_MAE_px"])

    return {
        "n_images_analyzed": len(straight_floor_nav),
        "gauge_linearity_r2_mean": float(np.mean(r2_list)),
        "gauge_linearity_r2_median": float(np.median(r2_list)),
        "shared_vp_concurrency_median_px": float(np.median(vp_err_list)),
        "gt_oracle_straight_line_nav_mae_px": float(np.mean(straight_floor_nav)),
        "gt_oracle_straight_line_wheel_mae_px": float(np.mean(straight_floor_wheel)),
        "gt_oracle_pchvr_nav_mae_px": float(np.mean(curve_floor_nav)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    seed = parser.parse_args().seed

    out_dir = PROJECT_ROOT / "results" / "nav_autoresearch"
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads((PROJECT_ROOT / "data_manifests" / "main_split.json").read_text(encoding="utf-8"))
    val_recs = splits["val"]

    print("[1/2] Verifying Projective Geometry Laws & Straight-Line Curvature Floor on Train+Val GT...")
    laws = verify_projective_laws_train_val(splits, seed)
    print(json.dumps(laws, indent=2))

    # Warm up basis cache so runtime reflects steady-state real-time inference
    dummy = np.zeros((512, 512), dtype=np.uint8)
    dummy[:, 240:272] = 1
    dummy[:, 180:205] = 2
    dummy[:, 305:330] = 2
    run_navigation_method(dummy, "pc_hvr", seed=seed)

    gts_val = {}
    for r in val_recs:
        gts_val[r["stem"]] = extract_gt_reference_scanlines(load_gt_mask(r["label_path"]))

    regimes = [
        ("Val_Clean_PAMSNet", PROJECT_ROOT / f"results/03_main_scratch/pams_net_s{seed}/val_preds", False),
        ("Val_Clean_DeepLabV3p", PROJECT_ROOT / f"results/03_main_scratch/deeplabv3p_r18_s{seed}/val_preds", False),
        ("Val_Noisy_FreqCirc", PROJECT_ROOT / f"results/02_autoresearch/freqcirc_net_s{seed}/val_preds", False),
        ("Val_Occluded_Unilateral", PROJECT_ROOT / f"results/03_main_scratch/pams_net_s{seed}/val_preds", True),
    ]

    print("\n[2/2] Running Val-Only Autoresearch Benchmark across 4 Diagnostic Regimes...")
    ledger_rows = []
    summary_by_regime = {}

    for reg_name, pred_dir, occlude in regimes:
        summary_by_regime[reg_name] = {}
        print(f"\n=== {reg_name} ===")
        for m_key, status, desc in METHODS_VAL_SCREEN:
            per_img = []
            for r in val_recs:
                gt_ref = gts_val[r["stem"]]
                if gt_ref is None:
                    continue
                pm = np.load(pred_dir / f"{r['stem']}.npy").copy()
                if occlude:
                    # Erase upper-mid 60% of left wheel furrow + inject neighbor-row clutter island
                    pm[80:320, :256] = np.where(pm[80:320, :256] == 2, 0, pm[80:320, :256])
                    pm[180:290, 20:55] = 2
                pred_nav = run_navigation_method(pm, m_key, seed=seed)
                per_img.append(evaluate_nav_prediction(pred_nav, gt_ref))

            agg = {
                k: float(np.mean([x[k] for x in per_img]))
                for k in per_img[0].keys()
            }
            summary_by_regime[reg_name][m_key] = agg
            ledger_rows.append({
                "regime": reg_name,
                "method": m_key,
                "status": status,
                **{k: round(v, 4) for k, v in agg.items()},
                "description": desc,
            })
            print(
                f"{m_key:20s} [{status:18s}] | "
                f"NavMAE={agg['Nav_MAE_px']:6.4f} (P95={agg['Nav_P95_px']:6.3f}) | "
                f"WheelMAE={agg['Wheel_MAE_px']:6.4f} (P95={agg['Wheel_P95_px']:6.3f}) | "
                f"Ctrl={agg['Ctrl_Lat_Err_px']:6.4f} | Head={agg['Heading_Err_deg']:6.4f}° | "
                f"Out>5px={agg['Wheel_Outlier_5px_Pct']:5.2f}% | {agg['Runtime_ms']:5.2f}ms"
            )

    tsv_path = out_dir / "val_ledger.tsv"
    with open(tsv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ledger_rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(ledger_rows)

    full_val_summary = {
        "projective_laws_train_val": laws,
        "val_regimes": summary_by_regime,
    }
    (out_dir / "val_summary.json").write_text(json.dumps(full_val_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Saved] {tsv_path} and {out_dir / 'val_summary.json'}")


if __name__ == "__main__":
    main()
