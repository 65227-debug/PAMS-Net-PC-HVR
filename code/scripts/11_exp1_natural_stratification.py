#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Supplementary Experiment 1:
Post-Hoc Objective Stratification of the 75 Locked Test Images by:
  (A) Natural Field Ridge Curvature (GT centreline OLS straight-line fit MAE: < 1.0 px vs >= 1.0 px)
  (B) Natural Agronomic Canopy Occlusion Regime (Pre-specified Scene_B sparse/light vs Scene_A dense drooping leaves)
  (C) Natural Scanline Furrow Discontinuity & Canopy Pinching (GT 408-row unilateral missing > 0% vs 0%,
      plus combined Natural Canopy Occlusion / Pinching [unilateral missing > 0% OR pinched <12px rows >= 20%])

Evaluates all 8 navigation methods on identical PAMS-Net (Pure) 5-seed test masks,
reporting 5-seed Mean +/- SD, NavMAE, Nav P95, WheelMAE, CtrlErr (px & mm), Heading Err (deg),
Wheel >5px outlier rate (%), Nav >5px failure rate (%), and 2,000-resample paired bootstrap p-values.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import json
import sys
import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.nav_methods import (
    Y_MIN,
    Y_MAX,
    extract_gt_reference_scanlines,
    run_navigation_method,
    evaluate_nav_prediction,
)

METHODS = [
    ("ols_line", "OLS Linear Fit"),
    ("hough_line", "Hough Transform"),
    ("theil_sen", "Theil-Sen Robust Line"),
    ("ransac_ls", "RANSAC + LS (CEA 2024)"),
    ("mad_ransac_ls", "MAD-RANSAC (2026)"),
    ("moving_median", "Sliding-Window Median"),
    ("cubic_bspline", "Regularized cubic polynomial"),
    ("pc_hvr", "PC-HVR (Ours)"),
]
METRICS = [
    "Nav_MAE_px",
    "Nav_P95_px",
    "Wheel_MAE_px",
    "Wheel_P95_px",
    "Ctrl_Lat_Err_px",
    "Heading_Err_deg",
    "Wheel_Outlier_5px_Pct",
    "Nav_Fail_5px_Pct",
]


def load_gt_mask(label_path: str) -> np.ndarray:
    raw = cv2.imread(str(PROJECT_ROOT.parent / label_path), cv2.IMREAD_GRAYSCALE)
    return np.where(raw == 85, 1, np.where(raw == 170, 2, 0)).astype(np.uint8)


def get_pams_pure_test_dir(seed: int, primary_seed: int) -> Path:
    if seed == primary_seed:
        return PROJECT_ROOT / f"results/04_ablation/pams_net_noaux_s{primary_seed}/test_preds"
    return PROJECT_ROOT / f"results/06_nav_5seed_masks/pams_net_noaux_s{seed}/test_preds"


def paired_bootstrap_pvalue(better_vals: List[float], base_vals: List[float], *, seed: int, n_boot: int = 2000) -> float:
    diffs = np.asarray(base_vals, dtype=np.float64) - np.asarray(better_vals, dtype=np.float64)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    return float(np.mean(boot_means <= 0.0))


def compute_objective_image_features(rec: dict, fallback_gauge_px) -> dict:
    gt = load_gt_mask(rec["label_path"])
    g = extract_gt_reference_scanlines(gt)
    H, W = gt.shape

    miss_l, miss_r, any_miss, narrow_rows = 0, 0, 0, 0
    for y in range(Y_MIN, Y_MAX):
        rx = np.flatnonzero(gt[y] == 1)
        fx = np.flatnonzero(gt[y] == 2)
        rc = float(rx.mean()) if len(rx) >= 2 else 0.5 * W
        fl = fx[fx < rc]
        fr = fx[fx > rc]
        hl, hr = (len(fl) >= 2), (len(fr) >= 2)
        if not hl:
            miss_l += 1
        if not hr:
            miss_r += 1
        if (not hl) or (not hr):
            any_miss += 1
        if (hl and len(fl) < 12) or (hr and len(fr) < 12):
            narrow_rows += 1

    vb = g["valid_both"]
    yv = g["ys"][vb]
    xnv = g["x_nav"][vb]
    s, b = np.polyfit(yv, xnv, 1)
    res = np.abs(xnv - (s * yv + b))

    # Control-zone wheel gauge for physical mm calibration
    cm = vb & (g["ys"] >= 260) & (g["ys"] <= 440)
    ctrl_gauge_px = float(np.mean(g["xr"][cm] - g["xl"][cm])) if int(cm.sum()) >= 5 else fallback_gauge_px
    if ctrl_gauge_px is None or ctrl_gauge_px <= 0:
        raise ValueError("Supply a positive --fallback-gauge-px for frames without enough valid rows.")

    return {
        "stem": rec["stem"],
        "family_id": rec["family_id"],
        "scene": rec["scene"],
        "gt_ref": g,
        "gt_curv_line_mae_px": float(np.mean(res)),
        "gt_curv_line_max_px": float(np.max(res)),
        "gt_max_unilat_miss_pct": float(max(miss_l, miss_r) / 408.0 * 100.0),
        "gt_any_miss_pct": float(any_miss / 408.0 * 100.0),
        "gt_narrow_furrow_pct": float(narrow_rows / 408.0 * 100.0),
        "gt_furrow_area_pct": float(np.mean(gt == 2) * 100.0),
        "ctrl_gauge_px": ctrl_gauge_px,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs=5, type=int, required=True, help="List the primary run first.")
    parser.add_argument("--fallback-gauge-px", type=float)
    args = parser.parse_args()
    seeds = args.seeds
    if len(set(seeds)) != len(seeds):
        parser.error("Supply five distinct seeds.")
    primary_seed = seeds[0]

    out_dir = PROJECT_ROOT / "paper_tables" / "supplementary_exp"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Warm up basis cache
    dummy = np.zeros((512, 512), dtype=np.uint8)
    dummy[:, 240:272] = 1
    dummy[:, 180:205] = 2
    dummy[:, 305:330] = 2
    run_navigation_method(dummy, "pc_hvr", seed=primary_seed)

    splits = json.loads((PROJECT_ROOT / "data_manifests/main_split.json").read_text(encoding="utf-8"))
    test_recs = splits["test"]

    img_feats = [compute_objective_image_features(r, args.fallback_gauge_px) for r in test_recs]
    mean_gauge_px = float(np.mean([x["ctrl_gauge_px"] for x in img_feats]))
    mm_per_px = 1500.0 / mean_gauge_px  # Consistent with Section 2.1.1 (1.50 m inter-furrow track gauge)

    # Evaluate all 75 images x 5 seeds x 8 methods on PAMS-Net (Pure)
    # Shape: eval_store[seed][method][img_idx] -> dict of metrics
    eval_store = {s: {mk: [] for mk, _ in METHODS} for s in seeds}
    for s in seeds:
        pdir = get_pams_pure_test_dir(s, primary_seed)
        for idx, feat in enumerate(img_feats):
            pm = np.load(pdir / f"{feat['stem']}.npy")
            gt_ref = feat["gt_ref"]
            vb = gt_ref["valid_both"]
            for mk, _ in METHODS:
                pnav = run_navigation_method(pm, mk, seed=s)
                ev = evaluate_nav_prediction(pnav, gt_ref)
                nav_err_vec = np.abs(pnav["x_nav"][vb] - gt_ref["x_nav"][vb])
                ev["Nav_Fail_5px_Pct"] = float(np.mean(nav_err_vec > 5.0) * 100.0)
                eval_store[s][mk].append(ev)

    # Pre-specified objective stratification masks (100% blind to model predictions!)
    N = len(img_feats)
    strata = {
        "All_Test": {
            "title": "Full Locked Test Set (All Images)",
            "criterion": "All N=75 locked test images",
            "indices": list(range(N)),
        },
        "Curvature_NearStraight_lt1px": {
            "title": "Near-Straight Ridges (GT Straight-Fit MAE < 1.0 px)",
            "criterion": "GT x_nav OLS straight-line fit MAE < 1.0 px",
            "indices": [i for i, x in enumerate(img_feats) if x["gt_curv_line_mae_px"] < 1.0],
        },
        "Curvature_ClearlyCurved_ge1px": {
            "title": "Clearly Curved Ridges (GT Straight-Fit MAE >= 1.0 px)",
            "criterion": "GT x_nav OLS straight-line fit MAE >= 1.0 px",
            "indices": [i for i, x in enumerate(img_feats) if x["gt_curv_line_mae_px"] >= 1.0],
        },
        "NaturalOcc_Light_SceneB": {
            "title": "Light / Minimal Natural Canopy Occlusion (Scene_B)",
            "criterion": "Pre-specified unsupervised agronomic Scene_B (sparse foliage, wide visible furrows)",
            "indices": [i for i, x in enumerate(img_feats) if x["scene"] == "Scene_B"],
        },
        "NaturalOcc_ModHeavy_SceneA": {
            "title": "Moderate-to-Heavy Natural Canopy Occlusion (Scene_A)",
            "criterion": "Pre-specified unsupervised agronomic Scene_A (high-ridge drooping leaves & deep shadows)",
            "indices": [i for i, x in enumerate(img_feats) if x["scene"] == "Scene_A"],
        },
        "Scanline_Continuous_0pctMiss": {
            "title": "Continuous GT Wheel Furrows (0% Scanline Dropout)",
            "criterion": "Both flanking wheel furrows present across 100% of 408 GT scanlines",
            "indices": [i for i, x in enumerate(img_feats) if x["gt_any_miss_pct"] == 0.0],
        },
        "Scanline_NaturalDropout_gt0pct": {
            "title": "Natural Unilateral Furrow Dropout (>0% GT Scanline Missing)",
            "criterion": "Unilateral GT furrow dropout >0% across 408 scanlines",
            "indices": [i for i, x in enumerate(img_feats) if x["gt_any_miss_pct"] > 0.0],
        },
        "NaturalPinchOrDrop_Severe": {
            "title": "Severe Natural Canopy Overhang / Pinching (Dropout>0% or Pinched<12px >= 20%)",
            "criterion": "GT unilateral furrow dropout >0% OR pinched <12px furrow width in >=20% of scanlines",
            "indices": [i for i, x in enumerate(img_feats) if (x["gt_any_miss_pct"] > 0.0 or x["gt_narrow_furrow_pct"] >= 20.0)],
        },
        "NaturalPinchOrDrop_Clear": {
            "title": "Clear Unobstructed Furrows (0% Dropout & Pinched<12px < 20%)",
            "criterion": "Complement of Severe Natural Canopy Overhang / Pinching",
            "indices": [i for i, x in enumerate(img_feats) if not (x["gt_any_miss_pct"] > 0.0 or x["gt_narrow_furrow_pct"] >= 20.0)],
        },
    }

    summary = {
        "frontend": "PAMS-Net (Pure) 5-Seed",
        "scale_mm_per_px_1500mm_gauge": mm_per_px,
        "strata": {},
    }
    csv_rows = []

    print(f"=== SUPPLEMENTARY EXP 1: NATURAL OCCLUSION & CURVATURE STRATIFICATION (N={N}, 5 Seeds) ===")
    for skey, sinfo in strata.items():
        idxs = sinfo["indices"]
        n_sub = len(idxs)
        # Per-image 5-seed averaged Nav_MAE & Wheel_MAE for paired bootstrap within stratum
        ref_nav_imgs = [float(np.mean([eval_store[s]["pc_hvr"][i]["Nav_MAE_px"] for s in seeds])) for i in idxs]
        ref_head_imgs = [float(np.mean([eval_store[s]["pc_hvr"][i]["Heading_Err_deg"] for s in seeds])) for i in idxs]

        s_out = {
            "title": sinfo["title"],
            "criterion": sinfo["criterion"],
            "n_images": n_sub,
            "gt_curv_mae_mean_px": float(np.mean([img_feats[i]["gt_curv_line_mae_px"] for i in idxs])),
            "gt_any_miss_mean_pct": float(np.mean([img_feats[i]["gt_any_miss_pct"] for i in idxs])),
            "gt_furrow_area_mean_pct": float(np.mean([img_feats[i]["gt_furrow_area_pct"] for i in idxs])),
            "methods": {},
        }
        print(f"\n--- [{skey}] {sinfo['title']} (n={n_sub}, GT curv={s_out['gt_curv_mae_mean_px']:.2f}px, miss={s_out['gt_any_miss_mean_pct']:.2f}%) ---")
        for mk, mlbl in METHODS:
            m_rec = {"label": mlbl}
            for met in METRICS:
                seed_means = [float(np.mean([eval_store[s][mk][i][met] for i in idxs])) for s in seeds]
                m_rec[f"{met}_mean"] = float(np.mean(seed_means))
                m_rec[f"{met}_sd"] = float(np.std(seed_means, ddof=1))
            if mk != "pc_hvr":
                cand_nav_imgs = [float(np.mean([eval_store[s][mk][i]["Nav_MAE_px"] for s in seeds])) for i in idxs]
                cand_head_imgs = [float(np.mean([eval_store[s][mk][i]["Heading_Err_deg"] for s in seeds])) for i in idxs]
                m_rec["p_val_nav_vs_pchvr"] = paired_bootstrap_pvalue(ref_nav_imgs, cand_nav_imgs, seed=primary_seed)
                m_rec["p_val_head_vs_pchvr"] = paired_bootstrap_pvalue(ref_head_imgs, cand_head_imgs, seed=primary_seed)
            else:
                m_rec["p_val_nav_vs_pchvr"] = 1.0
                m_rec["p_val_head_vs_pchvr"] = 1.0

            s_out["methods"][mk] = m_rec
            if mk in ("ransac_ls", "mad_ransac_ls", "moving_median", "cubic_bspline", "pc_hvr"):
                print(
                    f"  {mlbl:24s} | NavMAE={m_rec['Nav_MAE_px_mean']:.3f}±{m_rec['Nav_MAE_px_sd']:.3f} "
                    f"(P95={m_rec['Nav_P95_px_mean']:.2f}) | Head={m_rec['Heading_Err_deg_mean']:.3f}° | "
                    f"Whl>5px={m_rec['Wheel_Outlier_5px_Pct_mean']:.2f}% | Nav>5px={m_rec['Nav_Fail_5px_Pct_mean']:.2f}% | "
                    f"p={m_rec['p_val_nav_vs_pchvr']:.4f}"
                )
            csv_rows.append({
                "Stratum_Key": skey,
                "Stratum_Title": sinfo["title"],
                "N_Images": n_sub,
                "Nav_Method": mlbl,
                "Nav_MAE_px": f"{m_rec['Nav_MAE_px_mean']:.3f} ± {m_rec['Nav_MAE_px_sd']:.3f}",
                "Nav_P95_px": f"{m_rec['Nav_P95_px_mean']:.2f} ± {m_rec['Nav_P95_px_sd']:.2f}",
                "Wheel_MAE_px": f"{m_rec['Wheel_MAE_px_mean']:.3f} ± {m_rec['Wheel_MAE_px_sd']:.3f}",
                "Ctrl_Lat_Err_px": f"{m_rec['Ctrl_Lat_Err_px_mean']:.3f} ± {m_rec['Ctrl_Lat_Err_px_sd']:.3f}",
                "Ctrl_Lat_Err_mm_1500": f"{m_rec['Ctrl_Lat_Err_px_mean']*mm_per_px:.2f} ± {m_rec['Ctrl_Lat_Err_px_sd']*mm_per_px:.2f}",
                "Heading_Err_deg": f"{m_rec['Heading_Err_deg_mean']:.3f} ± {m_rec['Heading_Err_deg_sd']:.3f}",
                "Wheel_Outlier_gt5px_Pct": f"{m_rec['Wheel_Outlier_5px_Pct_mean']:.2f} ± {m_rec['Wheel_Outlier_5px_Pct_sd']:.2f}",
                "Nav_Fail_gt5px_Pct": f"{m_rec['Nav_Fail_5px_Pct_mean']:.2f} ± {m_rec['Nav_Fail_5px_Pct_sd']:.2f}",
                "p_val_NavMAE_vs_PCHVR": f"{m_rec['p_val_nav_vs_pchvr']:.4f}" if mk != "pc_hvr" else "—",
            })
        summary["strata"][skey] = s_out

    # Save master JSON, stratified table CSV, and per-image objective audit CSV
    (out_dir / "exp1_natural_stratification_5seed.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with open(out_dir / "table_S1_natural_occlusion_curvature_stratified_5seed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    per_img_rows = []
    for i, feat in enumerate(img_feats):
        row = {
            "stem": feat["stem"],
            "family_id": feat["family_id"],
            "scene": feat["scene"],
            "gt_curv_line_mae_px": round(feat["gt_curv_line_mae_px"], 4),
            "gt_curv_line_max_px": round(feat["gt_curv_line_max_px"], 3),
            "curv_group": "Curved_ge1px" if feat["gt_curv_line_mae_px"] >= 1.0 else "NearStraight_lt1px",
            "gt_any_miss_pct": round(feat["gt_any_miss_pct"], 2),
            "gt_narrow_furrow_pct": round(feat["gt_narrow_furrow_pct"], 2),
            "gt_furrow_area_pct": round(feat["gt_furrow_area_pct"], 2),
        }
        for mk in ("ransac_ls", "mad_ransac_ls", "moving_median", "cubic_bspline", "pc_hvr"):
            row[f"{mk}_NavMAE_5s"] = round(float(np.mean([eval_store[s][mk][i]["Nav_MAE_px"] for s in seeds])), 4)
            row[f"{mk}_Head_5s"] = round(float(np.mean([eval_store[s][mk][i]["Heading_Err_deg"] for s in seeds])), 4)
        per_img_rows.append(row)
    with open(out_dir / "exp1_test75_per_image_strata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_img_rows[0].keys()))
        w.writeheader()
        w.writerows(per_img_rows)

    print(f"\n[Saved] {out_dir / 'exp1_natural_stratification_5seed.json'}")
    print(f"[Saved] {out_dir / 'table_S1_natural_occlusion_curvature_stratified_5seed.csv'}")
    print(f"[Saved] {out_dir / 'exp1_test75_per_image_strata.csv'}")


if __name__ == "__main__":
    main()
