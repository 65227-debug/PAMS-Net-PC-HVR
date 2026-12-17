#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive Locked Publication Experiment Suite for Navigation-Line Extraction (PC-HVR):
  Exp N-1: 5-Training-Seed Locked Test Comparison (Mean +/- Sample SD + Paired Bootstrap p-values)
           across PAMS-Net (Pure), BiSeNetV2, and DeepLabV3+-R18.
  Exp N-2: Plug-and-Play Synergy across All 10 Segmentation Frontends on Locked Test.
  Exp N-3: Independent Cross-Scene Domain-Shift Navigation Validation
           (Scene_A -> Scene_B [318 unseen images] & Scene_B -> Scene_A [183 unseen images]).
  Exp N-4: Progressive Field Canopy Occlusion & Neighbor-Row Clutter Stress Test (0%, 30%, 50%, 70% dropout).
  Exp N-5: Equal-Condition 5-Seed Component Ablation of PC-HVR across Normal, Occluded, and Cross-Scene Regimes.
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
from typing import Dict, List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.nav_methods import (
    extract_gt_reference_scanlines,
    run_navigation_method,
    evaluate_nav_prediction,
)


MAIN_METHODS = [
    ("ols_line", "OLS Linear Fit"),
    ("hough_line", "Hough Transform"),
    ("theil_sen", "Theil-Sen Robust Line"),
    ("ransac_ls", "RANSAC + LS (CEA 2024)"),
    ("mad_ransac_ls", "MAD-RANSAC (农业工程学报 2026)"),
    ("moving_median", "Sliding-Window Median"),
    ("cubic_bspline", "Regularized cubic polynomial"),
    ("pc_hvr", "PC-HVR (Ours)"),
]

ABLATION_METHODS = [
    ("pc_hvr", "Full PC-HVR (Proposed)"),
    ("pc_hvr_no_corridor", "w/o Viterbi Projective Corridor Isolation"),
    ("pc_hvr_no_vp_pencil", "w/o 4-DoF Shared Vanishing-Point Pencil"),
    ("pc_hvr_no_hampel", "w/o Hampel-Tukey Redescending Gate"),
    ("pc_hvr_no_cobend", "w/o First-Order Co-Bending Ribbon Coupling"),
    ("pc_hvr_rigid_pencil", "w/o Variational Curvature Residual (Rigid Pencil)"),
]

METRIC_KEYS = [
    "Nav_MAE_px",
    "Nav_P95_px",
    "Wheel_MAE_px",
    "Wheel_P95_px",
    "Ridge_MAE_px",
    "Ctrl_Lat_Err_px",
    "Heading_Err_deg",
    "Wheel_Outlier_5px_Pct",
    "Topo_Viol_Pct",
    "Runtime_ms",
]


def load_gt_mask(label_path: str) -> np.ndarray:
    raw = cv2.imread(str(PROJECT_ROOT.parent / label_path), cv2.IMREAD_GRAYSCALE)
    return np.where(raw == 85, 1, np.where(raw == 170, 2, 0)).astype(np.uint8)


def paired_bootstrap_pvalue(better_vals: List[float], base_vals: List[float], *, seed: int, n_boot: int = 2000) -> float:
    """One-sided paired bootstrap p-value testing H1: mean(better_vals) < mean(base_vals) (lower error is better)."""
    diffs = np.asarray(base_vals, dtype=np.float64) - np.asarray(better_vals, dtype=np.float64)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    return float(np.mean(boot_means <= 0.0))


def get_seed_pred_dir(model: str, seed: int, primary_seed: int) -> Path:
    if seed == primary_seed:
        if model == "pams_net_noaux":
            return PROJECT_ROOT / "results" / "04_ablation" / f"pams_net_noaux_s{primary_seed}" / "test_preds"
        return PROJECT_ROOT / "results" / "03_main_scratch" / f"{model}_s{primary_seed}" / "test_preds"
    return PROJECT_ROOT / "results" / "06_nav_5seed_masks" / f"{model}_s{seed}" / "test_preds"


def apply_field_occlusion(mask: np.ndarray, drop_ratio: float, img_idx: int) -> np.ndarray:
    """
    Deterministic agronomic occlusion stress test simulating lodged scallion leaves covering a contiguous
    span of one wheel furrow + adjacent-furrow soil exposure clutter.
    """
    if drop_ratio <= 0.0:
        return mask
    pm = mask.copy()
    span = int(round(408 * drop_ratio))
    # Deterministic start offset and left/right side alternation across images
    rng = np.random.RandomState(1000 + img_idx * 17 + int(drop_ratio * 100))
    y0 = int(rng.randint(80, max(81, 488 - span)))
    y1 = min(488, y0 + span)
    occlude_left = (img_idx % 2 == 0)
    if occlude_left:
        pm[y0:y1, :256] = np.where(pm[y0:y1, :256] == 2, 0, pm[y0:y1, :256])
        cy = min(450, y0 + span // 4)
        pm[cy:min(480, cy + 95), 14:48] = 2
    else:
        pm[y0:y1, 256:] = np.where(pm[y0:y1, 256:] == 2, 0, pm[y0:y1, 256:])
        cy = min(450, y0 + span // 4)
        pm[cy:min(480, cy + 95), 464:498] = 2
    return pm


def eval_pred_dir_methods(
    pred_dir: Path,
    recs: list,
    gts: Dict[str, dict],
    methods: list,
    seed: int,
    drop_ratio: float = 0.0,
) -> Dict[str, Dict[str, list]]:
    out = {m_key: {k: [] for k in METRIC_KEYS} for m_key, _ in methods}
    for idx, r in enumerate(recs):
        gt_ref = gts.get(r["stem"])
        if gt_ref is None:
            continue
        pm = np.load(pred_dir / f"{r['stem']}.npy")
        if drop_ratio > 0.0:
            pm = apply_field_occlusion(pm, drop_ratio=drop_ratio, img_idx=idx)
        for m_key, _ in methods:
            pred_nav = run_navigation_method(pm, m_key, seed=seed)
            ev = evaluate_nav_prediction(pred_nav, gt_ref)
            for k in METRIC_KEYS:
                out[m_key][k].append(ev[k])
    return out


def summarize_5seed_runs(seed_runs: List[Dict[str, Dict[str, list]]], methods: list, *, primary_seed: int, ref_key: str = "pc_hvr") -> dict:
    summary = {}
    ref_per_img_5s = {
        k: np.mean([sr[ref_key][k] for sr in seed_runs], axis=0).tolist()
        for k in METRIC_KEYS
    }
    for m_key, m_label in methods:
        m_dict = {"label": m_label}
        for k in METRIC_KEYS:
            seed_means = [float(np.mean(sr[m_key][k])) for sr in seed_runs]
            m_dict[f"{k}_mean"] = float(np.mean(seed_means))
            m_dict[f"{k}_sd"] = float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0
            m_dict[f"{k}_seeds"] = [round(v, 4) for v in seed_means]
        if m_key != ref_key:
            cand_per_img_5s = np.mean([sr[m_key]["Nav_MAE_px"] for sr in seed_runs], axis=0).tolist()
            cand_wheel_5s = np.mean([sr[m_key]["Wheel_MAE_px"] for sr in seed_runs], axis=0).tolist()
            m_dict["p_val_vs_pchvr_nav"] = paired_bootstrap_pvalue(ref_per_img_5s["Nav_MAE_px"], cand_per_img_5s, seed=primary_seed)
            m_dict["p_val_vs_pchvr_wheel"] = paired_bootstrap_pvalue(ref_per_img_5s["Wheel_MAE_px"], cand_wheel_5s, seed=primary_seed)
        else:
            m_dict["p_val_vs_pchvr_nav"] = 1.0
            m_dict["p_val_vs_pchvr_wheel"] = 1.0
        summary[m_key] = m_dict
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs=5, type=int, required=True, help="List the primary run first.")
    args = parser.parse_args()
    seeds = args.seeds
    if len(set(seeds)) != len(seeds):
        parser.error("Supply five distinct seeds.")
    primary_seed = seeds[0]

    out_dir = PROJECT_ROOT / "paper_tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Warm up basis cache
    dummy = np.zeros((512, 512), dtype=np.uint8)
    dummy[:, 240:272] = 1
    dummy[:, 180:205] = 2
    dummy[:, 305:330] = 2
    run_navigation_method(dummy, "pc_hvr", seed=primary_seed)

    splits = json.loads((PROJECT_ROOT / "data_manifests" / "main_split.json").read_text(encoding="utf-8"))
    test_recs = splits["test"]
    gts_test = {r["stem"]: extract_gt_reference_scanlines(load_gt_mask(r["label_path"])) for r in test_recs}

    # Nominal physical scale in control zone y in [260, 440] (1500 mm agronomic inter-furrow track gauge, uncalibrated)
    ctrl_gauges_px = []
    for r in test_recs:
        g = gts_test[r["stem"]]
        if g is not None:
            cm = g["valid_both"] & (g["ys"] >= 260) & (g["ys"] <= 440)
            if int(cm.sum()) >= 5:
                ctrl_gauges_px.append(float(np.mean(g["xr"][cm] - g["xl"][cm])))
    mean_ctrl_gauge_px = float(np.mean(ctrl_gauges_px))
    mm_per_px_ctrl = 1500.0 / mean_ctrl_gauge_px
    print(f"[Scale Calibration] Control-zone wheel-furrow gauge = {mean_ctrl_gauge_px:.2f} px (~1500 mm nominal) => {mm_per_px_ctrl:.3f} mm/px")

    # =====================================================================
    # EXP N-1: 5-Training-Seed Locked Test Benchmark (PAMS-Net Pure, BiSeNetV2, DeepLabV3+-R18)
    # =====================================================================
    print("\n[Exp N-1] Running 5-Training-Seed Locked Test Navigation Comparison...")
    exp_n1 = {}
    for fe_model, fe_title in [
        ("pams_net_noaux", "PAMS-Net (Pure)"),
        ("bisenetv2", "BiSeNetV2"),
        ("deeplabv3p_r18", "DeepLabV3+-R18"),
    ]:
        seed_runs = []
        for s in seeds:
            pdir = get_seed_pred_dir(fe_model, s, primary_seed)
            seed_runs.append(eval_pred_dir_methods(pdir, test_recs, gts_test, MAIN_METHODS, seed=s))
        exp_n1[fe_model] = summarize_5seed_runs(seed_runs, MAIN_METHODS, primary_seed=primary_seed, ref_key="pc_hvr")
        print(f"  --- Frontend: {fe_title} (5 Seeds) ---")
        for m_key, _ in MAIN_METHODS:
            d = exp_n1[fe_model][m_key]
            print(
                f"    {d['label']:28s} | NavMAE={d['Nav_MAE_px_mean']:.3f}±{d['Nav_MAE_px_sd']:.3f} px "
                f"(P95={d['Nav_P95_px_mean']:.2f}) | WheelMAE={d['Wheel_MAE_px_mean']:.3f}±{d['Wheel_MAE_px_sd']:.3f} px | "
                f"Ctrl={d['Ctrl_Lat_Err_px_mean']:.3f} px ({d['Ctrl_Lat_Err_px_mean']*mm_per_px_ctrl:.2f} mm) | "
                f"Head={d['Heading_Err_deg_mean']:.3f}° | Out>5px={d['Wheel_Outlier_5px_Pct_mean']:.2f}% | "
                f"p={d['p_val_vs_pchvr_nav']:.4f} | {d['Runtime_ms_mean']:.2f}ms"
            )

    # =====================================================================
    # EXP N-2: Plug-and-Play Compatibility Across All 11 Segmentation Frontends (Test)
    # =====================================================================
    print("\n[Exp N-2] Evaluating Across All 11 Segmentation Frontends (Locked Test)...")
    frontends_all = [
        ("deeplabv3p_mbv2", PROJECT_ROOT / f"results/03_main_scratch/deeplabv3p_mbv2_s{primary_seed}/test_preds"),
        ("segformer_b0", PROJECT_ROOT / f"results/03_main_scratch/segformer_b0_s{primary_seed}/test_preds"),
        ("pidnet_s", PROJECT_ROOT / f"results/03_main_scratch/pidnet_s_s{primary_seed}/test_preds"),
        ("deeplabv3p_r18", PROJECT_ROOT / f"results/03_main_scratch/deeplabv3p_r18_s{primary_seed}/test_preds"),
        ("fpn_r18", PROJECT_ROOT / f"results/03_main_scratch/fpn_r18_s{primary_seed}/test_preds"),
        ("unet_r18", PROJECT_ROOT / f"results/03_main_scratch/unet_r18_s{primary_seed}/test_preds"),
        ("bisenetv2", PROJECT_ROOT / f"results/03_main_scratch/bisenetv2_s{primary_seed}/test_preds"),
        ("unet_lite", PROJECT_ROOT / f"results/03_main_scratch/unet_lite_s{primary_seed}/test_preds"),
        ("pams_net", PROJECT_ROOT / f"results/03_main_scratch/pams_net_s{primary_seed}/test_preds"),
        ("pams_net_noaux", PROJECT_ROOT / f"results/04_ablation/pams_net_noaux_s{primary_seed}/test_preds"),
        ("pams_net_pretrained", PROJECT_ROOT / f"results/03b_pretrained/pams_net_pre_s{primary_seed}/test_preds"),
    ]
    exp_n2 = {}
    for fe_name, pdir in frontends_all:
        ev_run = eval_pred_dir_methods(pdir, test_recs, gts_test, MAIN_METHODS, seed=primary_seed)
        exp_n2[fe_name] = {
            m_key: {k: float(np.mean(ev_run[m_key][k])) for k in METRIC_KEYS}
            for m_key, _ in MAIN_METHODS
        }
        print(
            f"  {fe_name:20s} | RANSAC={exp_n2[fe_name]['ransac_ls']['Nav_MAE_px']:.3f} | "
            f"MAD-RANSAC={exp_n2[fe_name]['mad_ransac_ls']['Nav_MAE_px']:.3f} | "
            f"MovMed={exp_n2[fe_name]['moving_median']['Nav_MAE_px']:.3f} | "
            f"BSpline={exp_n2[fe_name]['cubic_bspline']['Nav_MAE_px']:.3f} | "
            f"PC-HVR={exp_n2[fe_name]['pc_hvr']['Nav_MAE_px']:.3f}"
        )

    # =====================================================================
    # EXP N-3: Independent Cross-Scene Domain-Shift Navigation Validation (318 Scene_B + 183 Scene_A)
    # =====================================================================
    print("\n[Exp N-3] Running Independent Cross-Scene Domain-Shift Navigation Validation...")
    cs_splits = json.loads((PROJECT_ROOT / "data_manifests" / "cross_scene_splits.json").read_text(encoding="utf-8"))
    exp_n3 = {}
    for direction in ["Scene_A_to_Scene_B", "Scene_B_to_Scene_A"]:
        cs_recs = cs_splits[direction]["test_target"]
        gts_cs = {r["stem"]: extract_gt_reference_scanlines(load_gt_mask(r["label_path"])) for r in cs_recs}
        exp_n3[direction] = {}
        print(f"  === {direction} (N={len(cs_recs)} unseen images) ===")
        for fe_m in ["unet_lite", "deeplabv3p_r18", "pams_net_noaux", "pams_net"]:
            pdir = PROJECT_ROOT / "results" / "05_cross_scene" / direction / f"{fe_m}_s{primary_seed}" / "test_preds"
            ev_run = eval_pred_dir_methods(pdir, cs_recs, gts_cs, MAIN_METHODS, seed=primary_seed)
            exp_n3[direction][fe_m] = {
                m_key: {k: float(np.mean(ev_run[m_key][k])) for k in METRIC_KEYS}
                for m_key, _ in MAIN_METHODS
            }
            # Also paired bootstrap p-value of PC-HVR vs RANSAC & MovingMedian on Cross-Scene!
            for m_key, _ in MAIN_METHODS:
                if m_key != "pc_hvr":
                    exp_n3[direction][fe_m][m_key]["p_val_vs_pchvr"] = paired_bootstrap_pvalue(
                        ev_run["pc_hvr"]["Nav_MAE_px"], ev_run[m_key]["Nav_MAE_px"], seed=primary_seed
                    )
            print(
                f"    {fe_m:16s} | OLS={exp_n3[direction][fe_m]['ols_line']['Nav_MAE_px']:6.3f} | "
                f"RANSAC={exp_n3[direction][fe_m]['ransac_ls']['Nav_MAE_px']:6.3f} | "
                f"MAD-RANSAC={exp_n3[direction][fe_m]['mad_ransac_ls']['Nav_MAE_px']:6.3f} | "
                f"MovMed={exp_n3[direction][fe_m]['moving_median']['Nav_MAE_px']:6.3f} | "
                f"BSpline={exp_n3[direction][fe_m]['cubic_bspline']['Nav_MAE_px']:6.3f} | "
                f"PC-HVR={exp_n3[direction][fe_m]['pc_hvr']['Nav_MAE_px']:6.3f} "
                f"(P95={exp_n3[direction][fe_m]['pc_hvr']['Nav_P95_px']:5.2f})"
            )

    # =====================================================================
    # EXP N-4: Field Canopy Occlusion & Clutter Stress Test (5 Seeds on PAMS-Net Pure Test)
    # =====================================================================
    print("\n[Exp N-4] Running Progressive Field Canopy Occlusion Stress Test (0%, 30%, 50%, 70%)...")
    exp_n4 = {}
    for drop in [0.0, 0.30, 0.50, 0.70]:
        tag = f"drop_{int(drop*100)}pct"
        seed_runs = []
        for s in seeds:
            pdir = get_seed_pred_dir("pams_net_noaux", s, primary_seed)
            seed_runs.append(eval_pred_dir_methods(pdir, test_recs, gts_test, MAIN_METHODS, seed=s, drop_ratio=drop))
        exp_n4[tag] = summarize_5seed_runs(seed_runs, MAIN_METHODS, primary_seed=primary_seed, ref_key="pc_hvr")
        print(f"  --- Occlusion Ratio: {int(drop*100)}% (5 Seeds) ---")
        for m_key in ["ransac_ls", "mad_ransac_ls", "moving_median", "cubic_bspline", "pc_hvr"]:
            d = exp_n4[tag][m_key]
            print(
                f"    {d['label']:28s} | NavMAE={d['Nav_MAE_px_mean']:6.3f}±{d['Nav_MAE_px_sd']:.3f} "
                f"(P95={d['Nav_P95_px_mean']:6.2f}) | WheelMAE={d['Wheel_MAE_px_mean']:6.3f} | "
                f"Head={d['Heading_Err_deg_mean']:5.3f}°"
            )

    # =====================================================================
    # EXP N-5: Equal-Condition 5-Seed Component Ablation of PC-HVR
    # =====================================================================
    print("\n[Exp N-5] Running Equal-Condition 5-Seed Component Ablation of PC-HVR...")
    abl_clean_runs = []
    abl_occ50_runs = []
    abl_occ70_runs = []
    for s in seeds:
        pdir = get_seed_pred_dir("pams_net_noaux", s, primary_seed)
        abl_clean_runs.append(eval_pred_dir_methods(pdir, test_recs, gts_test, ABLATION_METHODS, seed=s, drop_ratio=0.0))
        abl_occ50_runs.append(eval_pred_dir_methods(pdir, test_recs, gts_test, ABLATION_METHODS, seed=s, drop_ratio=0.50))
        abl_occ70_runs.append(eval_pred_dir_methods(pdir, test_recs, gts_test, ABLATION_METHODS, seed=s, drop_ratio=0.70))

    # Also evaluate ablation on Cross-Scene B->A (dense canopy shadow domain shift with neighbor-row clutter)
    cs_ba_recs = cs_splits["Scene_B_to_Scene_A"]["test_target"]
    gts_cs_ba = {r["stem"]: extract_gt_reference_scanlines(load_gt_mask(r["label_path"])) for r in cs_ba_recs}
    cs_ba_pdir = PROJECT_ROOT / f"results/05_cross_scene/Scene_B_to_Scene_A/deeplabv3p_r18_s{primary_seed}/test_preds"
    abl_cs_ba_raw = eval_pred_dir_methods(cs_ba_pdir, cs_ba_recs, gts_cs_ba, ABLATION_METHODS, seed=primary_seed, drop_ratio=0.0)
    abl_cs_ba = {
        m_key: {k: float(np.mean(abl_cs_ba_raw[m_key][k])) for k in METRIC_KEYS}
        for m_key, _ in ABLATION_METHODS
    }

    exp_n5 = {
        "clean_5seed": summarize_5seed_runs(abl_clean_runs, ABLATION_METHODS, primary_seed=primary_seed, ref_key="pc_hvr"),
        "occluded_50pct_5seed": summarize_5seed_runs(abl_occ50_runs, ABLATION_METHODS, primary_seed=primary_seed, ref_key="pc_hvr"),
        "occluded_70pct_5seed": summarize_5seed_runs(abl_occ70_runs, ABLATION_METHODS, primary_seed=primary_seed, ref_key="pc_hvr"),
        "cross_scene_B2A_dlv3p": abl_cs_ba,
    }
    print("  --- PC-HVR Ablation Summary ---")
    for m_key, m_label in ABLATION_METHODS:
        dc = exp_n5["clean_5seed"][m_key]
        do50 = exp_n5["occluded_50pct_5seed"][m_key]
        do70 = exp_n5["occluded_70pct_5seed"][m_key]
        dcs = exp_n5["cross_scene_B2A_dlv3p"][m_key]
        print(
            f"    {m_label:50s} | Clean={dc['Nav_MAE_px_mean']:.3f}±{dc['Nav_MAE_px_sd']:.3f} | "
            f"Occ50%={do50['Nav_MAE_px_mean']:.3f}±{do50['Nav_MAE_px_sd']:.3f} | "
            f"Occ70%={do70['Nav_MAE_px_mean']:.3f}±{do70['Nav_MAE_px_sd']:.3f} | "
            f"CrossScene(B->A)={dcs['Nav_MAE_px']:.3f}"
        )

    # =====================================================================
    # Export CSV Tables & Master JSON
    # =====================================================================
    master = {
        "scale_calibration": {
            "mean_ctrl_gauge_px": mean_ctrl_gauge_px,
            "assumed_gauge_mm": 1500.0,
            "mm_per_px_ctrl": mm_per_px_ctrl,
        },
        "exp_n1_main_5seed": exp_n1,
        "exp_n2_all_frontends": exp_n2,
        "exp_n3_cross_scene": exp_n3,
        "exp_n4_occlusion_5seed": exp_n4,
        "exp_n5_ablation": exp_n5,
    }
    (out_dir / "all_nav_results_5seed.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    # Table 8: Main 5-Seed Navigation Benchmark CSV
    t8_rows = []
    for fe_m, fe_title in [("pams_net_noaux", "PAMS-Net (Pure)"), ("bisenetv2", "BiSeNetV2"), ("deeplabv3p_r18", "DeepLabV3+-R18")]:
        for m_key, _ in MAIN_METHODS:
            d = exp_n1[fe_m][m_key]
            t8_rows.append({
                "Seg_Frontend": fe_title,
                "Nav_Method": d["label"],
                "Nav_MAE_px": f"{d['Nav_MAE_px_mean']:.3f} ± {d['Nav_MAE_px_sd']:.3f}",
                "Nav_P95_px": f"{d['Nav_P95_px_mean']:.2f} ± {d['Nav_P95_px_sd']:.2f}",
                "Wheel_MAE_px": f"{d['Wheel_MAE_px_mean']:.3f} ± {d['Wheel_MAE_px_sd']:.3f}",
                "Wheel_P95_px": f"{d['Wheel_P95_px_mean']:.2f} ± {d['Wheel_P95_px_sd']:.2f}",
                "Ctrl_Lat_Err_px": f"{d['Ctrl_Lat_Err_px_mean']:.3f} ± {d['Ctrl_Lat_Err_px_sd']:.3f}",
                "Ctrl_Lat_Err_mm": f"{d['Ctrl_Lat_Err_px_mean']*mm_per_px_ctrl:.2f} ± {d['Ctrl_Lat_Err_px_sd']*mm_per_px_ctrl:.2f}",
                "Heading_Err_deg": f"{d['Heading_Err_deg_mean']:.3f} ± {d['Heading_Err_deg_sd']:.3f}",
                "Outlier_gt5px_Pct": f"{d['Wheel_Outlier_5px_Pct_mean']:.2f} ± {d['Wheel_Outlier_5px_Pct_sd']:.2f}",
                "Runtime_ms": f"{d['Runtime_ms_mean']:.2f}",
                "p_value_vs_PCHVR": f"{d['p_val_vs_pchvr_nav']:.4f}",
            })
    with open(out_dir / "table8_nav_main_5seed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t8_rows[0].keys()))
        w.writeheader()
        w.writerows(t8_rows)

    # Table 9: Cross-Scene & Progressive Occlusion Stress CSV
    t9_rows = []
    for direction in ["Scene_A_to_Scene_B", "Scene_B_to_Scene_A"]:
        for fe_m in ["unet_lite", "deeplabv3p_r18", "pams_net_noaux", "pams_net"]:
            for m_key, m_label in MAIN_METHODS:
                d = exp_n3[direction][fe_m][m_key]
                t9_rows.append({
                    "Scenario": f"CrossScene_{direction}_{fe_m}",
                    "Nav_Method": m_label,
                    "Nav_MAE_px": f"{d['Nav_MAE_px']:.3f}",
                    "Nav_P95_px": f"{d['Nav_P95_px']:.2f}",
                    "Wheel_MAE_px": f"{d['Wheel_MAE_px']:.3f}",
                    "Ctrl_Lat_Err_px": f"{d['Ctrl_Lat_Err_px']:.3f}",
                    "Heading_Err_deg": f"{d['Heading_Err_deg']:.3f}",
                    "Outlier_gt5px_Pct": f"{d['Wheel_Outlier_5px_Pct']:.2f}",
                })
    for drop in [0.0, 0.30, 0.50, 0.70]:
        tag = f"drop_{int(drop*100)}pct"
        for m_key, m_label in MAIN_METHODS:
            d = exp_n4[tag][m_key]
            t9_rows.append({
                "Scenario": f"Occlusion_{int(drop*100)}pct_5seed",
                "Nav_Method": m_label,
                "Nav_MAE_px": f"{d['Nav_MAE_px_mean']:.3f} ± {d['Nav_MAE_px_sd']:.3f}",
                "Nav_P95_px": f"{d['Nav_P95_px_mean']:.2f} ± {d['Nav_P95_px_sd']:.2f}",
                "Wheel_MAE_px": f"{d['Wheel_MAE_px_mean']:.3f} ± {d['Wheel_MAE_px_sd']:.3f}",
                "Ctrl_Lat_Err_px": f"{d['Ctrl_Lat_Err_px_mean']:.3f} ± {d['Ctrl_Lat_Err_px_sd']:.3f}",
                "Heading_Err_deg": f"{d['Heading_Err_deg_mean']:.3f} ± {d['Heading_Err_deg_sd']:.3f}",
                "Outlier_gt5px_Pct": f"{d['Wheel_Outlier_5px_Pct_mean']:.2f} ± {d['Wheel_Outlier_5px_Pct_sd']:.2f}",
            })
    with open(out_dir / "table9_nav_cross_scene_and_occlusion.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t9_rows[0].keys()))
        w.writeheader()
        w.writerows(t9_rows)

    # Table 10: PC-HVR Component Ablation CSV
    t10_rows = []
    for m_key, m_label in ABLATION_METHODS:
        dc = exp_n5["clean_5seed"][m_key]
        do50 = exp_n5["occluded_50pct_5seed"][m_key]
        do70 = exp_n5["occluded_70pct_5seed"][m_key]
        dcs = exp_n5["cross_scene_B2A_dlv3p"][m_key]
        t10_rows.append({
            "Variant": m_label,
            "Clean_Nav_MAE_px": f"{dc['Nav_MAE_px_mean']:.3f} ± {dc['Nav_MAE_px_sd']:.3f}",
            "Clean_Heading_deg": f"{dc['Heading_Err_deg_mean']:.3f} ± {dc['Heading_Err_deg_sd']:.3f}",
            "Occ50_Nav_MAE_px": f"{do50['Nav_MAE_px_mean']:.3f} ± {do50['Nav_MAE_px_sd']:.3f}",
            "Occ70_Nav_MAE_px": f"{do70['Nav_MAE_px_mean']:.3f} ± {do70['Nav_MAE_px_sd']:.3f}",
            "Occ70_Wheel_MAE_px": f"{do70['Wheel_MAE_px_mean']:.3f} ± {do70['Wheel_MAE_px_sd']:.3f}",
            "CrossScene_B2A_Nav_MAE_px": f"{dcs['Nav_MAE_px']:.3f}",
            "CrossScene_B2A_Wheel_MAE_px": f"{dcs['Wheel_MAE_px']:.3f}",
        })
    with open(out_dir / "table10_nav_ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t10_rows[0].keys()))
        w.writeheader()
        w.writerows(t10_rows)

    print(f"\n[All Done] Exported all_nav_results_5seed.json + Tables 8, 9, 10 to {out_dir}")


if __name__ == "__main__":
    main()
