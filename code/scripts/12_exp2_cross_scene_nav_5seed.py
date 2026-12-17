#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Supplementary Experiment 2:
Upgrades Table 6 (Cross-Scene Domain-Shift Navigation, EXP N-3) and Table 7 (Cross-Scene B->A
Column of PC-HVR Component Ablation, EXP N-5) from single-seed to full 5-seed
Mean +/- Sample SD + 2,000-resample paired bootstrap p-values across BOTH directions
(Scene_B_to_Scene_A [N=183] and Scene_A_to_Scene_B [N=318]) and all 4 frontends
(unet_lite, deeplabv3p_r18, pams_net_noaux, pams_net).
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
    ("mad_ransac_ls", "MAD-RANSAC (2026)"),
    ("moving_median", "Sliding-Window Median"),
    ("cubic_bspline", "Regularized cubic polynomial"),
    ("pc_hvr", "PC-HVR (Ours)"),
]

ABLATION_METHODS = [
    ("pc_hvr", "Full PC-HVR (Proposed)"),
    ("pc_hvr_no_corridor", "w/o Viterbi Corridor Isolation"),
    ("pc_hvr_no_vp_pencil", "w/o 4-DoF Shared-VP Pencil"),
    ("pc_hvr_no_hampel", "w/o Hampel-Tukey Gate"),
    ("pc_hvr_no_cobend", "w/o Co-Bending Coupling"),
    ("pc_hvr_rigid_pencil", "w/o Curvature Residual (Rigid Pencil)"),
]

METRIC_KEYS = [
    "Nav_MAE_px",
    "Nav_P95_px",
    "Wheel_MAE_px",
    "Wheel_P95_px",
    "Ctrl_Lat_Err_px",
    "Heading_Err_deg",
    "Wheel_Outlier_5px_Pct",
    "Nav_Fail_5px_Pct",
    "Runtime_ms",
]


def load_gt_mask(label_path: str) -> np.ndarray:
    raw = cv2.imread(str(PROJECT_ROOT.parent / label_path), cv2.IMREAD_GRAYSCALE)
    return np.where(raw == 85, 1, np.where(raw == 170, 2, 0)).astype(np.uint8)


def get_cs_pred_dir(direction: str, model: str, seed: int, primary_seed: int) -> Path:
    if seed == primary_seed:
        return PROJECT_ROOT / "results" / "05_cross_scene" / direction / f"{model}_s{primary_seed}" / "test_preds"
    return PROJECT_ROOT / "results" / "07_cross_scene_5seed_masks" / direction / f"{model}_s{seed}" / "test_preds"


def paired_bootstrap_pvalue(better_vals: List[float], base_vals: List[float], *, seed: int, n_boot: int = 2000) -> float:
    diffs = np.asarray(base_vals, dtype=np.float64) - np.asarray(better_vals, dtype=np.float64)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    return float(np.mean(boot_means <= 0.0))


def eval_dir_methods(pred_dir: Path, recs: list, gts: Dict[str, dict], methods: list, seed: int) -> Dict[str, Dict[str, list]]:
    out = {mk: {k: [] for k in METRIC_KEYS} for mk, _ in methods}
    for r in recs:
        gt_ref = gts.get(r["stem"])
        if gt_ref is None:
            continue
        pm = np.load(pred_dir / f"{r['stem']}.npy")
        vb = gt_ref["valid_both"]
        for mk, _ in methods:
            pnav = run_navigation_method(pm, mk, seed=seed)
            ev = evaluate_nav_prediction(pnav, gt_ref)
            nav_err_vec = np.abs(pnav["x_nav"][vb] - gt_ref["x_nav"][vb])
            ev["Nav_Fail_5px_Pct"] = float(np.mean(nav_err_vec > 5.0) * 100.0)
            for k in METRIC_KEYS:
                out[mk][k].append(ev[k])
    return out


def summarize_5seed(seed_runs: List[Dict[str, Dict[str, list]]], methods: list, *, primary_seed: int, ref_key: str = "pc_hvr") -> dict:
    summary = {}
    ref_per_img_5s = {
        k: np.mean([sr[ref_key][k] for sr in seed_runs], axis=0).tolist()
        for k in ("Nav_MAE_px", "Wheel_MAE_px", "Heading_Err_deg")
    }
    for mk, mlbl in methods:
        m_dict = {"label": mlbl}
        for k in METRIC_KEYS:
            seed_means = [float(np.mean(sr[mk][k])) for sr in seed_runs]
            m_dict[f"{k}_mean"] = float(np.mean(seed_means))
            m_dict[f"{k}_sd"] = float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0
            m_dict[f"{k}_seeds"] = [round(v, 4) for v in seed_means]
        if mk != ref_key:
            cand_nav = np.mean([sr[mk]["Nav_MAE_px"] for sr in seed_runs], axis=0).tolist()
            cand_whl = np.mean([sr[mk]["Wheel_MAE_px"] for sr in seed_runs], axis=0).tolist()
            m_dict["p_val_vs_pchvr_nav"] = paired_bootstrap_pvalue(ref_per_img_5s["Nav_MAE_px"], cand_nav, seed=primary_seed)
            m_dict["p_val_vs_pchvr_wheel"] = paired_bootstrap_pvalue(ref_per_img_5s["Wheel_MAE_px"], cand_whl, seed=primary_seed)
        else:
            m_dict["p_val_vs_pchvr_nav"] = 1.0
            m_dict["p_val_vs_pchvr_wheel"] = 1.0
        summary[mk] = m_dict
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs=5, type=int, required=True, help="List the primary run first.")
    args = parser.parse_args()
    seeds = args.seeds
    if len(set(seeds)) != len(seeds):
        parser.error("Supply five distinct seeds.")
    primary_seed = seeds[0]

    out_supp = PROJECT_ROOT / "paper_tables" / "supplementary_exp"
    out_supp.mkdir(parents=True, exist_ok=True)
    master_path = PROJECT_ROOT / "paper_tables" / "all_nav_results_5seed.json"
    master = json.loads(master_path.read_text(encoding="utf-8"))

    # Warm up basis cache
    dummy = np.zeros((512, 512), dtype=np.uint8)
    dummy[:, 240:272] = 1; dummy[:, 180:205] = 2; dummy[:, 305:330] = 2
    run_navigation_method(dummy, "pc_hvr", seed=primary_seed)

    cs_splits = json.loads((PROJECT_ROOT / "data_manifests/cross_scene_splits.json").read_text(encoding="utf-8"))

    # =====================================================================
    # 1. EXP N-3 UPGRADED TO FULL 5-SEED ACROSS BOTH DIRECTIONS
    # =====================================================================
    print("=== SUPPLEMENTARY EXP 2: 5-SEED CROSS-SCENE NAVIGATION (EXP N-3) ===")
    exp_n3_5seed = {}
    for direction in ["Scene_B_to_Scene_A", "Scene_A_to_Scene_B"]:
        recs = cs_splits[direction]["test_target"]
        gts = {r["stem"]: extract_gt_reference_scanlines(load_gt_mask(r["label_path"])) for r in recs}
        exp_n3_5seed[direction] = {}
        print(f"\n--- {direction} (N={len(recs)} unseen target images, 5 Seeds) ---")
        for fe_m in ["unet_lite", "deeplabv3p_r18", "pams_net_noaux", "pams_net"]:
            seed_runs = []
            for s in seeds:
                pdir = get_cs_pred_dir(direction, fe_m, s, primary_seed)
                assert pdir.exists(), f"Missing cross-scene predictions: {pdir}"
                seed_runs.append(eval_dir_methods(pdir, recs, gts, MAIN_METHODS, seed=s))
            exp_n3_5seed[direction][fe_m] = summarize_5seed(seed_runs, MAIN_METHODS, primary_seed=primary_seed, ref_key="pc_hvr")
            d = exp_n3_5seed[direction][fe_m]
            print(
                f"  {fe_m:15s} | OLS={d['ols_line']['Nav_MAE_px_mean']:5.2f}±{d['ols_line']['Nav_MAE_px_sd']:.2f} | "
                f"RANSAC={d['ransac_ls']['Nav_MAE_px_mean']:5.3f}±{d['ransac_ls']['Nav_MAE_px_sd']:.3f} | "
                f"MAD={d['mad_ransac_ls']['Nav_MAE_px_mean']:5.3f}±{d['mad_ransac_ls']['Nav_MAE_px_sd']:.3f} | "
                f"Med={d['moving_median']['Nav_MAE_px_mean']:5.2f}±{d['moving_median']['Nav_MAE_px_sd']:.2f} | "
                f"BSp={d['cubic_bspline']['Nav_MAE_px_mean']:5.2f}±{d['cubic_bspline']['Nav_MAE_px_sd']:.2f} | "
                f"PC-HVR={d['pc_hvr']['Nav_MAE_px_mean']:5.3f}±{d['pc_hvr']['Nav_MAE_px_sd']:.3f} "
                f"(P95={d['pc_hvr']['Nav_P95_px_mean']:.2f}, p_vs_RAN={d['ransac_ls']['p_val_vs_pchvr_nav']:.4f})"
            )

    # =====================================================================
    # 2. EXP N-5 CROSS-SCENE B->A ABLATION UPGRADED TO FULL 5-SEED
    # =====================================================================
    print("\n=== SUPPLEMENTARY EXP 2: 5-SEED CROSS-SCENE B->A ABLATION (TABLE 7) ===")
    b2a_recs = cs_splits["Scene_B_to_Scene_A"]["test_target"]
    gts_b2a = {r["stem"]: extract_gt_reference_scanlines(load_gt_mask(r["label_path"])) for r in b2a_recs}

    abl_cs_5seed_by_fe = {}
    for fe_m in ["deeplabv3p_r18", "pams_net_noaux"]:
        seed_runs = []
        for s in seeds:
            pdir = get_cs_pred_dir("Scene_B_to_Scene_A", fe_m, s, primary_seed)
            seed_runs.append(eval_dir_methods(pdir, b2a_recs, gts_b2a, ABLATION_METHODS, seed=s))
        abl_cs_5seed_by_fe[fe_m] = summarize_5seed(seed_runs, ABLATION_METHODS, primary_seed=primary_seed, ref_key="pc_hvr")
        print(f"\n--- Cross-Scene B->A Ablation (Frontend: {fe_m}, 5 Seeds) ---")
        for mk, mlbl in ABLATION_METHODS:
            dm = abl_cs_5seed_by_fe[fe_m][mk]
            print(
                f"  {mlbl:42s} | NavMAE={dm['Nav_MAE_px_mean']:.3f}±{dm['Nav_MAE_px_sd']:.3f} "
                f"(P95={dm['Nav_P95_px_mean']:.2f}) | WheelMAE={dm['Wheel_MAE_px_mean']:.3f}±{dm['Wheel_MAE_px_sd']:.3f} | "
                f"Head={dm['Heading_Err_deg_mean']:.3f}° | p={dm['p_val_vs_pchvr_nav']:.4f}"
            )

    # =====================================================================
    # 3. SAVE SUPPLEMENTARY JSON/CSVs & SYNC MASTER JSON/TABLE 9/TABLE 10
    # =====================================================================
    exp2_out = {
        "seeds": seeds,
        "exp_n3_cross_scene_5seed": exp_n3_5seed,
        "exp_n5_ablation_cross_scene_B2A_5seed": abl_cs_5seed_by_fe,
    }
    (out_supp / "exp2_cross_scene_nav_5seed_full.json").write_text(
        json.dumps(exp2_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Also update master JSON cleanly (keeping the first seed intact and adding 5-seed authoritative keys)
    master["exp_n3_cross_scene_5seed"] = exp_n3_5seed
    master["exp_n5_ablation"]["cross_scene_B2A_dlv3p_5seed"] = abl_cs_5seed_by_fe["deeplabv3p_r18"]
    master["exp_n5_ablation"]["cross_scene_B2A_pams_pure_5seed"] = abl_cs_5seed_by_fe["pams_net_noaux"]
    master_path.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export updated Table 6 CSV (Full 5-seed Cross-Scene + Full 5-seed Occlusion)
    occ_n = master["exp_n4_occlusion_5seed"]
    t6_rows = []
    cs_display_spec = [
        ("Cross-Scene B→A (UNet-Lite, N=183, 5 Seeds)", "Scene_B_to_Scene_A", "unet_lite"),
        ("Cross-Scene B→A (DeepLabV3+-R18, N=183, 5 Seeds)", "Scene_B_to_Scene_A", "deeplabv3p_r18"),
        ("Cross-Scene B→A (PAMS-Net Pure, N=183, 5 Seeds)", "Scene_B_to_Scene_A", "pams_net_noaux"),
        ("Cross-Scene B→A (PAMS-Net +AuxReg, N=183, 5 Seeds)", "Scene_B_to_Scene_A", "pams_net"),
        ("Cross-Scene A→B (UNet-Lite, N=318, 5 Seeds)", "Scene_A_to_Scene_B", "unet_lite"),
        ("Cross-Scene A→B (DeepLabV3+-R18, N=318, 5 Seeds)", "Scene_A_to_Scene_B", "deeplabv3p_r18"),
        ("Cross-Scene A→B (PAMS-Net Pure, N=318, 5 Seeds)", "Scene_A_to_Scene_B", "pams_net_noaux"),
        ("Cross-Scene A→B (PAMS-Net +AuxReg, N=318, 5 Seeds)", "Scene_A_to_Scene_B", "pams_net"),
    ]
    for lbl, direction, fe in cs_display_spec:
        d = exp_n3_5seed[direction][fe]
        best_base = min(d[k]["Nav_MAE_px_mean"] for k in ("ols_line", "ransac_ls", "mad_ransac_ls", "moving_median", "cubic_bspline"))
        our = d["pc_hvr"]["Nav_MAE_px_mean"]
        red = (best_base - our) / best_base * 100.0
        t6_rows.append({
            "Scenario": lbl,
            "OLS_px": f"{d['ols_line']['Nav_MAE_px_mean']:.3f} ± {d['ols_line']['Nav_MAE_px_sd']:.3f}",
            "RANSAC_LS_px": f"{d['ransac_ls']['Nav_MAE_px_mean']:.3f} ± {d['ransac_ls']['Nav_MAE_px_sd']:.3f}",
            "MAD_RANSAC_2026_px": f"{d['mad_ransac_ls']['Nav_MAE_px_mean']:.3f} ± {d['mad_ransac_ls']['Nav_MAE_px_sd']:.3f}",
            "Mov_Median_px": f"{d['moving_median']['Nav_MAE_px_mean']:.3f} ± {d['moving_median']['Nav_MAE_px_sd']:.3f}",
            "Cubic_BSpline_px": f"{d['cubic_bspline']['Nav_MAE_px_mean']:.3f} ± {d['cubic_bspline']['Nav_MAE_px_sd']:.3f}",
            "PC_HVR_Ours_px": f"{our:.3f} ± {d['pc_hvr']['Nav_MAE_px_sd']:.3f}",
            "PC_HVR_P95_px": f"{d['pc_hvr']['Nav_P95_px_mean']:.2f} ± {d['pc_hvr']['Nav_P95_px_sd']:.2f}",
            "Reduction_vs_Best_Baseline_Pct": f"-{red:.1f}%" if red >= 0 else f"+{-red:.1f}%",
            "p_val_vs_RANSAC": f"{d['ransac_ls']['p_val_vs_pchvr_nav']:.4f}",
        })
    for drop_lbl, tag in [
        ("Occlusion 0% (Clean Test, 5 Seeds)", "drop_0pct"),
        ("Occlusion 30% + Clutter (Test, 5 Seeds)", "drop_30pct"),
        ("Occlusion 50% + Clutter (Test, 5 Seeds)", "drop_50pct"),
        ("Occlusion 70% + Clutter (Test, 5 Seeds)", "drop_70pct"),
    ]:
        d = occ_n[tag]
        best_base = min(d[k]["Nav_MAE_px_mean"] for k in ("ols_line", "ransac_ls", "mad_ransac_ls", "moving_median", "cubic_bspline"))
        our = d["pc_hvr"]["Nav_MAE_px_mean"]
        red = (best_base - our) / best_base * 100.0
        t6_rows.append({
            "Scenario": drop_lbl,
            "OLS_px": f"{d['ols_line']['Nav_MAE_px_mean']:.3f} ± {d['ols_line']['Nav_MAE_px_sd']:.3f}",
            "RANSAC_LS_px": f"{d['ransac_ls']['Nav_MAE_px_mean']:.3f} ± {d['ransac_ls']['Nav_MAE_px_sd']:.3f}",
            "MAD_RANSAC_2026_px": f"{d['mad_ransac_ls']['Nav_MAE_px_mean']:.3f} ± {d['mad_ransac_ls']['Nav_MAE_px_sd']:.3f}",
            "Mov_Median_px": f"{d['moving_median']['Nav_MAE_px_mean']:.3f} ± {d['moving_median']['Nav_MAE_px_sd']:.3f}",
            "Cubic_BSpline_px": f"{d['cubic_bspline']['Nav_MAE_px_mean']:.3f} ± {d['cubic_bspline']['Nav_MAE_px_sd']:.3f}",
            "PC_HVR_Ours_px": f"{our:.3f} ± {d['pc_hvr']['Nav_MAE_px_sd']:.3f}",
            "PC_HVR_P95_px": f"{d['pc_hvr']['Nav_P95_px_mean']:.2f} ± {d['pc_hvr']['Nav_P95_px_sd']:.2f}",
            "Reduction_vs_Best_Baseline_Pct": f"-{red:.1f}%" if red > 0 else "Tie (clean)",
            "p_val_vs_RANSAC": f"{d['ransac_ls']['p_val_vs_pchvr_nav']:.4f}",
        })

    for out_csv in [
        out_supp / "table6_updated_5seed_cross_scene_and_occlusion.csv",
        PROJECT_ROOT / "paper_tables/table9_nav_cross_scene_and_occlusion_5seed.csv",
    ]:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(t6_rows[0].keys()))
            w.writeheader()
            w.writerows(t6_rows)

    # Export updated Table 7 CSV (100% 5-seed across ALL columns including Cross-Scene B->A!)
    t7_rows = []
    for mk, mlbl in ABLATION_METHODS:
        dc = master["exp_n5_ablation"]["clean_5seed"][mk]
        do50 = master["exp_n5_ablation"]["occluded_50pct_5seed"][mk]
        do70 = master["exp_n5_ablation"]["occluded_70pct_5seed"][mk]
        dcs_dl = abl_cs_5seed_by_fe["deeplabv3p_r18"][mk]
        dcs_pm = abl_cs_5seed_by_fe["pams_net_noaux"][mk]
        t7_rows.append({
            "Variant": mlbl,
            "Clean_Nav_MAE_px": f"{dc['Nav_MAE_px_mean']:.3f} ± {dc['Nav_MAE_px_sd']:.3f}",
            "Clean_Heading_deg": f"{dc['Heading_Err_deg_mean']:.3f} ± {dc['Heading_Err_deg_sd']:.3f}",
            "Occ50_Nav_MAE_px": f"{do50['Nav_MAE_px_mean']:.3f} ± {do50['Nav_MAE_px_sd']:.3f}",
            "Occ70_Nav_MAE_px": f"{do70['Nav_MAE_px_mean']:.3f} ± {do70['Nav_MAE_px_sd']:.3f}",
            "CrossScene_B2A_DeepLab_5seed_Nav_MAE_px": f"{dcs_dl['Nav_MAE_px_mean']:.3f} ± {dcs_dl['Nav_MAE_px_sd']:.3f}",
            "CrossScene_B2A_DeepLab_5seed_Wheel_MAE_px": f"{dcs_dl['Wheel_MAE_px_mean']:.3f} ± {dcs_dl['Wheel_MAE_px_sd']:.3f}",
            "CrossScene_B2A_PAMSPure_5seed_Nav_MAE_px": f"{dcs_pm['Nav_MAE_px_mean']:.3f} ± {dcs_pm['Nav_MAE_px_sd']:.3f}",
        })

    for out_csv in [
        out_supp / "table7_updated_5seed_pchvr_ablation.csv",
        PROJECT_ROOT / "paper_tables/table10_nav_ablation_5seed.csv",
    ]:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(t7_rows[0].keys()))
            w.writeheader()
            w.writerows(t7_rows)

    print(f"\n[Done] Exported 5-seed Exp 2 JSON & updated Tables 6/7 CSVs to {out_supp}")


if __name__ == "__main__":
    main()
