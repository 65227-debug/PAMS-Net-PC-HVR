#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quantitative & Visual Failure Mode Diagnosis of Canonical Baselines on Val Split.
Directly motivates each architectural component of our proposed network without post-hoc hand-waving.
"""

import json
import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DIAG_DIR = PROJECT_ROOT / "results" / "01_diag"
MANIFEST_DIR = PROJECT_ROOT / "data_manifests"
FIG_DIR = PROJECT_ROOT / "figures"


def load_gt_mask(lbl_path: str) -> np.ndarray:
    lbl = cv2.imread(str(PROJECT_ROOT.parent / lbl_path), cv2.IMREAD_UNCHANGED)
    if lbl.ndim == 3:
        lbl = lbl[..., 0]
    m = np.zeros_like(lbl, dtype=np.uint8)
    m[lbl == 85] = 1
    m[lbl == 170] = 2
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    seed = parser.parse_args().seed

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads((MANIFEST_DIR / "main_split.json").read_text(encoding="utf-8"))
    val_recs = splits["val"]

    models = [
        ("unet_lite", "UNet-Lite"),
        ("deeplabv3p_r18", "DeepLabV3+-R18"),
        ("segformer_b0", "SegFormer-B0"),
        ("pidnet_s", "PIDNet-S"),
    ]

    gts = {r["stem"]: load_gt_mask(r["label_path"]) for r in val_recs}

    n_bands = 16  # 32px vertical perspective bands from y=0 (far horizon) to y=512 (near harvester)
    band_h = 512 // n_bands
    band_furrow_ious = {}
    summary_rows = []
    preds_all = {}

    for m_key, m_label in models:
        run_dir = DIAG_DIR / f"{m_key}_s{seed}"
        m_json = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        vm = m_json["val_metrics"]
        hw = m_json["hardware_profile"]

        preds = {}
        inter_band = np.zeros(n_bands, dtype=np.int64)
        union_band = np.zeros(n_bands, dtype=np.int64)
        lower_inter, lower_union = 0, 0
        shoulder_err_px, total_err_px = 0, 0

        k_shoulder = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))  # 6px around ridge-furrow interface

        for r in val_recs:
            st = r["stem"]
            p = np.load(run_dir / "val_preds" / f"{st}.npy")
            g = gts[st]
            preds[st] = p

            # Perspective band furrow IoU
            pf = (p == 2)
            gf = (g == 2)
            for b in range(n_bands):
                y0, y1 = b * band_h, (b + 1) * band_h
                ib = int((pf[y0:y1] & gf[y0:y1]).sum())
                ub = int((pf[y0:y1] | gf[y0:y1]).sum())
                inter_band[b] += ib
                union_band[b] += ub

            lower_inter += int((pf[256:] & gf[256:]).sum())
            lower_union += int((pf[256:] | gf[256:]).sum())

            # Error concentration within 6px of ridge-furrow boundary (leaf overhang + bare shoulder zone)
            rf_interface = (cv2.dilate((g == 1).astype(np.uint8), k_shoulder) > 0) & (cv2.dilate((g == 2).astype(np.uint8), k_shoulder) > 0)
            err_mask = (p != g)
            shoulder_err_px += int((err_mask & rf_interface).sum())
            total_err_px += int(err_mask.sum())

        preds_all[m_key] = preds
        band_furrow_ious[m_label] = (inter_band / np.maximum(union_band, 1)) * 100.0
        lower_furrow_iou = (lower_inter / max(lower_union, 1)) * 100.0
        shoulder_err_share = (shoulder_err_px / max(total_err_px, 1)) * 100.0

        row = {
            "model": m_key,
            "label": m_label,
            "Params_M": hw["Params_M"],
            "GFLOPs": hw["GFLOPs"],
            "FPS": hw["FPS"],
            "FG_mIoU": vm["FG_mIoU"],
            "Ridge_IoU": vm["Ridge_IoU"],
            "Furrow_IoU": vm["Furrow_IoU"],
            "UpperHalf_Furrow_IoU": vm["UpperHalf_Furrow_IoU"],
            "LowerHalf_Furrow_IoU": round(lower_furrow_iou, 4),
            "Perspective_Drop_pp": round(lower_furrow_iou - vm["UpperHalf_Furrow_IoU"], 4),
            "Boundary_F1_2px": vm["Boundary_F1_2px"],
            "Shoulder_6px_Err_Share_Pct": round(shoulder_err_share, 2),
            "AdjRow_FP_Pct": vm["AdjRow_FP_Pct"],
            "Corridor_Center_MAE_px": vm["Corridor_Center_MAE_px"],
            "Wheel_Furrow_MAE_px": vm["Wheel_Furrow_MAE_px"],
            "Heading_MAE_deg": vm["Heading_MAE_deg"],
            "Scene_A_FG_mIoU": vm.get("Scene_A_FG_mIoU", 0.0),
            "Scene_B_FG_mIoU": vm.get("Scene_B_FG_mIoU", 0.0),
            "wall_sec": m_json["train_wall_sec"],
        }
        summary_rows.append(row)

    out_report = {
        "val_count": len(val_recs),
        "baseline_failure_summary": summary_rows,
        "perspective_band_furrow_iou_pct": {k: [round(float(x), 3) for x in v] for k, v in band_furrow_ious.items()},
    }
    (DIAG_DIR / "failure_diagnosis_summary.json").write_text(json.dumps(out_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot Perspective Furrow Degradation Curve + Error Breakdown Bar Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=180)
    y_centers = [(b + 0.5) * band_h for b in range(n_bands)]
    for m_key, m_label in models:
        ax1.plot(y_centers, band_furrow_ious[m_label], marker="o", linewidth=2, markersize=4, label=m_label)
    ax1.set_xlabel("Vertical Image Row y (0 = Far Vanishing Point -> 512 = Near Harvester)", fontsize=10)
    ax1.set_ylabel("Wheel Furrow IoU (%)", fontsize=10)
    ax1.set_title("(a) Perspective Scale Degradation on Thin Far-Field Furrows", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=9)

    labels = [r["label"] for r in summary_rows]
    x_pos = np.arange(len(labels))
    w = 0.26
    ax2.bar(x_pos - w, [r["Perspective_Drop_pp"] for r in summary_rows], width=w, label="Far-vs-Near Furrow Drop (pp)")
    ax2.bar(x_pos, [r["Shoulder_6px_Err_Share_Pct"] for r in summary_rows], width=w, label="Leaf/Shoulder Interface Error (%)")
    ax2.bar(x_pos + w, [r["AdjRow_FP_Pct"] * 5.0 for r in summary_rows], width=w, label="Neighbor-Row FP Rate (x5 %)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, rotation=12, fontsize=9)
    ax2.set_ylabel("Magnitude", fontsize=10)
    ax2.set_title("(b) Three Core Baseline Failure Modes on DaCong Val", fontsize=11)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_baseline_failure_diagnosis.png", bbox_inches="tight")
    plt.close(fig)

    print("=== Baseline Failure Diagnosis Summary (Val=75) ===")
    for r in summary_rows:
        print(
            f"{r['label']:16s} | FG_mIoU={r['FG_mIoU']:6.2f}% (Ridge={r['Ridge_IoU']:5.2f}%, Furrow={r['Furrow_IoU']:5.2f}%) | "
            f"UpperFurrow={r['UpperHalf_Furrow_IoU']:5.2f}% vs Lower={r['LowerHalf_Furrow_IoU']:5.2f}% (Drop={r['Perspective_Drop_pp']:5.2f}pp) | "
            f"BF1={r['Boundary_F1_2px']:5.2f}% | AdjRowFP={r['AdjRow_FP_Pct']:5.2f}% | NavMAE={r['Corridor_Center_MAE_px']:4.2f}px | Time={r['wall_sec']:.1f}s"
        )


if __name__ == "__main__":
    main()
