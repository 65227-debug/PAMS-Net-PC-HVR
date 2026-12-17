#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare paired field images and masks, screen for duplicates and split by scene.
"""

import os
import re
import json
import hashlib
import argparse
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = Path(os.environ.get("DACONG_DATA_ROOT", PROJECT_ROOT.parent)).resolve()
IMG_DIR = RAW_ROOT / "images"
LBL_DIR = RAW_ROOT / "masks"
if not IMG_DIR.is_dir() and (RAW_ROOT / "augmented_images").is_dir():
    IMG_DIR = RAW_ROOT / "augmented_images"
    LBL_DIR = RAW_ROOT / "augmented_labels"
DATA_OUT = PROJECT_ROOT / "data_manifests"
FIG_OUT = PROJECT_ROOT / "figures"


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def compute_dhash(gray_img, hash_size=16):
    resized = cv2.resize(gray_img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return diff.flatten()


def extract_agronomic_scene_features(rgb: np.ndarray, cls_mask: np.ndarray) -> np.ndarray:
    """
    Extract physically interpretable scene & agronomic morphology features from RGB + label mask
    for unsupervised field-condition clustering (independent scene generalization setup).
    cls_mask: 0 = background, 1 = central target scallion ridge, 2 = left/right wheel furrows.
    """
    H, W = cls_mask.shape
    rgb_f = rgb.astype(np.float32) / 255.0
    r, g, b = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
    exg = 2.0 * g - r - b  # Excess Green vegetation index

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    ridge = (cls_mask == 1)
    furrow = (cls_mask == 2)
    bg = (cls_mask == 0)

    ridge_ratio = float(ridge.mean())
    furrow_ratio = float(furrow.mean())
    lower_ridge_ratio = float(ridge[H // 2:, :].mean())
    upper_ridge_ratio = float(ridge[:H // 2, :].mean())
    lower_furrow_ratio = float(furrow[H // 2:, :].mean())
    upper_furrow_ratio = float(furrow[:H // 2, :].mean())

    # Mean row widths in lower half
    ridge_row_w = ridge[H // 2:, :].sum(axis=1)
    furrow_row_w = furrow[H // 2:, :].sum(axis=1)
    mean_ridge_w = float(ridge_row_w[ridge_row_w > 0].mean()) / W if (ridge_row_w > 0).any() else 0.0
    mean_furrow_w = float(furrow_row_w[furrow_row_w > 0].mean()) / W if (furrow_row_w > 0).any() else 0.0

    # Vegetation density & color on ridge
    ridge_exg_mean = float(exg[ridge].mean()) if ridge.any() else 0.0
    ridge_exg_std = float(exg[ridge].std()) if ridge.any() else 0.0
    ridge_green_frac = float((exg[ridge] > 0.12).mean()) if ridge.any() else 0.0

    # Soil brightness, saturation, redness & shadow contrast in furrow + background
    soil_region = furrow | (bg & (np.arange(H)[:, None] >= H // 3) & (exg < 0.08))
    soil_l_mean = float(lab[..., 0][soil_region].mean() / 255.0) if soil_region.any() else 0.0
    soil_l_std = float(lab[..., 0][soil_region].std() / 255.0) if soil_region.any() else 0.0
    soil_a_mean = float(lab[..., 1][soil_region].mean() / 255.0) if soil_region.any() else 0.0
    soil_b_mean = float(lab[..., 2][soil_region].mean() / 255.0) if soil_region.any() else 0.0
    soil_s_mean = float(hsv[..., 1][soil_region].mean() / 255.0) if soil_region.any() else 0.0

    # Shadow / elevation contrast along ridge-furrow boundary (high ridge casts stronger furrow shadow & soil texture)
    kernel = np.ones((7, 7), np.uint8)
    furrow_inner = cv2.dilate(ridge.astype(np.uint8), kernel, iterations=2).astype(bool) & furrow
    furrow_l_inner = float(lab[..., 0][furrow_inner].mean() / 255.0) if furrow_inner.any() else soil_l_mean
    furrow_l_all = float(lab[..., 0][furrow].mean() / 255.0) if furrow.any() else soil_l_mean
    shadow_drop = soil_l_mean - furrow_l_all

    # Background non-target green vegetation ratio (periodic parallel rows density)
    bg_lower = bg & (np.arange(H)[:, None] >= H // 4)
    bg_green_frac = float((exg[bg_lower] > 0.12).mean()) if bg_lower.any() else 0.0

    return np.array([
        ridge_ratio, furrow_ratio,
        lower_ridge_ratio, upper_ridge_ratio,
        lower_furrow_ratio, upper_furrow_ratio,
        mean_ridge_w, mean_furrow_w,
        ridge_exg_mean, ridge_exg_std, ridge_green_frac,
        soil_l_mean, soil_l_std, soil_a_mean, soil_b_mean, soil_s_mean,
        furrow_l_inner, shadow_drop, bg_green_frac
    ], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    seed = parser.parse_args().seed

    DATA_OUT.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)

    if not IMG_DIR.is_dir() or not LBL_DIR.is_dir():
        raise FileNotFoundError(f"Missing images or masks under {RAW_ROOT}")
    img_files = sorted(IMG_DIR.glob("*"))
    lbl_files = sorted(LBL_DIR.glob("*"))

    img_map = {p.stem: p for p in img_files if p.is_file()}
    lbl_map = {p.stem: p for p in lbl_files if p.is_file()}
    assert set(img_map.keys()) == set(lbl_map.keys()), "Mismatch between image and label stems!"

    # 1. Group by augmentation family
    aug_pattern = re.compile(r"^(.*)_(original|brightness_down|brightness_up|contrast_down|contrast_up|mirrored|perspective|rotated)$")
    families = defaultdict(dict)
    unmatched = []
    for stem in sorted(img_map.keys()):
        m = aug_pattern.match(stem)
        if m:
            fam_id, aug_type = m.group(1), m.group(2)
            families[fam_id][aug_type] = (img_map[stem], lbl_map[stem])
        else:
            unmatched.append(stem)

    print(f"[Audit] Total pairs: {len(img_map)}, Matched families: {len(families)}, Unmatched: {len(unmatched)}")

    # 2. Rollback strictly to *_original pairs & inspect pixels
    originals = []
    pixel_hash_groups = defaultdict(list)
    raw_value_set = set()
    shapes_seen = set()

    for fam_id in sorted(families.keys()):
        assert "original" in families[fam_id], f"Family {fam_id} missing original!"
        img_p, lbl_p = families[fam_id]["original"]
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lbl = cv2.imread(str(lbl_p), cv2.IMREAD_UNCHANGED)
        if lbl.ndim == 3:
            lbl = lbl[..., 0]

        shapes_seen.add((rgb.shape, lbl.shape))
        vals = np.unique(lbl).tolist()
        raw_value_set.update(vals)

        pix_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        lbl_sha = hashlib.sha256(lbl.tobytes()).hexdigest()

        rec = {
            "family_id": fam_id,
            "stem": img_p.stem,
            "image_path": str(img_p),
            "label_path": str(lbl_p),
            "pixel_sha256": pix_sha,
            "label_sha256": lbl_sha,
        }
        originals.append((rec, rgb, lbl))
        pixel_hash_groups[pix_sha].append((rec, lbl))

    print(f"[Audit] Shapes seen: {shapes_seen}, Unique raw mask pixel values: {sorted(raw_value_set)}")

    # 3. Handle exact image duplicates
    valid_records = []
    valid_rgbs = {}
    valid_masks = {}
    exact_identical_dedup = []
    conflicting_duplicate_clusters = []

    orig_lookup = {r["stem"]: (r, rgb, lbl) for r, rgb, lbl in originals}

    for pix_sha, items in sorted(pixel_hash_groups.items(), key=lambda kv: kv[1][0][0]["stem"]):
        if len(items) == 1:
            rec, _ = items[0]
            _, rgb, lbl = orig_lookup[rec["stem"]]
            cls_mask = np.zeros_like(lbl, dtype=np.uint8)
            cls_mask[lbl == 85] = 1
            cls_mask[lbl == 170] = 2
            valid_records.append(rec)
            valid_rgbs[rec["stem"]] = rgb
            valid_masks[rec["stem"]] = cls_mask
        else:
            unique_lbl_hashes = {it[0]["label_sha256"] for it in items}
            if len(unique_lbl_hashes) == 1:
                # Exact same image AND exact same label -> keep canonical first, log deduplicated
                keep_rec = items[0][0]
                _, rgb, lbl = orig_lookup[keep_rec["stem"]]
                cls_mask = np.zeros_like(lbl, dtype=np.uint8)
                cls_mask[lbl == 85] = 1
                cls_mask[lbl == 170] = 2
                valid_records.append(keep_rec)
                valid_rgbs[keep_rec["stem"]] = rgb
                valid_masks[keep_rec["stem"]] = cls_mask
                exact_identical_dedup.append({
                    "kept": keep_rec["stem"],
                    "dropped_identical": [it[0]["stem"] for it in items[1:]],
                })
            else:
                # Same RGB bytes, conflicting pixel annotations -> isolate all to guarantee clean ground truth & zero leakage
                ref_lbl = items[0][1]
                diffs = [float((it[1] != ref_lbl).mean()) for it in items[1:]]
                conflicting_duplicate_clusters.append({
                    "pixel_sha256": pix_sha,
                    "stems": [it[0]["stem"] for it in items],
                    "mean_pixel_disagreement": float(np.mean(diffs)),
                })

    print(f"[Audit] Valid conflict-free unique originals: {len(valid_records)}")
    print(f"[Audit] Exact identical deduplicated clusters: {len(exact_identical_dedup)}")
    print(f"[Audit] Isolated conflicting-label duplicate clusters: {len(conflicting_duplicate_clusters)} "
          f"(involving {sum(len(c['stems']) for c in conflicting_duplicate_clusters)} records)")

    # 4. Perceptual near-duplicate detection (prevent overlapping consecutive views from crossing splits)
    stems = [r["stem"] for r in valid_records]
    uf = UnionFind(stems)
    dhashes = {}
    thumbs = {}
    grays = {}
    for s in stems:
        g = cv2.cvtColor(valid_rgbs[s], cv2.COLOR_RGB2GRAY)
        grays[s] = g
        dhashes[s] = compute_dhash(g, hash_size=16)  # 256-bit dHash
        t = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        t = (t - t.mean()) / (t.std() + 1e-6)
        thumbs[s] = t

    orb = cv2.ORB_create(nfeatures=800)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    near_dup_edges = []

    N = len(stems)
    for i in range(N):
        si = stems[i]
        for j in range(i + 1, N):
            sj = stems[j]
            ham = int(np.count_nonzero(dhashes[si] != dhashes[sj]))
            corr = float((thumbs[si] * thumbs[sj]).mean())
            if ham <= 42 or corr >= 0.88:
                # Verify geometric overlap via ORB + RANSAC homography
                kp1, des1 = orb.detectAndCompute(grays[si], None)
                kp2, des2 = orb.detectAndCompute(grays[sj], None)
                inliers = 0
                inlier_ratio = 0.0
                if des1 is not None and des2 is not None and len(kp1) >= 20 and len(kp2) >= 20:
                    matches = bf.knnMatch(des1, des2, k=2)
                    good = [m for m_pair in matches if len(m_pair) == 2 for m, n in [m_pair] if m.distance < 0.75 * n.distance]
                    if len(good) >= 20:
                        pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                        pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                        H_mat, mask_inl = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
                        if mask_inl is not None:
                            inliers = int(mask_inl.sum())
                            inlier_ratio = inliers / max(len(good), 1)
                if ham <= 24 or (inliers >= 35 and inlier_ratio >= 0.60):
                    uf.union(si, sj)
                    near_dup_edges.append({
                        "stem_a": si, "stem_b": sj,
                        "dhash_hamming_256": ham, "thumb_corr": round(corr, 4),
                        "orb_inliers": inliers, "orb_inlier_ratio": round(inlier_ratio, 4)
                    })

    print(f"[Audit] Perceptual near-duplicate edges merged into same component: {len(near_dup_edges)}")

    # 5. Unsupervised Field-Scene Clustering (for Stratified Main Split & Cross-Scene Generalization)
    feat_mat = np.stack([extract_agronomic_scene_features(valid_rgbs[s], valid_masks[s]) for s in stems], axis=0)
    scaler = StandardScaler()
    feat_z = scaler.fit_transform(feat_mat)
    pca = PCA(n_components=6, random_state=seed)
    feat_pca = pca.fit_transform(feat_z)

    sil_scores = {}
    for k in [2, 3, 4]:
        km_tmp = KMeans(n_clusters=k, n_init=30, random_state=seed).fit(feat_pca)
        sil_scores[k] = float(silhouette_score(feat_pca, km_tmp.labels_))
    print(f"[Scene Clustering] Silhouette scores on PCA agronomic features: {sil_scores}")

    km = KMeans(n_clusters=2, n_init=50, random_state=seed).fit(feat_pca)
    raw_clusters = km.labels_

    # Order Scene 0 vs Scene 1 deterministically so Scene_A = denser/wider canopy & stronger ridge relief, Scene_B = sparser/flatter regime
    c0_green = feat_mat[raw_clusters == 0, 8].mean()  # ridge_exg_mean
    c1_green = feat_mat[raw_clusters == 1, 8].mean()
    if c1_green > c0_green:
        raw_clusters = 1 - raw_clusters

    stem_to_scene = {stems[i]: ("Scene_A" if raw_clusters[i] == 0 else "Scene_B") for i in range(N)}
    stem_to_furrow_ratio = {stems[i]: float(feat_mat[i, 1]) for i in range(N)}
    stem_to_ridge_ratio = {stems[i]: float(feat_mat[i, 0]) for i in range(N)}

    # Enforce component-level scene consensus (if a near-dup component spans border, assign majority scene)
    comp_members = defaultdict(list)
    for r in valid_records:
        comp_id = uf.find(r["stem"])
        comp_members[comp_id].append(r)

    components = []
    for comp_id, recs in sorted(comp_members.items()):
        scenes = [stem_to_scene[x["stem"]] for x in recs]
        maj_scene = "Scene_A" if scenes.count("Scene_A") >= scenes.count("Scene_B") else "Scene_B"
        for x in recs:
            stem_to_scene[x["stem"]] = maj_scene
            x["component_id"] = comp_id
            x["scene"] = maj_scene
            x["ridge_ratio"] = round(stem_to_ridge_ratio[x["stem"]], 6)
            x["furrow_ratio"] = round(stem_to_furrow_ratio[x["stem"]], 6)
        components.append({
            "component_id": comp_id,
            "scene": maj_scene,
            "size": len(recs),
            "mean_furrow_ratio": float(np.mean([stem_to_furrow_ratio[x["stem"]] for x in recs])),
            "records": recs,
        })

    scene_counts = defaultdict(int)
    for r in valid_records:
        scene_counts[r["scene"]] += 1
    print(f"[Scene Clustering] Discovered independent field regimes: {dict(scene_counts)} across {len(components)} components")

    # 6. Stratified Component-Level Main Split (70% Train / 15% Val / 15% Test)
    rng = np.random.RandomState(seed)
    split_records = {"train": [], "val": [], "test": []}

    for sc_name in ["Scene_A", "Scene_B"]:
        sc_comps = [c for c in components if c["scene"] == sc_name]
        # Sort by furrow ratio to stratify difficulty (narrow vs wide furrows), then assign in blocks of 20 components
        sc_comps.sort(key=lambda c: (round(c["mean_furrow_ratio"], 5), c["component_id"]))
        n_total_imgs = sum(c["size"] for c in sc_comps)
        target_val = int(round(n_total_imgs * 0.15))
        target_test = int(round(n_total_imgs * 0.15))

        # Stratified quantile bins (e.g. 5 quantiles of furrow width)
        bins = np.array_split(np.arange(len(sc_comps)), 5)
        val_c, test_c, train_c = [], [], []
        v_cnt, te_cnt = 0, 0
        bin_targets_v = [target_val // 5 + (1 if b_idx < target_val % 5 else 0) for b_idx in range(5)]
        bin_targets_te = [target_test // 5 + (1 if b_idx < target_test % 5 else 0) for b_idx in range(5)]

        for b_idx, idx_arr in enumerate(bins):
            b_list = [sc_comps[idx] for idx in idx_arr]
            rng.shuffle(b_list)
            bv, bte = 0, 0
            for comp in b_list:
                if bv + comp["size"] <= bin_targets_v[b_idx] and comp["size"] == 1:
                    val_c.append(comp)
                    bv += comp["size"]
                elif bte + comp["size"] <= bin_targets_te[b_idx] and comp["size"] == 1:
                    test_c.append(comp)
                    bte += comp["size"]
                else:
                    train_c.append(comp)
            v_cnt += bv
            te_cnt += bte

        for c in train_c:
            split_records["train"].extend(c["records"])
        for c in val_c:
            split_records["val"].extend(c["records"])
        for c in test_c:
            split_records["test"].extend(c["records"])

    for sp in ["train", "val", "test"]:
        split_records[sp].sort(key=lambda x: x["stem"])

    # 7. Cross-Scene Generalization Splits (Scene_A <-> Scene_B, component-isolated)
    cross_scene = {}
    for src_scene, tgt_scene in [("Scene_A", "Scene_B"), ("Scene_B", "Scene_A")]:
        src_comps = [c for c in components if c["scene"] == src_scene]
        tgt_comps = [c for c in components if c["scene"] == tgt_scene]
        src_comps.sort(key=lambda c: (round(c["mean_furrow_ratio"], 5), c["component_id"]))
        n_src = sum(c["size"] for c in src_comps)
        target_src_val = int(round(n_src * 0.15))

        rng_cs = np.random.RandomState(seed if src_scene == "Scene_A" else seed + 1)
        bins = np.array_split(np.arange(len(src_comps)), 5)
        s_train, s_val = [], []
        bin_tv = [target_src_val // 5 + (1 if b_idx < target_src_val % 5 else 0) for b_idx in range(5)]
        for b_idx, idx_arr in enumerate(bins):
            b_list = [src_comps[idx] for idx in idx_arr]
            rng_cs.shuffle(b_list)
            bv = 0
            for comp in b_list:
                if bv + comp["size"] <= bin_tv[b_idx] and comp["size"] == 1:
                    s_val.extend(comp["records"])
                    bv += comp["size"]
                else:
                    s_train.extend(comp["records"])
        s_test = [r for c in tgt_comps for r in c["records"]]
        key = f"{src_scene}_to_{tgt_scene}"
        cross_scene[key] = {
            "source_scene": src_scene,
            "target_scene": tgt_scene,
            "train": sorted(s_train, key=lambda x: x["stem"]),
            "val": sorted(s_val, key=lambda x: x["stem"]),
            "test_target": sorted(s_test, key=lambda x: x["stem"]),
        }

    # 8. Strict Zero-Leakage Verification Assertions
    tr_hashes = {r["pixel_sha256"] for r in split_records["train"]}
    va_hashes = {r["pixel_sha256"] for r in split_records["val"]}
    te_hashes = {r["pixel_sha256"] for r in split_records["test"]}
    assert not (tr_hashes & va_hashes), "Train/Val pixel hash leak!"
    assert not (tr_hashes & te_hashes), "Train/Test pixel hash leak!"
    assert not (va_hashes & te_hashes), "Val/Test pixel hash leak!"

    tr_comps = {r["component_id"] for r in split_records["train"]}
    va_comps = {r["component_id"] for r in split_records["val"]}
    te_comps = {r["component_id"] for r in split_records["test"]}
    assert not (tr_comps & va_comps), "Train/Val near-duplicate component leak!"
    assert not (tr_comps & te_comps), "Train/Test near-duplicate component leak!"
    assert not (va_comps & te_comps), "Val/Test near-duplicate component leak!"

    for sp, recs in split_records.items():
        for r in recs:
            assert r["stem"].endswith("_original"), f"Non-original file found in {sp}: {r['stem']}"

    # Class pixel statistics across valid dataset
    cls_pix_counts = np.zeros(3, dtype=np.int64)
    scene_feature_summary = {}
    for sc in ["Scene_A", "Scene_B"]:
        idxs = [i for i, s in enumerate(stems) if stem_to_scene[s] == sc]
        scene_feature_summary[sc] = {
            "count": len(idxs),
            "mean_ridge_area_pct": round(float(feat_mat[idxs, 0].mean() * 100), 2),
            "mean_furrow_area_pct": round(float(feat_mat[idxs, 1].mean() * 100), 2),
            "mean_ridge_exg": round(float(feat_mat[idxs, 8].mean()), 4),
            "mean_ridge_green_frac_pct": round(float(feat_mat[idxs, 10].mean() * 100), 2),
            "mean_soil_lightness": round(float(feat_mat[idxs, 11].mean()), 4),
            "mean_furrow_shadow_drop": round(float(feat_mat[idxs, 17].mean()), 4),
        }
    for s in stems:
        m = valid_masks[s]
        for c in range(3):
            cls_pix_counts[c] += int((m == c).sum())

    summary = {
        "raw_root": str(RAW_ROOT),
        "total_raw_pairs": len(img_map),
        "total_families": len(families),
        "augmentation_versions_per_family": sorted(list(families[next(iter(families))].keys())),
        "image_resolution": [512, 512, 3],
        "raw_mask_values_to_class_id": {"0_background_and_other_rows": 0, "85_target_scallion_ridge": 1, "170_wheel_furrows": 2},
        "unique_valid_originals": len(valid_records),
        "exact_identical_dedup_clusters": len(exact_identical_dedup),
        "isolated_conflicting_duplicate_clusters": len(conflicting_duplicate_clusters),
        "isolated_conflicting_duplicate_records": sum(len(c["stems"]) for c in conflicting_duplicate_clusters),
        "perceptual_near_duplicate_edges": len(near_dup_edges),
        "total_view_components": len(components),
        "silhouette_scores": sil_scores,
        "scene_summary": scene_feature_summary,
        "class_pixel_distribution_pct": {
            "class_0_background": round(float(cls_pix_counts[0] / cls_pix_counts.sum() * 100), 2),
            "class_1_target_ridge": round(float(cls_pix_counts[1] / cls_pix_counts.sum() * 100), 2),
            "class_2_wheel_furrows": round(float(cls_pix_counts[2] / cls_pix_counts.sum() * 100), 2),
        },
        "main_split_counts": {
            sp: {
                "total": len(recs),
                "Scene_A": sum(1 for r in recs if r["scene"] == "Scene_A"),
                "Scene_B": sum(1 for r in recs if r["scene"] == "Scene_B"),
            }
            for sp, recs in split_records.items()
        },
        "cross_scene_counts": {
            k: {
                "train": len(v["train"]),
                "val": len(v["val"]),
                "test_target": len(v["test_target"]),
            }
            for k, v in cross_scene.items()
        },
        "online_train_only_augmentation_policy": (
            "Only original images are selected. Val and Test strictly use clean *_original images only. "
            "Online augmentation (HorizontalFlip p=0.5, RandomScaleCrop/ShiftScaleRotate, ColorJitter brightness/contrast) "
            "is applied exclusively inside the Training DataLoader."
        ),
    }

    with open(DATA_OUT / "dataset_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(DATA_OUT / "main_split.json", "w", encoding="utf-8") as f:
        json.dump(split_records, f, indent=2, ensure_ascii=False)
    with open(DATA_OUT / "cross_scene_splits.json", "w", encoding="utf-8") as f:
        json.dump(cross_scene, f, indent=2, ensure_ascii=False)
    with open(DATA_OUT / "isolated_conflicts_and_neardups.json", "w", encoding="utf-8") as f:
        json.dump({
            "conflicting_duplicate_clusters": conflicting_duplicate_clusters,
            "exact_identical_dedup": exact_identical_dedup,
            "perceptual_near_duplicate_edges": near_dup_edges,
        }, f, indent=2, ensure_ascii=False)

    # 9. Render publication-ready visual overview of Scene_A vs Scene_B & mask overlay
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=160)
    sc_a_samples = [r for r in split_records["train"] if r["scene"] == "Scene_A"]
    sc_b_samples = [r for r in split_records["train"] if r["scene"] == "Scene_B"]
    pick_a = [sc_a_samples[i] for i in np.linspace(0, len(sc_a_samples) - 1, 2, dtype=int)]
    pick_b = [sc_b_samples[i] for i in np.linspace(0, len(sc_b_samples) - 1, 2, dtype=int)]

    palette = np.array([[0, 0, 0], [46, 204, 113], [231, 76, 60]], dtype=np.uint8)  # green=ridge, red=furrow

    for row_idx, (sc_label, picks) in enumerate([("Scene_A (Dense Canopy / High-Relief Ridge)", pick_a),
                                                  ("Scene_B (Sparse Canopy / Low-Relief Soil)", pick_b)]):
        for k_idx, rec in enumerate(picks):
            rgb = valid_rgbs[rec["stem"]]
            m = valid_masks[rec["stem"]]
            color_m = palette[m]
            overlay = rgb.copy()
            fg = m > 0
            overlay[fg] = (0.58 * rgb[fg] + 0.42 * color_m[fg]).astype(np.uint8)

            ax1 = axes[row_idx, k_idx * 2]
            ax2 = axes[row_idx, k_idx * 2 + 1]
            ax1.imshow(rgb)
            ax1.set_title(f"{sc_label.split(' ')[0]}: {rec['family_id']}", fontsize=10)
            ax1.axis("off")
            ax2.imshow(overlay)
            ax2.set_title("GT Overlay (Green=Target Ridge, Red=Wheel Furrows)", fontsize=9)
            ax2.axis("off")

    plt.tight_layout()
    fig.savefig(FIG_OUT / "dataset_scene_overview.png", bbox_inches="tight")
    plt.close(fig)

    print("[Success] Dataset rollback, scene discovery, and leak-free splits written to:", DATA_OUT)
    print(json.dumps(summary["main_split_counts"], indent=2))
    print(json.dumps(summary["scene_summary"], indent=2))


if __name__ == "__main__":
    main()
