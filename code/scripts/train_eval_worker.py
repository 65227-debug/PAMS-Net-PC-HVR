#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VRAM-Resident High-Throughput Single-Run Training & Evaluation Worker for RTX 5090.
Pre-loads split uint8 tensors (~335 MB total out of 24 GB VRAM) directly onto GPU to eliminate
CPU DataLoader collation & PCIe transfer overhead while preserving 100% deterministic seed order.
"""

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import sys
import json
import time
import math
import random
import argparse
from pathlib import Path

import cv2
cv2.setNumThreads(0)

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import DaCongDataset, gpu_augment_train_batch, prepare_eval_batch_gpu
from src.losses import CEDiceLoss
from src.metrics import SegmentationNavigationEvaluator
from src.flops import profile_model_rtx5090
from src.registry import build_model


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def stack_dataset_on_gpu(ds: DaCongDataset, device: torch.device):
    imgs_u8 = torch.stack(ds.images, dim=0).to(device, non_blocking=True)
    masks_u8 = torch.stack(ds.masks, dim=0).to(device, non_blocking=True)
    stems = [r["stem"] for r in ds.records]
    scenes = [r.get("scene", "unknown") for r in ds.records]
    return imgs_u8, masks_u8, stems, scenes


@torch.no_grad()
def evaluate_fast_gpu_resident(model: nn.Module, imgs_u8: torch.Tensor, masks_u8: torch.Tensor, criterion: nn.Module, device: torch.device, batch_size: int = 16) -> dict:
    model.eval()
    conf = torch.zeros((3, 3), dtype=torch.int64, device=device)
    total_loss, total_ce, total_dice, n_batches = 0.0, 0.0, 0.0, 0
    N = imgs_u8.shape[0]

    for i in range(0, N, batch_size):
        imgs, masks = prepare_eval_batch_gpu(imgs_u8[i:i + batch_size], masks_u8[i:i + batch_size], device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(imgs)
            logits = out["logits"] if isinstance(out, dict) else (out[0] if isinstance(out, (tuple, list)) else out)

        loss_dict = criterion(logits, masks)
        total_loss += float(loss_dict["loss"].item())
        total_ce += float(loss_dict["ce_loss"].item())
        total_dice += float(loss_dict["fg_dice_loss"].item())
        n_batches += 1

        preds = logits.argmax(dim=1)
        idx = masks * 3 + preds
        conf += torch.bincount(idx.view(-1), minlength=9).view(3, 3)

    conf_np = conf.cpu().numpy().astype(np.float64)
    inter = np.diag(conf_np)
    union = conf_np.sum(axis=1) + conf_np.sum(axis=0) - inter
    ious = np.where(union > 0, inter / np.maximum(union, 1.0), 0.0) * 100.0
    fg_miou = float(0.5 * (ious[1] + ious[2]))

    return {
        "loss": round(total_loss / max(n_batches, 1), 5),
        "ce_loss": round(total_ce / max(n_batches, 1), 5),
        "fg_dice_loss": round(total_dice / max(n_batches, 1), 5),
        "FG_mIoU": round(fg_miou, 4),
        "Ridge_IoU": round(float(ious[1]), 4),
        "Furrow_IoU": round(float(ious[2]), 4),
    }


@torch.no_grad()
def evaluate_full_resident(model: nn.Module, imgs_u8: torch.Tensor, masks_u8: torch.Tensor, stems, scenes, criterion: nn.Module, device: torch.device, save_preds_dir: Path = None, batch_size: int = 16):
    model.eval()
    evaluator = SegmentationNavigationEvaluator(num_classes=3)
    total_loss, total_ce, total_dice, n_batches = 0.0, 0.0, 0.0, 0
    N = imgs_u8.shape[0]

    if save_preds_dir is not None:
        save_preds_dir.mkdir(parents=True, exist_ok=True)

    for i in range(0, N, batch_size):
        imgs, masks = prepare_eval_batch_gpu(imgs_u8[i:i + batch_size], masks_u8[i:i + batch_size], device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(imgs)
            logits = out["logits"] if isinstance(out, dict) else (out[0] if isinstance(out, (tuple, list)) else out)

        loss_dict = criterion(logits, masks)
        total_loss += float(loss_dict["loss"].item())
        total_ce += float(loss_dict["ce_loss"].item())
        total_dice += float(loss_dict["fg_dice_loss"].item())
        n_batches += 1

        preds = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
        gts = masks.cpu().numpy().astype(np.uint8)

        for j in range(preds.shape[0]):
            k = i + j
            evaluator.update(preds[j], gts[j], stem=stems[k], scene=scenes[k])
            if save_preds_dir is not None:
                np.save(save_preds_dir / f"{stems[k]}.npy", preds[j])

    metrics = evaluator.compute()
    metrics["loss"] = round(total_loss / max(n_batches, 1), 5)
    metrics["ce_loss"] = round(total_ce / max(n_batches, 1), 5)
    metrics["fg_dice_loss"] = round(total_dice / max(n_batches, 1), 5)
    return metrics, evaluator.per_image_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--weight_decay", type=float, required=True)
    parser.add_argument("--pretrained", type=int, default=0)
    parser.add_argument("--split_mode", type=str, default="main", choices=["main", "Scene_A_to_Scene_B", "Scene_B_to_Scene_A"])
    parser.add_argument("--eval_test", type=int, default=0)
    parser.add_argument("--save_val_preds", type=int, default=0)
    parser.add_argument("--save_test_preds", type=int, default=0)
    parser.add_argument("--save_ckpt", type=int, default=0)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists():
        print(f"[Skip] Already completed: {metrics_path}")
        return

    seed_everything(args.seed)
    device = torch.device("cuda")

    manifest_dir = PROJECT_ROOT / "data_manifests"
    if args.split_mode == "main":
        splits = json.loads((manifest_dir / "main_split.json").read_text(encoding="utf-8"))
        train_recs, val_recs = splits["train"], splits["val"]
        test_recs = splits["test"] if args.eval_test else None
    else:
        cs_splits = json.loads((manifest_dir / "cross_scene_splits.json").read_text(encoding="utf-8"))
        sp = cs_splits[args.split_mode]
        train_recs, val_recs = sp["train"], sp["val"]
        test_recs = sp["test_target"] if args.eval_test else None

    train_ds = DaCongDataset(train_recs, img_size=512)
    val_ds = DaCongDataset(val_recs, img_size=512)

    tr_imgs_u8, tr_masks_u8, _, _ = stack_dataset_on_gpu(train_ds, device)
    va_imgs_u8, va_masks_u8, va_stems, va_scenes = stack_dataset_on_gpu(val_ds, device)

    model = build_model(args.model, num_classes=3, pretrained=bool(args.pretrained)).to(device)
    hw_profile = profile_model_rtx5090(model, img_size=512)

    base_criterion = CEDiceLoss(smooth=1.0, ce_weight=1.0, dice_weight=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    n_train = tr_imgs_u8.shape[0]
    steps_per_epoch = n_train // args.batch_size
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch * 5, max(10, total_steps // 15))

    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        prog = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    g = torch.Generator(device="cpu")
    g.manual_seed(args.seed)

    history = []
    best_val_fg_miou = -1.0
    best_epoch = -1
    best_state = None

    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss, ep_ce, ep_dice, ep_aux, nb = 0.0, 0.0, 0.0, 0.0, 0
        perm = torch.randperm(n_train, generator=g).to(device, non_blocking=True)

        for s_idx in range(steps_per_epoch):
            b_idx = perm[s_idx * args.batch_size:(s_idx + 1) * args.batch_size]
            imgs, masks = gpu_augment_train_batch(tr_imgs_u8[b_idx], tr_masks_u8[b_idx], device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(imgs)
                aux_loss = torch.tensor(0.0, device=device)
                if isinstance(out, dict):
                    logits = out["logits"]
                    if "aux_loss_fn" in out and callable(out["aux_loss_fn"]):
                        aux_loss = out["aux_loss_fn"](masks)
                else:
                    logits = out

            loss_dict = base_criterion(logits, masks)
            loss = loss_dict["loss"] + aux_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.item())
            ep_ce += float(loss_dict["ce_loss"].item())
            ep_dice += float(loss_dict["fg_dice_loss"].item())
            ep_aux += float(aux_loss.detach().item())
            nb += 1
            global_step += 1

        if epoch % 10 == 0 or epoch == args.epochs:
            val_fast = evaluate_fast_gpu_resident(model, va_imgs_u8, va_masks_u8, base_criterion, device)
            rec_ep = {
                "epoch": epoch,
                "step": global_step,
                "train_loss": round(ep_loss / max(nb, 1), 5),
                "train_ce": round(ep_ce / max(nb, 1), 5),
                "train_fg_dice": round(ep_dice / max(nb, 1), 5),
                "train_aux": round(ep_aux / max(nb, 1), 5),
                "val_loss": val_fast["loss"],
                "val_ce": val_fast["ce_loss"],
                "val_fg_dice": val_fast["fg_dice_loss"],
                "val_FG_mIoU": val_fast["FG_mIoU"],
                "val_Ridge_IoU": val_fast["Ridge_IoU"],
                "val_Furrow_IoU": val_fast["Furrow_IoU"],
            }
            history.append(rec_ep)
            if val_fast["FG_mIoU"] > best_val_fg_miou:
                best_val_fg_miou = val_fast["FG_mIoU"]
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_wall_sec = time.perf_counter() - t_start
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))

    if best_state is not None:
        model.load_state_dict(best_state)

    val_pred_dir = (out_dir / "val_preds") if args.save_val_preds else None
    final_val_metrics, val_per_image = evaluate_full_resident(
        model, va_imgs_u8, va_masks_u8, va_stems, va_scenes, base_criterion, device, save_preds_dir=val_pred_dir
    )

    final_test_metrics = None
    test_per_image = None
    if args.eval_test and test_recs is not None:
        test_ds = DaCongDataset(test_recs, img_size=512)
        te_imgs_u8, te_masks_u8, te_stems, te_scenes = stack_dataset_on_gpu(test_ds, device)
        test_pred_dir = (out_dir / "test_preds") if args.save_test_preds else None
        final_test_metrics, test_per_image = evaluate_full_resident(
            model, te_imgs_u8, te_masks_u8, te_stems, te_scenes, base_criterion, device, save_preds_dir=test_pred_dir
        )

    if args.save_ckpt and best_state is not None:
        torch.save(best_state, out_dir / "best_val_model.pt")

    result_payload = {
        "config": vars(args),
        "best_val_epoch": best_epoch,
        "total_steps": global_step,
        "train_wall_sec": round(train_wall_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "hardware_profile": hw_profile,
        "val_metrics": final_val_metrics,
        "test_metrics": final_test_metrics,
        "history": history,
    }
    metrics_path.write_text(json.dumps(result_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "val_per_image.json").write_text(json.dumps(val_per_image, indent=2, ensure_ascii=False), encoding="utf-8")
    if test_per_image is not None:
        (out_dir / "test_per_image.json").write_text(json.dumps(test_per_image, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[Done] {args.model} (seed={args.seed}, mode={args.split_mode}, pre={args.pretrained}) | "
        f"Val FG_mIoU={final_val_metrics['FG_mIoU']:.2f}% | "
        + (f"Test FG_mIoU={final_test_metrics['FG_mIoU']:.2f}% | " if final_test_metrics else "")
        + f"Time={train_wall_sec:.1f}s"
    )


if __name__ == "__main__":
    main()
