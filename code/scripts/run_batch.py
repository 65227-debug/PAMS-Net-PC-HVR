#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Subprocess-Isolated Low-Token Batch Runner & Autoresearch Ledger Manager for RTX 5090.
"""

import sys
import json
import time
import subprocess
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_BIN = sys.executable
WORKER_SCRIPT = PROJECT_ROOT / "scripts" / "train_eval_worker.py"


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(PROJECT_ROOT), text=True)
        return out.strip()
    except Exception:
        return "uncommitted"


def append_autoresearch_tsv(ledger_path: Path, row: dict):
    header = "commit\tstage\tmodel\tseed\tval_fg_miou\tval_bf1\tval_nav_mae\tparams_m\tgflops\tfps\tmemory_gb\tstatus\tdescription\n"
    if not ledger_path.exists() or ledger_path.stat().st_size == 0:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(header, encoding="utf-8")
    line = (
        f"{row['commit']}\t{row['stage']}\t{row['model']}\t{row['seed']}\t"
        f"{row['val_fg_miou']:.4f}\t{row['val_bf1']:.4f}\t{row['val_nav_mae']:.4f}\t"
        f"{row['params_m']:.3f}\t{row['gflops']:.3f}\t{row['fps']:.1f}\t"
        f"{row['memory_gb']:.3f}\t{row['status']}\t{row['description']}\n"
    )
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs_json", type=str, required=True)
    parser.add_argument("--status_file", type=str, default=str(PROJECT_ROOT / "results" / "batch_status.json"))
    parser.add_argument("--ledger_file", type=str, default=str(PROJECT_ROOT / "results" / "autoresearch.tsv"))
    parser.add_argument("--max_retries", type=int, default=2)
    args = parser.parse_args()

    jobs = json.loads(Path(args.jobs_json).read_text(encoding="utf-8"))
    status_path = Path(args.status_file)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path = Path(args.ledger_file)
    commit_id = get_git_commit()

    completed, failed = [], []
    t0 = time.time()

    for idx, job in enumerate(jobs):
        out_dir = Path(job["out_dir"])
        metrics_file = out_dir / "metrics.json"
        job_name = f"{job['model']}_s{job['seed']}_{job.get('split_mode', 'main')}_pre{job.get('pretrained', 0)}"

        status_payload = {
            "total_jobs": len(jobs),
            "current_index": idx + 1,
            "current_job": job_name,
            "completed_count": len(completed),
            "failed_count": len(failed),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        status_path.write_text(json.dumps(status_payload, indent=2), encoding="utf-8")

        if metrics_file.exists():
            completed.append(job_name)
            continue

        cmd = [
            str(PYTHON_BIN), str(WORKER_SCRIPT),
            "--model", str(job["model"]),
            "--seed", str(job["seed"]),
            "--epochs", str(job["epochs"]),
            "--batch_size", str(job["batch_size"]),
            "--lr", str(job["lr"]),
            "--weight_decay", str(job["weight_decay"]),
            "--pretrained", str(job.get("pretrained", 0)),
            "--split_mode", str(job.get("split_mode", "main")),
            "--eval_test", str(job.get("eval_test", 0)),
            "--save_val_preds", str(job.get("save_val_preds", 0)),
            "--save_test_preds", str(job.get("save_test_preds", 0)),
            "--save_ckpt", str(job.get("save_ckpt", 0)),
            "--out_dir", str(out_dir),
        ]

        out_dir.mkdir(parents=True, exist_ok=True)
        log_file = out_dir / "train.log"

        success = False
        for attempt in range(args.max_retries + 1):
            with open(log_file, "a", encoding="utf-8") as lf:
                lf.write(f"\n=== Attempt {attempt + 1} | Commit {commit_id} ===\n")
                lf.flush()
                proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(PROJECT_ROOT), timeout=900)
            if proc.returncode == 0 and metrics_file.exists():
                success = True
                break
            else:
                print(f"[Warn] Job {job_name} attempt {attempt + 1} exited {proc.returncode}", flush=True)
                time.sleep(2.0)

        if success:
            completed.append(job_name)
            m = json.loads(metrics_file.read_text(encoding="utf-8"))
            vm = m["val_metrics"]
            hw = m["hardware_profile"]
            append_autoresearch_tsv(ledger_path, {
                "commit": commit_id,
                "stage": job.get("stage", "run"),
                "model": job["model"],
                "seed": job["seed"],
                "val_fg_miou": vm["FG_mIoU"],
                "val_bf1": vm["Boundary_F1_2px"],
                "val_nav_mae": vm["Corridor_Center_MAE_px"],
                "params_m": hw["Params_M"],
                "gflops": hw["GFLOPs"],
                "fps": hw["FPS"],
                "memory_gb": m["peak_vram_mb"] / 1024.0,
                "status": job.get("ledger_status", "done"),
                "description": job.get("description", job_name),
            })
            print(
                f"[{idx + 1}/{len(jobs)}] OK {job_name} -> Val FG_mIoU={vm['FG_mIoU']:.2f}%, "
                f"BF1={vm['Boundary_F1_2px']:.2f}%, NavMAE={vm['Corridor_Center_MAE_px']:.2f}px",
                flush=True,
            )
        else:
            failed.append(job_name)
            append_autoresearch_tsv(ledger_path, {
                "commit": commit_id,
                "stage": job.get("stage", "run"),
                "model": job["model"],
                "seed": job["seed"],
                "val_fg_miou": 0.0,
                "val_bf1": 0.0,
                "val_nav_mae": 0.0,
                "params_m": 0.0,
                "gflops": 0.0,
                "fps": 0.0,
                "memory_gb": 0.0,
                "status": "crash",
                "description": job.get("description", job_name),
            })

    final_status = {
        "state": "completed" if not failed else "completed_with_failures",
        "total_jobs": len(jobs),
        "completed_count": len(completed),
        "failed_count": len(failed),
        "failed_jobs": failed,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    status_path.write_text(json.dumps(final_status, indent=2), encoding="utf-8")
    print(f"[Batch Finished] Completed={len(completed)}/{len(jobs)}, Failed={len(failed)}, Elapsed={final_status['elapsed_sec']}s")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
