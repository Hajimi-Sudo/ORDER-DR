from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dr_risk.data import FundusCsvDataset, build_transforms
from dr_risk.models import build_model
from weighted_core_dr import (
    PROB_COLS,
    fit_qwk_thresholds,
    fit_referable_threshold,
    metrics,
    predict_with_thresholds,
    severity_score,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", type=Path, default=Path("experiment/results_dr"))
    p.add_argument("--external-root", type=Path, required=True)
    p.add_argument("--external-csv", default="messidor_data.csv")
    p.add_argument("--external-image-dir", required=True)
    p.add_argument("--output-dir", type=Path, default=Path("experiment/results_dr/core_v2_eval"))
    p.add_argument("--image-size", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--pattern", default="paper_v2_*_384_seed*")
    return p.parse_args()


def load_metadata(run_dir: Path) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    return {
        "run": run_dir.name,
        "model": summary["model"],
        "seed": int(summary["seed"]),
        "class_balanced": bool(summary["class_balanced"]),
        "pretrained": bool(summary["pretrained"]),
    }


def predict_checkpoint(run_dir: Path, loader: DataLoader, device: torch.device) -> np.ndarray:
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    model = build_model(ckpt["args"]["model"], num_classes=5, pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    probs = []
    with torch.no_grad():
        for x, _ in tqdm(loader, desc=run_dir.name, leave=False):
            x = x.to(device, non_blocking=True)
            logits = model(x)
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    out = np.vstack(probs)
    return np.clip(out, 1e-8, 1.0) / np.clip(out, 1e-8, 1.0).sum(axis=1, keepdims=True)


def load_internal(run_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(run_dir / f"{split}_predictions.csv")
    return frame["label"].to_numpy(int), frame[PROB_COLS].to_numpy(float)


def add_eval_rows(rows: list[dict], meta: dict, split: str, y_valid: np.ndarray, p_valid: np.ndarray, y: np.ndarray, p: np.ndarray) -> None:
    thresholds = fit_qwk_thresholds(y_valid, p_valid)
    refer_thr = fit_referable_threshold(y_valid, p_valid)
    rows.append({**meta, "split": split, "rule": "argmax_0p5", **metrics(y, p)})
    pred = predict_with_thresholds(severity_score(p), thresholds)
    rows.append({**meta, "split": split, "rule": "valid_qwk_thresholds", **metrics(y, p, pred=pred, refer_thr=refer_thr)})


def aggregate(frame: pd.DataFrame, path: Path) -> None:
    metric_cols = [
        "qwk",
        "macro_f1",
        "referable_auroc",
        "referable_auprc",
        "accuracy",
        "referable_brier",
        "referable_sensitivity",
        "referable_specificity",
    ]
    grouped = frame.groupby(["run_family", "model", "split", "rule"])[metric_cols].agg(["mean", "std"]).reset_index()
    grouped.to_csv(path, index=False)


def family_name(run: str) -> str:
    text = run
    text = text.replace("_seed20260617", "").replace("_seed20260618", "").replace("_seed20260619", "")
    return text


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted(p for p in args.results_root.glob(args.pattern) if (p / "best.pt").exists())
    if not run_dirs:
        raise SystemExit(f"No v2 run dirs found for pattern {args.pattern}")

    _, valid_tf = build_transforms(args.image_size)
    ext_frame = pd.read_csv(args.external_root / args.external_csv)
    if "adjudicated_gradable" in ext_frame.columns:
        ext_frame = ext_frame[ext_frame["adjudicated_gradable"].astype(int) == 1].copy()
    ext_frame["diagnosis"] = ext_frame["diagnosis"].astype(int)
    ext_frame = ext_frame.reset_index(drop=True)
    ext_ds = FundusCsvDataset(ext_frame, args.external_root / args.external_image_dir, "id_code", "diagnosis", valid_tf)
    loader = DataLoader(
        ext_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    y_ext = ext_frame["diagnosis"].to_numpy(int)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for run_dir in run_dirs:
        meta = load_metadata(run_dir)
        meta["run_family"] = family_name(meta["run"])
        y_valid, p_valid = load_internal(run_dir, "valid")
        y_test, p_test = load_internal(run_dir, "test")
        p_ext = predict_checkpoint(run_dir, loader, device)
        ext_pred = pd.DataFrame(p_ext, columns=PROB_COLS)
        ext_pred["label"] = y_ext
        ext_pred["prediction"] = p_ext.argmax(axis=1)
        ext_pred["id_code"] = ext_frame["id_code"].to_numpy()
        ext_pred.to_csv(args.output_dir / f"{meta['run']}_external_predictions.csv", index=False)
        add_eval_rows(rows, meta, "aptos_test", y_valid, p_valid, y_test, p_test)
        add_eval_rows(rows, meta, "messidor2_external", y_valid, p_valid, y_ext, p_ext)

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "core_v2_metrics.csv", index=False)
    aggregate(frame, args.output_dir / "core_v2_grouped.csv")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
