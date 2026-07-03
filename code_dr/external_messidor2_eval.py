from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from dr_risk.data import FundusCsvDataset, build_transforms
from dr_risk.models import build_model


PROB_COLS = [f"prob_grade_{i}" for i in range(5)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--csv", default="messidor_data.csv")
    p.add_argument("--image-dir", required=True)
    p.add_argument("--results-root", type=Path, default=Path("experiment/results_dr"))
    p.add_argument("--output-dir", type=Path, default=Path("experiment/results_dr/external_messidor2"))
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--require-gradable", action="store_true")
    p.add_argument("--save-single-predictions", action="store_true")
    return p.parse_args()


def ece_binary(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for left, right in zip(bins[:-1], bins[1:]):
        if right == 1.0:
            mask = (p >= left) & (p <= right)
        else:
            mask = (p >= left) & (p < right)
        if mask.any():
            ece += mask.mean() * abs(float(y_true[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    pred = probs.argmax(axis=1)
    refer_y = (y_true >= 2).astype(int)
    refer_p = np.clip(probs[:, 2:].sum(axis=1), 0.0, 1.0)
    refer_pred = (refer_p >= 0.5).astype(int)
    tp = int(((refer_pred == 1) & (refer_y == 1)).sum())
    tn = int(((refer_pred == 0) & (refer_y == 0)).sum())
    fp = int(((refer_pred == 1) & (refer_y == 0)).sum())
    fn = int(((refer_pred == 0) & (refer_y == 1)).sum())
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true, pred, weights="quadratic")),
        "referable_prevalence": float(refer_y.mean()),
        "referable_brier": float(brier_score_loss(refer_y, refer_p)),
        "referable_ece10": ece_binary(refer_y, refer_p, n_bins=10),
        "referable_sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "referable_specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
    }
    if len(np.unique(refer_y)) > 1:
        out["referable_auroc"] = float(roc_auc_score(refer_y, refer_p))
        out["referable_auprc"] = float(average_precision_score(refer_y, refer_p))
    else:
        out["referable_auroc"] = float("nan")
        out["referable_auprc"] = float("nan")
    return out


def prepare_frame(csv_path: Path, require_gradable: bool) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    if require_gradable and "adjudicated_gradable" in frame.columns:
        frame = frame[frame["adjudicated_gradable"].astype(int) == 1].copy()
    frame["diagnosis"] = frame["diagnosis"].astype(int)
    return frame.reset_index(drop=True)


def predict_checkpoint(
    checkpoint_path: Path,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model_name = ckpt["args"]["model"]
    model = build_model(model_name, num_classes=5, pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    probs = []
    with torch.no_grad():
        for x, _ in tqdm(loader, desc=checkpoint_path.parent.name, leave=False):
            x = x.to(device, non_blocking=True)
            logits = model(x)
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.vstack(probs)


def load_run_metadata(run_dir: Path) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    return {
        "run": run_dir.name,
        "model": summary["model"],
        "seed": int(summary["seed"]),
        "class_balanced": bool(summary["class_balanced"]),
        "pretrained": bool(summary["pretrained"]),
        "checkpoint": str(run_dir / "best.pt"),
    }


def aggregate_group(rows: pd.DataFrame, output_path: Path) -> None:
    metric_cols = [
        "qwk",
        "macro_f1",
        "referable_auroc",
        "referable_auprc",
        "accuracy",
        "referable_brier",
        "referable_ece10",
        "referable_sensitivity",
        "referable_specificity",
    ]
    grouped = rows.groupby("method")[metric_cols].agg(["mean", "std"]).reset_index()
    grouped.to_csv(output_path, index=False)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _, valid_tf = build_transforms(args.image_size)
    frame = prepare_frame(args.data_root / args.csv, args.require_gradable)
    ds = FundusCsvDataset(frame, args.data_root / args.image_dir, "id_code", "diagnosis", valid_tf)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "persistent_workers": args.num_workers > 0,
    }
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = 4
    loader = DataLoader(ds, **loader_kwargs)
    y = frame["diagnosis"].to_numpy(int)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dirs = sorted(p for p in args.results_root.glob("paper_*") if (p / "best.pt").exists() and (p / "summary.json").exists())
    if not run_dirs:
        raise SystemExit(f"No trained runs found under {args.results_root}")

    run_rows = []
    probs_by_seed: dict[int, list[np.ndarray]] = {}
    all_probs = []
    for run_dir in run_dirs:
        meta = load_run_metadata(run_dir)
        probs = predict_checkpoint(run_dir / "best.pt", loader, device)
        all_probs.append(probs)
        probs_by_seed.setdefault(meta["seed"], []).append(probs)
        metrics = classification_metrics(y, probs)
        run_rows.append({"method": meta["run"], **meta, **metrics})
        if args.save_single_predictions:
            pred_df = pd.DataFrame(probs, columns=PROB_COLS)
            pred_df["label"] = y
            pred_df["prediction"] = probs.argmax(axis=1)
            pred_df["id_code"] = frame["id_code"].to_numpy()
            pred_df.to_csv(args.output_dir / f"{meta['run']}_predictions.csv", index=False)

    run_df = pd.DataFrame(run_rows)
    run_df.to_csv(args.output_dir / "single_model_external_metrics.csv", index=False)

    ensemble_rows = []
    for seed, seed_probs in sorted(probs_by_seed.items()):
        if len(seed_probs) != 6:
            raise ValueError(f"Expected 6 models for seed {seed}, found {len(seed_probs)}")
        probs = np.mean(np.stack(seed_probs, axis=0), axis=0)
        pred_df = pd.DataFrame(probs, columns=PROB_COLS)
        pred_df["label"] = y
        pred_df["prediction"] = probs.argmax(axis=1)
        pred_df["id_code"] = frame["id_code"].to_numpy()
        pred_df.to_csv(args.output_dir / f"ore_mean_all6_seed{seed}_predictions.csv", index=False)
        ensemble_rows.append({"method": "ore_mean_all6", "seed": seed, "n_models": len(seed_probs), **classification_metrics(y, probs)})

    all18_probs = np.mean(np.stack(all_probs, axis=0), axis=0)
    ensemble_rows.append({"method": "ore_mean_all18", "seed": -1, "n_models": len(all_probs), **classification_metrics(y, all18_probs)})
    pred_df = pd.DataFrame(all18_probs, columns=PROB_COLS)
    pred_df["label"] = y
    pred_df["prediction"] = all18_probs.argmax(axis=1)
    pred_df["id_code"] = frame["id_code"].to_numpy()
    pred_df.to_csv(args.output_dir / "ore_mean_all18_predictions.csv", index=False)

    ensemble_df = pd.DataFrame(ensemble_rows)
    ensemble_df.to_csv(args.output_dir / "ensemble_external_metrics.csv", index=False)
    aggregate_group(ensemble_df[ensemble_df["seed"] != -1].copy(), args.output_dir / "ensemble_external_grouped.csv")

    baseline = run_df[run_df["method"].str.startswith("paper_resnet18_pretrained_seed")].copy()
    if not baseline.empty:
        compare = pd.concat(
            [
                baseline.assign(method="resnet18_ce"),
                ensemble_df[ensemble_df["method"] == "ore_mean_all6"].copy(),
            ],
            ignore_index=True,
        )
        aggregate_group(compare, args.output_dir / "external_baseline_vs_ore_grouped.csv")

    summary = {
        "dataset": "Messidor-2 external validation",
        "n_images": int(len(frame)),
        "label_distribution": {str(k): int(v) for k, v in frame["diagnosis"].value_counts().sort_index().items()},
        "image_dir": str(args.data_root / args.image_dir),
        "device": str(device),
        "n_checkpoints": len(run_dirs),
        "outputs": [
            "single_model_external_metrics.csv",
            "ensemble_external_metrics.csv",
            "ensemble_external_grouped.csv",
            "external_baseline_vs_ore_grouped.csv",
            "ore_mean_all6_seed*_predictions.csv",
            "ore_mean_all18_predictions.csv",
        ],
        "single_model_predictions_saved": bool(args.save_single_predictions),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(ensemble_df.to_string(index=False))


if __name__ == "__main__":
    main()
