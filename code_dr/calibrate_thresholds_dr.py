from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)


PROB_COLS = [f"prob_grade_{i}" for i in range(5)]
GRADE_VALUES = np.arange(5, dtype=float)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", type=Path, default=Path("experiment/results_dr"))
    p.add_argument("--external-dir", type=Path, default=Path("experiment/results_dr/external_messidor2"))
    p.add_argument("--output-dir", type=Path, default=Path("experiment/results_dr/threshold_calibration"))
    return p.parse_args()


def severity_score(probs: np.ndarray) -> np.ndarray:
    return probs @ GRADE_VALUES


def predict_with_thresholds(scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.digitize(scores, thresholds).astype(int)


def classification_metrics(y_true: np.ndarray, probs: np.ndarray, pred: np.ndarray | None = None, refer_threshold: float = 0.5) -> dict[str, float]:
    if pred is None:
        pred = probs.argmax(axis=1)
    refer_y = (y_true >= 2).astype(int)
    refer_p = np.clip(probs[:, 2:].sum(axis=1), 0.0, 1.0)
    refer_pred = (refer_p >= refer_threshold).astype(int)
    tp = int(((refer_pred == 1) & (refer_y == 1)).sum())
    tn = int(((refer_pred == 0) & (refer_y == 0)).sum())
    fp = int(((refer_pred == 1) & (refer_y == 0)).sum())
    fn = int(((refer_pred == 0) & (refer_y == 1)).sum())
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true, pred, weights="quadratic")),
        "referable_brier": float(brier_score_loss(refer_y, refer_p)),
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


def load_prediction(path: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    return frame["label"].to_numpy(int), frame[PROB_COLS].to_numpy(float)


def mean_probs(paths: list[Path], split: str) -> tuple[np.ndarray, np.ndarray]:
    labels = None
    probs = []
    for path in paths:
        y, p = load_prediction(path / f"{split}_predictions.csv")
        if labels is None:
            labels = y
        elif not np.array_equal(labels, y):
            raise ValueError(f"Label order mismatch in {path}")
        probs.append(p)
    if labels is None:
        raise ValueError("No prediction files supplied")
    return labels, np.mean(np.stack(probs, axis=0), axis=0)


def fit_qwk_thresholds(y: np.ndarray, probs: np.ndarray) -> np.ndarray:
    scores = severity_score(probs)
    quantiles = np.linspace(0.03, 0.97, 95)
    candidates = np.unique(np.quantile(scores, quantiles))
    candidates = candidates[(candidates > scores.min()) & (candidates < scores.max())]
    if len(candidates) < 4:
        return np.array([0.5, 1.5, 2.5, 3.5], dtype=float)
    current = np.quantile(scores, [0.2, 0.4, 0.6, 0.8])
    best_qwk = cohen_kappa_score(y, predict_with_thresholds(scores, current), weights="quadratic")
    for _ in range(8):
        improved = False
        for pos in range(4):
            local_best = current.copy()
            local_qwk = best_qwk
            lower = current[pos - 1] if pos > 0 else -np.inf
            upper = current[pos + 1] if pos < 3 else np.inf
            for value in candidates[(candidates > lower) & (candidates < upper)]:
                trial = current.copy()
                trial[pos] = value
                qwk = cohen_kappa_score(y, predict_with_thresholds(scores, trial), weights="quadratic")
                if qwk > local_qwk:
                    local_qwk = qwk
                    local_best = trial
            if local_qwk > best_qwk:
                current = local_best
                best_qwk = local_qwk
                improved = True
        if not improved:
            break
    return np.asarray(current, dtype=float)


def fit_referable_threshold(y: np.ndarray, probs: np.ndarray, objective: str) -> float:
    refer_y = (y >= 2).astype(int)
    refer_p = np.clip(probs[:, 2:].sum(axis=1), 0.0, 1.0)
    grid = np.unique(np.quantile(refer_p, np.linspace(0.01, 0.99, 99)))
    grid = np.concatenate(([0.05, 0.1, 0.2, 0.3, 0.5], grid, [0.7, 0.8, 0.9, 0.95]))
    best_thr = 0.5
    best_score = -np.inf
    for thr in np.unique(np.clip(grid, 0.0, 1.0)):
        pred = (refer_p >= thr).astype(int)
        tp = ((pred == 1) & (refer_y == 1)).sum()
        tn = ((pred == 0) & (refer_y == 0)).sum()
        fp = ((pred == 1) & (refer_y == 0)).sum()
        fn = ((pred == 0) & (refer_y == 1)).sum()
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        if objective == "youden":
            score = sens + spec - 1.0
        elif objective == "balanced":
            score = 0.5 * (sens + spec)
        else:
            score = f1_score(refer_y, pred, zero_division=0)
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return best_thr


def run_dirs_for_method(root: Path, seed: int, method: str) -> list[Path]:
    if method == "resnet18_ce":
        names = [f"paper_resnet18_pretrained_seed{seed}"]
    elif method == "ce_ensemble4":
        names = [
            f"paper_resnet18_pretrained_seed{seed}",
            f"paper_efficientnet_b0_pretrained_seed{seed}",
            f"paper_resnet18_balanced_seed{seed}",
            f"paper_efficientnet_b0_balanced_seed{seed}",
        ]
    elif method == "lors_ensemble2":
        names = [
            f"paper_lors_resnet18_balanced_seed{seed}",
            f"paper_lors_efficientnet_b0_balanced_seed{seed}",
        ]
    elif method == "ore_mean_all6":
        names = [
            f"paper_efficientnet_b0_balanced_seed{seed}",
            f"paper_efficientnet_b0_pretrained_seed{seed}",
            f"paper_lors_efficientnet_b0_balanced_seed{seed}",
            f"paper_lors_resnet18_balanced_seed{seed}",
            f"paper_resnet18_balanced_seed{seed}",
            f"paper_resnet18_pretrained_seed{seed}",
        ]
    else:
        raise ValueError(method)
    paths = [root / name for name in names]
    missing = [str(p) for p in paths if not (p / "valid_predictions.csv").exists()]
    if missing:
        raise FileNotFoundError(f"Missing prediction files: {missing}")
    return paths


def external_probs_for_method(external_dir: Path, seed: int, method: str) -> tuple[np.ndarray, np.ndarray]:
    if method == "resnet18_ce":
        paths = [external_dir / f"paper_resnet18_pretrained_seed{seed}_predictions.csv"]
    elif method == "ce_ensemble4":
        paths = [
            external_dir / f"paper_resnet18_pretrained_seed{seed}_predictions.csv",
            external_dir / f"paper_efficientnet_b0_pretrained_seed{seed}_predictions.csv",
            external_dir / f"paper_resnet18_balanced_seed{seed}_predictions.csv",
            external_dir / f"paper_efficientnet_b0_balanced_seed{seed}_predictions.csv",
        ]
    elif method == "lors_ensemble2":
        paths = [
            external_dir / f"paper_lors_resnet18_balanced_seed{seed}_predictions.csv",
            external_dir / f"paper_lors_efficientnet_b0_balanced_seed{seed}_predictions.csv",
        ]
    elif method == "ore_mean_all6":
        paths = [
            external_dir / f"paper_efficientnet_b0_balanced_seed{seed}_predictions.csv",
            external_dir / f"paper_efficientnet_b0_pretrained_seed{seed}_predictions.csv",
            external_dir / f"paper_lors_efficientnet_b0_balanced_seed{seed}_predictions.csv",
            external_dir / f"paper_lors_resnet18_balanced_seed{seed}_predictions.csv",
            external_dir / f"paper_resnet18_balanced_seed{seed}_predictions.csv",
            external_dir / f"paper_resnet18_pretrained_seed{seed}_predictions.csv",
        ]
    else:
        raise ValueError(method)
    labels = None
    probs = []
    for path in paths:
        y, p = load_prediction(path)
        if labels is None:
            labels = y
        elif not np.array_equal(labels, y):
            raise ValueError(f"External label order mismatch in {path}")
        probs.append(p)
    if labels is None:
        raise ValueError("No external prediction files supplied")
    return labels, np.mean(np.stack(probs, axis=0), axis=0)


def evaluate_split(rows: list[dict], seed: int, method: str, split: str, y: np.ndarray, probs: np.ndarray, thresholds: np.ndarray, refer_thr: float) -> None:
    default = classification_metrics(y, probs)
    calibrated_pred = predict_with_thresholds(severity_score(probs), thresholds)
    calibrated = classification_metrics(y, probs, pred=calibrated_pred, refer_threshold=refer_thr)
    rows.append({"seed": seed, "method": method, "split": split, "prediction_rule": "argmax_0p5", **default})
    rows.append({
        "seed": seed,
        "method": method,
        "split": split,
        "prediction_rule": "valid_qwk_thresholds_and_referable_f1",
        **calibrated,
    })


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [20260617, 20260618, 20260619]
    methods = ["resnet18_ce", "ce_ensemble4", "lors_ensemble2", "ore_mean_all6"]
    rows = []
    params = []
    for seed in seeds:
        for method in methods:
            run_dirs = run_dirs_for_method(args.results_root, seed, method)
            y_valid, p_valid = mean_probs(run_dirs, "valid")
            y_test, p_test = mean_probs(run_dirs, "test")
            thresholds = fit_qwk_thresholds(y_valid, p_valid)
            refer_thr = fit_referable_threshold(y_valid, p_valid, objective="f1")
            params.append({
                "seed": seed,
                "method": method,
                "thresholds": "|".join(f"{x:.6f}" for x in thresholds),
                "referable_threshold": refer_thr,
            })
            evaluate_split(rows, seed, method, "aptos_valid", y_valid, p_valid, thresholds, refer_thr)
            evaluate_split(rows, seed, method, "aptos_test", y_test, p_test, thresholds, refer_thr)
            if args.external_dir.exists():
                y_ext, p_ext = external_probs_for_method(args.external_dir, seed, method)
                evaluate_split(rows, seed, method, "messidor2_external", y_ext, p_ext, thresholds, refer_thr)

    out = pd.DataFrame(rows)
    out.to_csv(args.output_dir / "threshold_calibrated_metrics.csv", index=False)
    pd.DataFrame(params).to_csv(args.output_dir / "threshold_parameters.csv", index=False)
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
    grouped = out.groupby(["split", "prediction_rule", "method"])[metric_cols].agg(["mean", "std"]).reset_index()
    grouped.to_csv(args.output_dir / "threshold_calibrated_grouped.csv", index=False)
    print(grouped.to_string(index=False))


if __name__ == "__main__":
    main()
