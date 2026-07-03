from __future__ import annotations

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
GRADES = np.arange(5, dtype=float)
SEEDS = [20260617, 20260618, 20260619]


def normalize(probs: np.ndarray) -> np.ndarray:
    probs = np.clip(probs, 1e-8, 1.0)
    return probs / probs.sum(axis=1, keepdims=True)


def load_prediction(results_root: Path, external_dir: Path, run: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    if split == "external":
        path = external_dir / f"{run}_external_predictions.csv"
    else:
        path = results_root / run / f"{split}_predictions.csv"
    frame = pd.read_csv(path)
    return frame["label"].to_numpy(int), frame[PROB_COLS].to_numpy(float)


def severity_score(probs: np.ndarray) -> np.ndarray:
    return probs @ GRADES


def predict_with_thresholds(probs: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.digitize(severity_score(probs), thresholds).astype(int)


def metrics(y: np.ndarray, probs: np.ndarray, pred: np.ndarray | None = None, refer_thr: float = 0.5) -> dict[str, float]:
    if pred is None:
        pred = probs.argmax(axis=1)
    refer_y = (y >= 2).astype(int)
    refer_p = np.clip(probs[:, 2:].sum(axis=1), 0.0, 1.0)
    refer_pred = (refer_p >= refer_thr).astype(int)
    tp = int(((refer_pred == 1) & (refer_y == 1)).sum())
    tn = int(((refer_pred == 0) & (refer_y == 0)).sum())
    fp = int(((refer_pred == 1) & (refer_y == 0)).sum())
    fn = int(((refer_pred == 0) & (refer_y == 1)).sum())
    return {
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "referable_brier": float(brier_score_loss(refer_y, refer_p)),
        "referable_sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "referable_specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "referable_auroc": float(roc_auc_score(refer_y, refer_p)),
        "referable_auprc": float(average_precision_score(refer_y, refer_p)),
    }


def fit_qwk_thresholds(y: np.ndarray, probs: np.ndarray) -> np.ndarray:
    scores = severity_score(probs)
    candidates = np.unique(np.quantile(scores, np.linspace(0.05, 0.95, 41)))
    candidates = candidates[(candidates > scores.min()) & (candidates < scores.max())]
    current = np.quantile(scores, [0.2, 0.4, 0.6, 0.8])
    best = cohen_kappa_score(y, np.digitize(scores, current), weights="quadratic")
    for idx in range(4):
        lower = current[idx - 1] if idx else -np.inf
        upper = current[idx + 1] if idx < 3 else np.inf
        local_best = current[idx]
        for value in candidates[(candidates > lower) & (candidates < upper)]:
            trial = current.copy()
            trial[idx] = value
            score = cohen_kappa_score(y, np.digitize(scores, trial), weights="quadratic")
            if score > best:
                best = score
                local_best = value
        current[idx] = local_best
    return current


def fit_referable_threshold(y: np.ndarray, probs: np.ndarray) -> float:
    refer_y = (y >= 2).astype(int)
    refer_p = np.clip(probs[:, 2:].sum(axis=1), 0.0, 1.0)
    best_thr = 0.5
    best = -np.inf
    for thr in np.linspace(0.05, 0.95, 91):
        score = f1_score(refer_y, (refer_p >= thr).astype(int), zero_division=0)
        if score > best:
            best = score
            best_thr = float(thr)
    return best_thr


def objective(y: np.ndarray, probs: np.ndarray, name: str) -> float:
    result = metrics(y, probs)
    if name == "qwk":
        return result["qwk"]
    if name == "rankcal":
        return result["referable_auroc"] + result["referable_auprc"] - result["referable_brier"]
    return (
        1.4 * result["qwk"]
        + result["macro_f1"]
        + 0.7 * result["referable_auroc"]
        + 0.7 * result["referable_auprc"]
        + 0.3 * result["accuracy"]
        - 0.7 * result["referable_brier"]
    )


def weighted_probs(stack: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return normalize(np.tensordot(weights, stack, axes=(0, 0)))


def fit_weights(y: np.ndarray, stack: np.ndarray, name: str) -> np.ndarray:
    best_weights = np.array([0.5, 0.5])
    best_score = -np.inf
    for alpha in np.linspace(0.0, 1.0, 101):
        weights = np.array([alpha, 1.0 - alpha])
        score = objective(y, weighted_probs(stack, weights), name)
        score -= 0.002 * float(np.sum((weights - 0.5) ** 2))
        if score > best_score:
            best_score = score
            best_weights = weights
    return best_weights


def main() -> None:
    results_root = Path("experiment/results_dr")
    external_dir = results_root / "order_dr_eval"
    output_dir = results_root / "order_dr_final"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    weights_rows = []

    for seed in SEEDS:
        runs = [
            f"paper_v2_efficientnet_b0_balanced_384_seed{seed}",
            f"paper_v2_lors_efficientnet_b0_balanced_384_seed{seed}",
        ]
        y_valid_0, p_valid_0 = load_prediction(results_root, external_dir, runs[0], "valid")
        y_valid_1, p_valid_1 = load_prediction(results_root, external_dir, runs[1], "valid")
        y_test_0, p_test_0 = load_prediction(results_root, external_dir, runs[0], "test")
        y_test_1, p_test_1 = load_prediction(results_root, external_dir, runs[1], "test")
        y_ext_0, p_ext_0 = load_prediction(results_root, external_dir, runs[0], "external")
        y_ext_1, p_ext_1 = load_prediction(results_root, external_dir, runs[1], "external")
        if not (np.array_equal(y_valid_0, y_valid_1) and np.array_equal(y_test_0, y_test_1) and np.array_equal(y_ext_0, y_ext_1)):
            raise RuntimeError(f"Label mismatch for seed {seed}")

        stacks = {
            "aptos_valid": (y_valid_0, np.stack([p_valid_0, p_valid_1], axis=0)),
            "aptos_test": (y_test_0, np.stack([p_test_0, p_test_1], axis=0)),
            "messidor2_external": (y_ext_0, np.stack([p_ext_0, p_ext_1], axis=0)),
        }
        methods = [
            ("ORDER-DR-mean2", np.array([0.5, 0.5])),
            ("ORDER-DR-qwk2", fit_weights(y_valid_0, stacks["aptos_valid"][1], "qwk")),
            ("ORDER-DR-rankcal2", fit_weights(y_valid_0, stacks["aptos_valid"][1], "rankcal")),
            ("ORDER-DR", fit_weights(y_valid_0, stacks["aptos_valid"][1], "composite")),
        ]
        for method, weights in methods:
            valid_probs = weighted_probs(stacks["aptos_valid"][1], weights)
            thresholds = fit_qwk_thresholds(y_valid_0, valid_probs)
            refer_thr = fit_referable_threshold(y_valid_0, valid_probs)
            weights_rows.append({
                "seed": seed,
                "method": method,
                "efficientnet_weight": float(weights[0]),
                "lors_weight": float(weights[1]),
                "thresholds": "|".join(f"{value:.6f}" for value in thresholds),
                "referable_threshold": refer_thr,
            })
            for split, (y, stack) in stacks.items():
                probs = weighted_probs(stack, weights)
                rows.append({"seed": seed, "method": method, "split": split, "rule": "argmax_0p5", **metrics(y, probs)})
                rows.append({
                    "seed": seed,
                    "method": method,
                    "split": split,
                    "rule": "valid_qwk_thresholds",
                    **metrics(y, probs, pred=predict_with_thresholds(probs, thresholds), refer_thr=refer_thr),
                })

    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "order_dr_seedwise_metrics.csv", index=False)
    pd.DataFrame(weights_rows).to_csv(output_dir / "order_dr_seedwise_weights.csv", index=False)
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
    grouped = frame.groupby(["method", "split", "rule"])[metric_cols].agg(["mean", "std"]).reset_index()
    grouped.to_csv(output_dir / "order_dr_seedwise_grouped.csv", index=False)
    print(grouped.to_string(index=False))


if __name__ == "__main__":
    main()
