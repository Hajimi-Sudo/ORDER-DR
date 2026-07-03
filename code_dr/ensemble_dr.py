from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, cohen_kappa_score, f1_score, roc_auc_score


PROB_COLS = [f"prob_grade_{i}" for i in range(5)]


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    pred = probs.argmax(axis=1)
    refer_true = (y_true >= 2).astype(int)
    refer_prob = probs[:, 2:].sum(axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true, pred, weights="quadratic")),
        "referable_auroc": float(roc_auc_score(refer_true, refer_prob)),
        "referable_auprc": float(average_precision_score(refer_true, refer_prob)),
    }


def load_run(run_dir: Path) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    valid = pd.read_csv(run_dir / "valid_predictions.csv")
    test = pd.read_csv(run_dir / "test_predictions.csv")
    return {
        "name": run_dir.name,
        "model": summary["model"],
        "seed": int(summary["seed"]),
        "class_balanced": bool(summary["class_balanced"]),
        "valid_qwk": float((summary.get("best") or {}).get("valid_qwk", np.nan)),
        "valid_probs": valid[PROB_COLS].to_numpy(float),
        "test_probs": test[PROB_COLS].to_numpy(float),
        "valid_y": valid["label"].to_numpy(int),
        "test_y": test["label"].to_numpy(int),
    }


def weighted_probs(runs: list[dict], weights: np.ndarray, split: str) -> np.ndarray:
    stack = np.stack([r[f"{split}_probs"] for r in runs], axis=0)
    return np.tensordot(weights, stack, axes=(0, 0))


def check_labels(runs: list[dict], split: str) -> np.ndarray:
    labels = runs[0][f"{split}_y"]
    for run in runs[1:]:
        if not np.array_equal(labels, run[f"{split}_y"]):
            raise ValueError(f"{split} labels differ; cannot ensemble by row order")
    return labels


def add_row(rows: list[dict], seed: int, method: str, runs: list[dict], weights: np.ndarray) -> None:
    valid_y = check_labels(runs, "valid")
    test_y = check_labels(runs, "test")
    valid_probs = weighted_probs(runs, weights, "valid")
    test_probs = weighted_probs(runs, weights, "test")
    valid_metrics = compute_metrics(valid_y, valid_probs)
    test_metrics = compute_metrics(test_y, test_probs)
    rows.append({
        "method": method,
        "seed": seed,
        "n_models": len(runs),
        "members": "|".join(r["name"] for r in runs),
        "weights": "|".join(f"{w:.4f}" for w in weights),
        **{f"valid_{k}": v for k, v in valid_metrics.items()},
        **{f"test_{k}": v for k, v in test_metrics.items()},
    })


def best_subset_by_valid_qwk(runs: list[dict], k: int) -> list[dict]:
    best_runs = None
    best_qwk = -np.inf
    for idxs in combinations(range(len(runs)), k):
        subset = [runs[i] for i in idxs]
        weights = np.ones(k) / k
        y = check_labels(subset, "valid")
        qwk = compute_metrics(y, weighted_probs(subset, weights, "valid"))["qwk"]
        if qwk > best_qwk:
            best_qwk = qwk
            best_runs = subset
    assert best_runs is not None
    return best_runs


def random_search_weights(runs: list[dict], n_trials: int = 4000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = check_labels(runs, "valid")
    base = np.array([max(0.0, r["valid_qwk"]) for r in runs], dtype=float)
    candidates = [np.ones(len(runs)) / len(runs), base / base.sum()]
    alpha = np.clip(base, 0.1, None) * 8.0
    for _ in range(n_trials):
        candidates.append(rng.dirichlet(alpha))
    best_w = candidates[0]
    best_qwk = -np.inf
    for weights in candidates:
        qwk = compute_metrics(y, weighted_probs(runs, weights, "valid"))["qwk"]
        if qwk > best_qwk:
            best_qwk = qwk
            best_w = weights
    return best_w


def main() -> None:
    root = Path("experiment/results_dr")
    run_dirs = sorted(p for p in root.glob("paper_*") if (p / "summary.json").exists())
    runs = [load_run(p) for p in run_dirs]
    rows = []
    for seed, seed_runs_df in pd.DataFrame([{"seed": r["seed"], "i": i} for i, r in enumerate(runs)]).groupby("seed"):
        seed_runs = [runs[i] for i in seed_runs_df["i"].tolist()]
        seed_runs = sorted(seed_runs, key=lambda r: r["name"])

        add_row(rows, seed, "mean_all6", seed_runs, np.ones(len(seed_runs)) / len(seed_runs))

        valid_scores = np.array([max(0.0, r["valid_qwk"]) for r in seed_runs], dtype=float)
        add_row(rows, seed, "valid_qwk_weighted_all6", seed_runs, valid_scores / valid_scores.sum())

        top3 = sorted(seed_runs, key=lambda r: r["valid_qwk"], reverse=True)[:3]
        add_row(rows, seed, "top3_by_individual_valid", top3, np.ones(len(top3)) / len(top3))

        subset3 = best_subset_by_valid_qwk(seed_runs, k=3)
        add_row(rows, seed, "best_valid_subset3_mean", subset3, np.ones(len(subset3)) / len(subset3))

        weights = random_search_weights(seed_runs, seed=seed)
        add_row(rows, seed, "valid_random_search_all6", seed_runs, weights)

    out = pd.DataFrame(rows)
    out.to_csv(root / "ensemble_results_summary.csv", index=False)
    metric_cols = ["test_qwk", "test_macro_f1", "test_referable_auroc", "test_referable_auprc", "test_accuracy"]
    grouped = out.groupby("method")[metric_cols].agg(["mean", "std"]).reset_index()
    grouped.to_csv(root / "ensemble_results_grouped.csv", index=False)
    print(out.sort_values("test_qwk", ascending=False).to_string(index=False))
    print("\nGrouped:")
    print(grouped.to_string(index=False))


if __name__ == "__main__":
    main()
