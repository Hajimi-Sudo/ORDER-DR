from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, cohen_kappa_score, f1_score, roc_auc_score


PROB_COLS = [f"prob_grade_{i}" for i in range(5)]
SEEDS = [20260617, 20260618, 20260619]


def classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    pred = probs.argmax(axis=1)
    refer_y = (y_true >= 2).astype(int)
    refer_p = np.clip(probs[:, 2:].sum(axis=1), 0.0, 1.0)
    refer_pred = (refer_p >= 0.5).astype(int)
    tp = int(((refer_pred == 1) & (refer_y == 1)).sum())
    tn = int(((refer_pred == 0) & (refer_y == 0)).sum())
    fp = int(((refer_pred == 1) & (refer_y == 0)).sum())
    fn = int(((refer_pred == 0) & (refer_y == 1)).sum())
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true, pred, weights="quadratic")),
        "referable_auroc": float(roc_auc_score(refer_y, refer_p)),
        "referable_auprc": float(average_precision_score(refer_y, refer_p)),
        "referable_brier": float(brier_score_loss(refer_y, refer_p)),
        "referable_sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "referable_specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
    }


def ece_binary(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for left, right in zip(bins[:-1], bins[1:]):
        if right == 1.0:
            mask = (p >= left) & (p <= right)
        else:
            mask = (p >= left) & (p < right)
        if not mask.any():
            continue
        ece += mask.mean() * abs(float(y_true[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def load_probs(run_dir: Path, split: str = "test") -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(run_dir / f"{split}_predictions.csv")
    return frame["label"].to_numpy(int), frame[PROB_COLS].to_numpy(float)


def ensemble_for_seed(root: Path, seed: int) -> tuple[np.ndarray, np.ndarray]:
    run_dirs = sorted(root.glob(f"paper_*_seed{seed}"))
    run_dirs = [p for p in run_dirs if (p / "test_predictions.csv").exists()]
    labels = None
    probs = []
    for run_dir in run_dirs:
        y, p = load_probs(run_dir)
        if labels is None:
            labels = y
        elif not np.array_equal(labels, y):
            raise ValueError(f"Label order differs for {run_dir}")
        probs.append(p)
    if labels is None or len(probs) != 6:
        raise ValueError(f"Expected 6 runs for seed {seed}, found {len(probs)}")
    return labels, np.mean(np.stack(probs, axis=0), axis=0)


def risk_strata(seed: int, method: str, y: np.ndarray, probs: np.ndarray) -> list[dict]:
    refer_y = (y >= 2).astype(int)
    refer_p = np.clip(probs[:, 2:].sum(axis=1), 0.0, 1.0)
    strata = [
        ("low", 0.0, 0.33),
        ("intermediate", 0.33, 0.66),
        ("high", 0.66, 1.0),
    ]
    rows = []
    for name, left, right in strata:
        if right == 1.0:
            mask = (refer_p >= left) & (refer_p <= right)
        else:
            mask = (refer_p >= left) & (refer_p < right)
        rows.append({
            "seed": seed,
            "method": method,
            "stratum": name,
            "n": int(mask.sum()),
            "mean_predicted_risk": float(refer_p[mask].mean()) if mask.any() else np.nan,
            "observed_referable_rate": float(refer_y[mask].mean()) if mask.any() else np.nan,
        })
    return rows


def bootstrap_delta(y: np.ndarray, p_base: np.ndarray, p_ens: np.ndarray, metric: str, n_boot: int = 300, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m_base = classification_metrics(y[idx], p_base[idx])[metric]
        m_ens = classification_metrics(y[idx], p_ens[idx])[metric]
        deltas.append(m_ens - m_base)
    arr = np.array(deltas)
    return {
        "metric": metric,
        "delta_mean": float(arr.mean()),
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
    }


def main() -> None:
    root = Path("experiment/results_dr")
    metric_rows = []
    strata_rows = []
    boot_rows = []
    for seed in SEEDS:
        baseline_dir = root / f"paper_resnet18_pretrained_seed{seed}"
        y_base, p_base = load_probs(baseline_dir)
        y_ens, p_ens = ensemble_for_seed(root, seed)
        if not np.array_equal(y_base, y_ens):
            raise ValueError(f"Baseline and ensemble labels differ for seed {seed}")

        for method, probs in [("resnet18_ce", p_base), ("mean_all6_ensemble", p_ens)]:
            metrics = classification_metrics(y_base, probs)
            refer_y = (y_base >= 2).astype(int)
            metrics["referable_ece10"] = ece_binary(refer_y, np.clip(probs[:, 2:].sum(axis=1), 0.0, 1.0), n_bins=10)
            metric_rows.append({"seed": seed, "method": method, **metrics})
            strata_rows.extend(risk_strata(seed, method, y_base, probs))

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(root / "clinical_metrics_by_seed.csv", index=False)
    metrics.groupby("method").agg(["mean", "std"]).to_csv(root / "clinical_metrics_grouped.csv")
    pd.DataFrame(strata_rows).to_csv(root / "risk_strata_event_rates.csv", index=False)

    for seed in SEEDS:
        baseline_dir = root / f"paper_resnet18_pretrained_seed{seed}"
        y_base, p_base = load_probs(baseline_dir)
        y_ens, p_ens = ensemble_for_seed(root, seed)
        for metric in ["qwk", "macro_f1", "referable_auroc", "referable_auprc", "accuracy"]:
            boot_rows.append({"seed": seed, **bootstrap_delta(y_base, p_base, p_ens, metric, seed=seed)})
    pd.DataFrame(boot_rows).to_csv(root / "bootstrap_delta_ci.csv", index=False)

    print(metrics.to_string(index=False))
    print("\nBootstrap delta CI:")
    print(pd.DataFrame(boot_rows).to_string(index=False))


if __name__ == "__main__":
    main()
