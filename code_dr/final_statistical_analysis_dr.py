from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)


PROB_COLS = [f"prob_grade_{i}" for i in range(5)]
GRADE_VALUES = np.arange(5, dtype=float)
SEEDS = [20260617, 20260618, 20260619]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", type=Path, default=Path("experiment/results_dr"))
    p.add_argument("--external-dir", type=Path, default=Path("experiment/results_dr/external_messidor2"))
    p.add_argument("--threshold-dir", type=Path, default=Path("experiment/results_dr/threshold_calibration"))
    p.add_argument("--output-dir", type=Path, default=Path("experiment/results_dr/final_analysis"))
    p.add_argument("--n-bootstrap", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=20260618)
    p.add_argument("--bootstrap-workers", type=int, default=8)
    return p.parse_args()


def severity_score(probs: np.ndarray) -> np.ndarray:
    return probs @ GRADE_VALUES


def predict_with_thresholds(probs: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.digitize(severity_score(probs), thresholds).astype(int)


def classification_metrics(
    y: np.ndarray,
    probs: np.ndarray,
    pred: np.ndarray,
    refer_threshold: float,
) -> dict[str, float]:
    refer_y = (y >= 2).astype(int)
    refer_p = np.clip(probs[:, 2:].sum(axis=1), 0.0, 1.0)
    refer_pred = (refer_p >= refer_threshold).astype(int)
    tp = int(((refer_pred == 1) & (refer_y == 1)).sum())
    tn = int(((refer_pred == 0) & (refer_y == 0)).sum())
    fp = int(((refer_pred == 1) & (refer_y == 0)).sum())
    fn = int(((refer_pred == 0) & (refer_y == 1)).sum())
    return {
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "referable_auroc": float(roc_auc_score(refer_y, refer_p)),
        "referable_auprc": float(average_precision_score(refer_y, refer_p)),
        "referable_brier": float(brier_score_loss(refer_y, refer_p)),
        "referable_sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "referable_specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
    }


def load_prediction(path: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    frame = pd.read_csv(path)
    return frame["label"].to_numpy(int), frame[PROB_COLS].to_numpy(float), frame


def mean_local_probs(run_dirs: list[Path], split: str) -> tuple[np.ndarray, np.ndarray]:
    labels = None
    probs = []
    for run_dir in run_dirs:
        y, p, _ = load_prediction(run_dir / f"{split}_predictions.csv")
        if labels is None:
            labels = y
        elif not np.array_equal(labels, y):
            raise ValueError(f"Label order differs in {run_dir}")
        probs.append(p)
    assert labels is not None
    return labels, np.mean(np.stack(probs, axis=0), axis=0)


def mean_external_probs(paths: list[Path]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    labels = None
    probs = []
    first_frame = None
    for path in paths:
        y, p, frame = load_prediction(path)
        if labels is None:
            labels = y
            first_frame = frame
        elif not np.array_equal(labels, y):
            raise ValueError(f"External label order differs in {path}")
        probs.append(p)
    assert labels is not None and first_frame is not None
    return labels, np.mean(np.stack(probs, axis=0), axis=0), first_frame


def run_dirs_for_method(root: Path, seed: int, method: str) -> list[Path]:
    names_by_method = {
        "resnet18_ce": [f"paper_resnet18_pretrained_seed{seed}"],
        "ce_ensemble4": [
            f"paper_resnet18_pretrained_seed{seed}",
            f"paper_efficientnet_b0_pretrained_seed{seed}",
            f"paper_resnet18_balanced_seed{seed}",
            f"paper_efficientnet_b0_balanced_seed{seed}",
        ],
        "lors_ensemble2": [
            f"paper_lors_resnet18_balanced_seed{seed}",
            f"paper_lors_efficientnet_b0_balanced_seed{seed}",
        ],
        "ore_mean_all6": [
            f"paper_efficientnet_b0_balanced_seed{seed}",
            f"paper_efficientnet_b0_pretrained_seed{seed}",
            f"paper_lors_efficientnet_b0_balanced_seed{seed}",
            f"paper_lors_resnet18_balanced_seed{seed}",
            f"paper_resnet18_balanced_seed{seed}",
            f"paper_resnet18_pretrained_seed{seed}",
        ],
    }
    return [root / name for name in names_by_method[method]]


def external_paths_for_method(external_dir: Path, seed: int, method: str) -> list[Path]:
    return [external_dir / f"{p.name}_predictions.csv" for p in run_dirs_for_method(Path("experiment/results_dr"), seed, method)]


def load_thresholds(threshold_dir: Path) -> dict[tuple[int, str], tuple[np.ndarray, float]]:
    frame = pd.read_csv(threshold_dir / "threshold_parameters.csv")
    out = {}
    for row in frame.itertuples(index=False):
        thresholds = np.array([float(x) for x in row.thresholds.split("|")], dtype=float)
        out[(int(row.seed), str(row.method))] = (thresholds, float(row.referable_threshold))
    return out


def predictions_for_rule(
    y: np.ndarray,
    probs: np.ndarray,
    seed: int,
    method: str,
    rule: str,
    thresholds: dict[tuple[int, str], tuple[np.ndarray, float]],
) -> tuple[np.ndarray, float]:
    if rule == "argmax_0p5":
        return probs.argmax(axis=1), 0.5
    grade_thresholds, refer_threshold = thresholds[(seed, method)]
    return predict_with_thresholds(probs, grade_thresholds), refer_threshold


def bootstrap_delta(
    y: np.ndarray,
    base_probs: np.ndarray,
    ore_probs: np.ndarray,
    base_pred: np.ndarray,
    ore_pred: np.ndarray,
    base_refer_thr: float,
    ore_refer_thr: float,
    metric: str,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        base = classification_metrics(y[idx], base_probs[idx], base_pred[idx], base_refer_thr)[metric]
        ore = classification_metrics(y[idx], ore_probs[idx], ore_pred[idx], ore_refer_thr)[metric]
        deltas.append(ore - base)
    arr = np.asarray(deltas, dtype=float)
    return {
        "delta_mean": float(arr.mean()),
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
        "p_delta_le_0": float((arr <= 0).mean()),
    }


def bootstrap_deltas_all_metrics(
    y: np.ndarray,
    base_probs: np.ndarray,
    ore_probs: np.ndarray,
    base_pred: np.ndarray,
    ore_pred: np.ndarray,
    base_refer_thr: float,
    ore_refer_thr: float,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, dict[str, float]]:
    metrics = [
        "qwk",
        "macro_f1",
        "accuracy",
        "referable_auroc",
        "referable_auprc",
        "referable_brier",
        "referable_sensitivity",
        "referable_specificity",
    ]
    deltas = {metric: [] for metric in metrics}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        base = classification_metrics(y[idx], base_probs[idx], base_pred[idx], base_refer_thr)
        ore = classification_metrics(y[idx], ore_probs[idx], ore_pred[idx], ore_refer_thr)
        for metric in metrics:
            deltas[metric].append(ore[metric] - base[metric])
    out = {}
    for metric, values in deltas.items():
        arr = np.asarray(values, dtype=float)
        out[metric] = {
            "delta_mean": float(arr.mean()),
            "ci_low": float(np.quantile(arr, 0.025)),
            "ci_high": float(np.quantile(arr, 0.975)),
            "p_delta_le_0": float((arr <= 0).mean()),
        }
    return out


def bootstrap_task(task: dict) -> list[dict]:
    rng = np.random.default_rng(task["rng_seed"])
    boot_by_metric = bootstrap_deltas_all_metrics(
        task["y"],
        task["base_probs"],
        task["ore_probs"],
        task["base_pred"],
        task["ore_pred"],
        task["base_refer_thr"],
        task["ore_refer_thr"],
        task["n_bootstrap"],
        rng,
    )
    rows = []
    for metric, stats in boot_by_metric.items():
        rows.append({
            "seed": task["seed"],
            "split": task["split"],
            "prediction_rule": task["prediction_rule"],
            "comparison": "ore_mean_all6_minus_resnet18_ce",
            "metric": metric,
            **stats,
        })
    return rows


def add_confusion_rows(rows: list[dict], seed: int, split: str, method: str, rule: str, y: np.ndarray, pred: np.ndarray) -> None:
    cm = confusion_matrix(y, pred, labels=list(range(5)))
    recalls = recall_score(y, pred, labels=list(range(5)), average=None, zero_division=0)
    for true_grade in range(5):
        rows.append({
            "seed": seed,
            "split": split,
            "method": method,
            "prediction_rule": rule,
            "true_grade": true_grade,
            "per_class_recall": float(recalls[true_grade]),
        })
        for pred_grade in range(5):
            rows.append({
                "seed": seed,
                "split": split,
                "method": method,
                "prediction_rule": rule,
                "true_grade": true_grade,
                "pred_grade": pred_grade,
                "count": int(cm[true_grade, pred_grade]),
            })


def plot_mean_confusion(confusion_frame: pd.DataFrame, output_dir: Path) -> None:
    cm_rows = confusion_frame.dropna(subset=["pred_grade", "count"]).copy()
    selected = cm_rows[
        (cm_rows["method"].isin(["resnet18_ce", "ore_mean_all6"]))
        & (cm_rows["split"].isin(["aptos_test", "messidor2_external"]))
    ]
    for (split, rule), group in selected.groupby(["split", "prediction_rule"]):
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
        for ax, method in zip(axes, ["resnet18_ce", "ore_mean_all6"]):
            sub = group[group["method"] == method]
            mat = np.zeros((5, 5), dtype=float)
            for row in sub.itertuples(index=False):
                mat[int(row.true_grade), int(row.pred_grade)] += float(row.count)
            mat /= max(1, len(sub["seed"].unique()))
            im = ax.imshow(mat, cmap="Blues")
            ax.set_title(method)
            ax.set_xlabel("Predicted grade")
            ax.set_ylabel("True grade")
            ax.set_xticks(range(5))
            ax.set_yticks(range(5))
            for i in range(5):
                for j in range(5):
                    ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(f"{split} / {rule}")
        fig.savefig(output_dir / f"confusion_{split}_{rule}.png", dpi=200)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    thresholds = load_thresholds(args.threshold_dir)
    methods = ["resnet18_ce", "ce_ensemble4", "lors_ensemble2", "ore_mean_all6"]
    rules = ["argmax_0p5", "valid_qwk_thresholds_and_referable_f1"]
    splits = ["aptos_test", "messidor2_external"]
    metrics_rows = []
    confusion_rows = []
    bootstrap_tasks = []

    for seed in SEEDS:
        cache = {}
        for method in methods:
            y_test, p_test = mean_local_probs(run_dirs_for_method(args.results_root, seed, method), "test")
            y_ext, p_ext, _ = mean_external_probs(external_paths_for_method(args.external_dir, seed, method))
            cache[(method, "aptos_test")] = (y_test, p_test)
            cache[(method, "messidor2_external")] = (y_ext, p_ext)
            for split, y, probs in [("aptos_test", y_test, p_test), ("messidor2_external", y_ext, p_ext)]:
                for rule in rules:
                    pred, refer_thr = predictions_for_rule(y, probs, seed, method, rule, thresholds)
                    metrics_rows.append({
                        "seed": seed,
                        "split": split,
                        "method": method,
                        "prediction_rule": rule,
                        **classification_metrics(y, probs, pred, refer_thr),
                    })
                    add_confusion_rows(confusion_rows, seed, split, method, rule, y, pred)

        for split in splits:
            y, base_probs = cache[("resnet18_ce", split)]
            y_ore, ore_probs = cache[("ore_mean_all6", split)]
            if not np.array_equal(y, y_ore):
                raise ValueError(f"Label mismatch for seed={seed}, split={split}")
            for rule in rules:
                base_pred, base_thr = predictions_for_rule(y, base_probs, seed, "resnet18_ce", rule, thresholds)
                ore_pred, ore_thr = predictions_for_rule(y, ore_probs, seed, "ore_mean_all6", rule, thresholds)
                bootstrap_tasks.append({
                    "seed": seed,
                    "split": split,
                    "prediction_rule": rule,
                    "y": y,
                    "base_probs": base_probs,
                    "ore_probs": ore_probs,
                    "base_pred": base_pred,
                    "ore_pred": ore_pred,
                    "base_refer_thr": base_thr,
                    "ore_refer_thr": ore_thr,
                    "n_bootstrap": args.n_bootstrap,
                    "rng_seed": args.bootstrap_seed + len(bootstrap_tasks) * 1009,
                })

    metrics = pd.DataFrame(metrics_rows)
    confusion = pd.DataFrame(confusion_rows)
    boot_rows = []
    workers = max(1, min(args.bootstrap_workers, len(bootstrap_tasks)))
    if workers == 1:
        for task in bootstrap_tasks:
            boot_rows.extend(bootstrap_task(task))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(bootstrap_task, task) for task in bootstrap_tasks]
            for future in as_completed(futures):
                boot_rows.extend(future.result())
    bootstrap = pd.DataFrame(boot_rows)
    metrics.to_csv(args.output_dir / "final_metrics_by_seed.csv", index=False)
    metrics.groupby(["split", "prediction_rule", "method"]).agg(["mean", "std"]).to_csv(args.output_dir / "final_metrics_grouped.csv")
    confusion.to_csv(args.output_dir / "confusion_and_recall_by_seed.csv", index=False)
    bootstrap.to_csv(args.output_dir / "paired_bootstrap_ore_vs_resnet18.csv", index=False)
    bootstrap.groupby(["split", "prediction_rule", "metric"])[["delta_mean", "ci_low", "ci_high", "p_delta_le_0"]].agg(["mean", "std"]).to_csv(
        args.output_dir / "paired_bootstrap_grouped.csv"
    )
    plot_mean_confusion(confusion, args.output_dir)
    summary = {
        "n_bootstrap": args.n_bootstrap,
        "seeds": SEEDS,
        "outputs": [
            "final_metrics_by_seed.csv",
            "final_metrics_grouped.csv",
            "confusion_and_recall_by_seed.csv",
            "paired_bootstrap_ore_vs_resnet18.csv",
            "paired_bootstrap_grouped.csv",
            "confusion_*.png",
        ],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
