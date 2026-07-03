from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    f1_score,
    log_loss,
    roc_auc_score,
)


PROB_COLS = [f"prob_grade_{i}" for i in range(5)]
GRADES = np.arange(5, dtype=float)
SEEDS = [20260617, 20260618, 20260619]
BRANCHES = [
    ("resnet18_ce", "paper_resnet18_pretrained_seed{seed}"),
    ("efficientnet_b0_ce", "paper_efficientnet_b0_pretrained_seed{seed}"),
    ("resnet18_balanced_ce", "paper_resnet18_balanced_seed{seed}"),
    ("efficientnet_b0_balanced_ce", "paper_efficientnet_b0_balanced_seed{seed}"),
    ("lors_resnet18", "paper_lors_resnet18_balanced_seed{seed}"),
    ("lors_efficientnet_b0", "paper_lors_efficientnet_b0_balanced_seed{seed}"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path("experiment/results_dr"))
    parser.add_argument("--external-dir", type=Path, default=Path("experiment/results_dr/external_messidor2"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiment/results_dr/core_dr_w"))
    parser.add_argument("--n-random", type=int, default=40000)
    parser.add_argument("--seed", type=int, default=20260618)
    return parser.parse_args()


def load_prediction(path: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    frame = pd.read_csv(path)
    return frame["label"].to_numpy(int), frame[PROB_COLS].to_numpy(float), frame


def load_branch_stack(results_root: Path, external_dir: Path, seed: int, split: str) -> tuple[np.ndarray, np.ndarray]:
    labels = None
    probs = []
    for _, pattern in BRANCHES:
        run_name = pattern.format(seed=seed)
        if split == "external":
            path = external_dir / f"{run_name}_predictions.csv"
        else:
            path = results_root / run_name / f"{split}_predictions.csv"
        y, p, _ = load_prediction(path)
        if labels is None:
            labels = y
        elif not np.array_equal(labels, y):
            raise ValueError(f"Label mismatch: {path}")
        probs.append(p)
    if labels is None:
        raise RuntimeError("No branches loaded")
    return labels, np.stack(probs, axis=0)


def weighted_probs(stack: np.ndarray, weights: np.ndarray) -> np.ndarray:
    out = np.tensordot(weights, stack, axes=(0, 0))
    out = np.clip(out, 1e-8, 1.0)
    out = out / out.sum(axis=1, keepdims=True)
    return out


def severity_score(probs: np.ndarray) -> np.ndarray:
    return probs @ GRADES


def predict_with_thresholds(scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.digitize(scores, thresholds).astype(int)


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
    out = {
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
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


def metric_objective(y: np.ndarray, probs: np.ndarray, objective: str) -> float:
    m = metrics(y, probs)
    if objective == "qwk":
        return m["qwk"]
    if objective == "rankcal":
        return m["referable_auroc"] + m["referable_auprc"] - m["referable_brier"]
    if objective == "composite":
        return (
            1.25 * m["qwk"]
            + 0.75 * m["macro_f1"]
            + 0.75 * m["referable_auroc"]
            + 0.75 * m["referable_auprc"]
            - 0.75 * m["referable_brier"]
            + 0.25 * m["accuracy"]
        )
    raise ValueError(objective)


def fit_simplex_weights(y: np.ndarray, stack: np.ndarray, objective: str, n_random: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_models = stack.shape[0]
    candidates = [np.ones(n_models) / n_models]
    candidates.extend(np.eye(n_models))
    for alpha in (0.25, 0.5, 1.0, 2.0, 5.0):
        candidates.extend(rng.dirichlet(np.ones(n_models) * alpha, size=max(1, n_random // 5)))
    best_w = candidates[0]
    best_score = -np.inf
    for w in candidates:
        p = weighted_probs(stack, np.asarray(w, dtype=float))
        score = metric_objective(y, p, objective)
        # Mild parsimony penalty discourages fully unstable one-branch collapse.
        score -= 0.01 * float(np.sum((w - (1.0 / n_models)) ** 2))
        if score > best_score:
            best_score = score
            best_w = np.asarray(w, dtype=float)
    return best_w / best_w.sum()


def fit_qwk_thresholds(y: np.ndarray, probs: np.ndarray) -> np.ndarray:
    scores = severity_score(probs)
    candidates = np.unique(np.quantile(scores, np.linspace(0.02, 0.98, 97)))
    candidates = candidates[(candidates > scores.min()) & (candidates < scores.max())]
    if len(candidates) < 4:
        return np.array([0.5, 1.5, 2.5, 3.5], dtype=float)
    current = np.quantile(scores, [0.2, 0.4, 0.6, 0.8])
    best = cohen_kappa_score(y, predict_with_thresholds(scores, current), weights="quadratic")
    for _ in range(8):
        improved = False
        for idx in range(4):
            lower = current[idx - 1] if idx else -np.inf
            upper = current[idx + 1] if idx < 3 else np.inf
            local_best = current.copy()
            local_score = best
            for value in candidates[(candidates > lower) & (candidates < upper)]:
                trial = current.copy()
                trial[idx] = value
                score = cohen_kappa_score(y, predict_with_thresholds(scores, trial), weights="quadratic")
                if score > local_score:
                    local_score = score
                    local_best = trial
            if local_score > best:
                current = local_best
                best = local_score
                improved = True
        if not improved:
            break
    return current


def fit_referable_threshold(y: np.ndarray, probs: np.ndarray) -> float:
    refer_y = (y >= 2).astype(int)
    refer_p = np.clip(probs[:, 2:].sum(axis=1), 0.0, 1.0)
    grid = np.unique(np.concatenate([np.linspace(0.05, 0.95, 181), np.quantile(refer_p, np.linspace(0.01, 0.99, 99))]))
    best_thr = 0.5
    best = -np.inf
    for thr in grid:
        pred = (refer_p >= thr).astype(int)
        score = f1_score(refer_y, pred, zero_division=0)
        if score > best:
            best = score
            best_thr = float(thr)
    return best_thr


def fit_stacker(y: np.ndarray, stack: np.ndarray) -> LogisticRegression:
    x = np.concatenate([stack[i] for i in range(stack.shape[0])], axis=1)
    clf = LogisticRegression(
        C=0.25,
        class_weight="balanced",
        max_iter=2000,
        solver="lbfgs",
        random_state=17,
    )
    clf.fit(x, y)
    return clf


def stacker_probs(clf: LogisticRegression, stack: np.ndarray) -> np.ndarray:
    x = np.concatenate([stack[i] for i in range(stack.shape[0])], axis=1)
    probs = clf.predict_proba(x)
    out = np.zeros((len(x), 5), dtype=float)
    for col, cls in enumerate(clf.classes_):
        out[:, int(cls)] = probs[:, col]
    out = np.clip(out, 1e-8, 1.0)
    return out / out.sum(axis=1, keepdims=True)


def add_rows(rows: list[dict], seed: int, method: str, split: str, y: np.ndarray, probs: np.ndarray, thresholds: np.ndarray, refer_thr: float) -> None:
    rows.append({"seed": seed, "method": method, "split": split, "rule": "argmax_0p5", **metrics(y, probs)})
    pred_cal = predict_with_thresholds(severity_score(probs), thresholds)
    rows.append({"seed": seed, "method": method, "split": split, "rule": "valid_qwk_thresholds", **metrics(y, probs, pred=pred_cal, refer_thr=refer_thr)})


def aggregate(frame: pd.DataFrame, out_path: Path) -> None:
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
    grouped.to_csv(out_path, index=False)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    params: list[dict] = []

    for seed in SEEDS:
        y_valid, valid_stack = load_branch_stack(args.results_root, args.external_dir, seed, "valid")
        y_test, test_stack = load_branch_stack(args.results_root, args.external_dir, seed, "test")
        y_ext, ext_stack = load_branch_stack(args.results_root, args.external_dir, seed, "external")

        methods: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        ew = np.ones(len(BRANCHES)) / len(BRANCHES)
        methods.append(("core_dr_ew", weighted_probs(valid_stack, ew), weighted_probs(test_stack, ew), weighted_probs(ext_stack, ew)))
        params.append({"seed": seed, "method": "core_dr_ew", **{name: weight for (name, _), weight in zip(BRANCHES, ew)}})

        for objective in ("qwk", "rankcal", "composite"):
            w = fit_simplex_weights(y_valid, valid_stack, objective, args.n_random, args.seed + seed + len(objective))
            name = f"core_dr_w_{objective}"
            methods.append((name, weighted_probs(valid_stack, w), weighted_probs(test_stack, w), weighted_probs(ext_stack, w)))
            params.append({"seed": seed, "method": name, **{branch_name: weight for (branch_name, _), weight in zip(BRANCHES, w)}})

        clf = fit_stacker(y_valid, valid_stack)
        methods.append(("core_dr_stack", stacker_probs(clf, valid_stack), stacker_probs(clf, test_stack), stacker_probs(clf, ext_stack)))
        params.append({"seed": seed, "method": "core_dr_stack", "valid_log_loss": log_loss(y_valid, stacker_probs(clf, valid_stack), labels=[0, 1, 2, 3, 4])})

        for method, p_valid, p_test, p_ext in methods:
            thresholds = fit_qwk_thresholds(y_valid, p_valid)
            refer_thr = fit_referable_threshold(y_valid, p_valid)
            add_rows(rows, seed, method, "aptos_valid", y_valid, p_valid, thresholds, refer_thr)
            add_rows(rows, seed, method, "aptos_test", y_test, p_test, thresholds, refer_thr)
            add_rows(rows, seed, method, "messidor2_external", y_ext, p_ext, thresholds, refer_thr)

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "core_dr_w_metrics.csv", index=False)
    aggregate(frame, args.output_dir / "core_dr_w_grouped.csv")
    pd.DataFrame(params).to_csv(args.output_dir / "core_dr_w_weights.csv", index=False)


if __name__ == "__main__":
    main()
