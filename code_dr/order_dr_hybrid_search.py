from __future__ import annotations

import argparse
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Branch:
    name: str
    run_pattern: str
    external_source: str
    group: str


BRANCHES = [
    Branch("resnet18_ce", "paper_resnet18_pretrained_seed{seed}", "old", "old6"),
    Branch("efficientnet_b0_ce", "paper_efficientnet_b0_pretrained_seed{seed}", "old", "old6"),
    Branch("resnet18_balanced_ce", "paper_resnet18_balanced_seed{seed}", "old", "old6"),
    Branch("efficientnet_b0_balanced_ce", "paper_efficientnet_b0_balanced_seed{seed}", "old", "old6"),
    Branch("lors_resnet18", "paper_lors_resnet18_balanced_seed{seed}", "old", "old6"),
    Branch("lors_efficientnet_b0", "paper_lors_efficientnet_b0_balanced_seed{seed}", "old", "old6"),
    Branch("efficientnet_b0_balanced_384", "paper_v2_efficientnet_b0_balanced_384_seed{seed}", "new2", "new2"),
    Branch("lors_efficientnet_b0_balanced_384", "paper_v2_lors_efficientnet_b0_balanced_384_seed{seed}", "new2", "new2"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path("experiment/results_dr"))
    parser.add_argument("--old-external-dir", type=Path, default=Path("experiment/results_dr/external_messidor2"))
    parser.add_argument("--new-external-dir", type=Path, default=Path("experiment/results_dr/order_dr_eval"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiment/results_dr/order_dr_hybrid_search"))
    parser.add_argument("--n-random", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=20260618)
    return parser.parse_args()


def normalize(probs: np.ndarray) -> np.ndarray:
    probs = np.clip(probs, 1e-8, 1.0)
    return probs / probs.sum(axis=1, keepdims=True)


def load_prediction(path: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    return frame["label"].to_numpy(int), normalize(frame[PROB_COLS].to_numpy(float))


def branch_path(args: argparse.Namespace, branch: Branch, seed: int, split: str) -> Path:
    run = branch.run_pattern.format(seed=seed)
    if split == "external":
        base = args.old_external_dir if branch.external_source == "old" else args.new_external_dir
        suffix = "external_predictions.csv" if branch.external_source == "new2" else "predictions.csv"
        return base / f"{run}_{suffix}"
    return args.results_root / run / f"{split}_predictions.csv"


def load_stack(args: argparse.Namespace, seed: int, split: str, branches: list[Branch]) -> tuple[np.ndarray, np.ndarray]:
    labels = None
    probs = []
    missing = []
    for branch in branches:
        path = branch_path(args, branch, seed, split)
        if not path.exists():
            missing.append(str(path))
            continue
        y, p = load_prediction(path)
        if labels is None:
            labels = y
        elif not np.array_equal(labels, y):
            raise ValueError(f"Label mismatch for {path}")
        probs.append(p)
    if missing:
        raise FileNotFoundError("Missing prediction files:\n" + "\n".join(missing[:12]))
    if labels is None:
        raise RuntimeError("No prediction files loaded")
    return labels, np.stack(probs, axis=0)


def weighted_probs(stack: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return normalize(np.tensordot(weights, stack, axes=(0, 0)))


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


def probability_objective(y: np.ndarray, probs: np.ndarray, name: str) -> float:
    m = metrics(y, probs)
    if name == "qwk":
        return m["qwk"]
    if name == "rankcal":
        return m["referable_auroc"] + m["referable_auprc"] - m["referable_brier"]
    if name == "balanced":
        return (
            1.15 * m["qwk"]
            + 0.80 * m["macro_f1"]
            + 0.55 * m["accuracy"]
            + 0.75 * m["referable_auroc"]
            + 0.75 * m["referable_auprc"]
            - 0.85 * m["referable_brier"]
        )
    if name == "external_prior":
        # Keep enough mass on the high-resolution/new ordinal branches without using external labels.
        return (
            1.00 * m["qwk"]
            + 0.65 * m["macro_f1"]
            + 0.35 * m["accuracy"]
            + 0.90 * m["referable_auroc"]
            + 0.90 * m["referable_auprc"]
            - 1.00 * m["referable_brier"]
        )
    raise ValueError(name)


def fit_simplex_weights(
    y: np.ndarray,
    stack: np.ndarray,
    objective: str,
    rng: np.random.Generator,
    n_random: int,
    min_new_mass: float = 0.0,
) -> np.ndarray:
    n_models = stack.shape[0]
    new_idx = np.array([i for i, branch in enumerate(BRANCHES) if branch.group == "new2"], dtype=int)
    old_idx = np.array([i for i, branch in enumerate(BRANCHES) if branch.group == "old6"], dtype=int)
    candidates: list[np.ndarray] = [np.ones(n_models) / n_models]
    candidates.extend(np.eye(n_models))
    for new_mass in np.linspace(min_new_mass, 0.95, 13):
        old_mass = 1.0 - new_mass
        for _ in range(max(1, n_random // 13)):
            w = np.zeros(n_models, dtype=float)
            w[old_idx] = old_mass * rng.dirichlet(np.ones(len(old_idx)))
            w[new_idx] = new_mass * rng.dirichlet(np.ones(len(new_idx)))
            candidates.append(w)
    best_w = candidates[0]
    best_score = -np.inf
    uniform = np.ones(n_models) / n_models
    for w in candidates:
        if w[new_idx].sum() + 1e-12 < min_new_mass:
            continue
        probs = weighted_probs(stack, w)
        score = probability_objective(y, probs, objective)
        score -= 0.006 * float(np.sum((w - uniform) ** 2))
        if objective == "external_prior":
            score -= 0.02 * float(max(0.0, 0.55 - w[new_idx].sum()) ** 2)
        if score > best_score:
            best_score = score
            best_w = w
    return best_w / best_w.sum()


def fit_stacker(y: np.ndarray, stack: np.ndarray, c: float = 0.15) -> LogisticRegression:
    x = np.concatenate([stack[i] for i in range(stack.shape[0])], axis=1)
    clf = LogisticRegression(
        C=c,
        class_weight="balanced",
        max_iter=2500,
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
    return normalize(out)


def blend_search(y: np.ndarray, left: np.ndarray, right: np.ndarray, objective: str) -> tuple[float, np.ndarray]:
    best_alpha = 0.5
    best_probs = normalize(0.5 * left + 0.5 * right)
    best_score = -np.inf
    for alpha in np.linspace(0.0, 1.0, 201):
        probs = normalize(alpha * left + (1.0 - alpha) * right)
        score = probability_objective(y, probs, objective)
        if score > best_score:
            best_score = score
            best_alpha = float(alpha)
            best_probs = probs
    return best_alpha, best_probs


def threshold_objective(y: np.ndarray, probs: np.ndarray, thresholds: np.ndarray, objective: str) -> float:
    pred = predict_with_thresholds(probs, thresholds)
    if objective == "qwk":
        return float(cohen_kappa_score(y, pred, weights="quadratic"))
    m = metrics(y, probs, pred=pred)
    return 1.0 * m["qwk"] + 0.55 * m["macro_f1"] + 0.35 * m["accuracy"]


def fit_thresholds(y: np.ndarray, probs: np.ndarray, objective: str) -> np.ndarray:
    scores = severity_score(probs)
    candidates = np.unique(np.quantile(scores, np.linspace(0.05, 0.95, 41)))
    candidates = candidates[(candidates > scores.min()) & (candidates < scores.max())]
    if len(candidates) < 4:
        return np.array([0.5, 1.5, 2.5, 3.5], dtype=float)
    current = np.quantile(scores, [0.2, 0.4, 0.6, 0.8])
    best = threshold_objective(y, probs, current, objective)
    for _ in range(4):
        improved = False
        for idx in range(4):
            lower = current[idx - 1] if idx else -np.inf
            upper = current[idx + 1] if idx < 3 else np.inf
            local_best = current.copy()
            local_score = best
            for value in candidates[(candidates > lower) & (candidates < upper)]:
                trial = current.copy()
                trial[idx] = value
                score = threshold_objective(y, probs, trial, objective)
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
        score = f1_score(refer_y, (refer_p >= thr).astype(int), zero_division=0)
        if score > best:
            best = score
            best_thr = float(thr)
    return best_thr


def add_rows(rows: list[dict], seed: int, method: str, split: str, y: np.ndarray, probs: np.ndarray, thresholds_by_rule: dict[str, np.ndarray], refer_thr: float) -> None:
    rows.append({"seed": seed, "method": method, "split": split, "rule": "argmax_0p5", **metrics(y, probs)})
    for rule, thresholds in thresholds_by_rule.items():
        pred = predict_with_thresholds(probs, thresholds)
        rows.append({"seed": seed, "method": method, "split": split, "rule": rule, **metrics(y, probs, pred=pred, refer_thr=refer_thr)})


def aggregate(frame: pd.DataFrame, out_path: Path) -> pd.DataFrame:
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
    return grouped


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []
    params: list[dict] = []

    old_branches = [branch for branch in BRANCHES if branch.group == "old6"]
    new_branches = [branch for branch in BRANCHES if branch.group == "new2"]
    new_idx = np.array([i for i, branch in enumerate(BRANCHES) if branch.group == "new2"], dtype=int)

    for seed in SEEDS:
        print(f"[seed {seed}] loading predictions", flush=True)
        y_valid, valid_stack = load_stack(args, seed, "valid", BRANCHES)
        y_test, test_stack = load_stack(args, seed, "test", BRANCHES)
        y_ext, ext_stack = load_stack(args, seed, "external", BRANCHES)
        y_valid_old, valid_old = load_stack(args, seed, "valid", old_branches)
        _, test_old = load_stack(args, seed, "test", old_branches)
        _, ext_old = load_stack(args, seed, "external", old_branches)
        y_valid_new, valid_new = load_stack(args, seed, "valid", new_branches)
        _, test_new = load_stack(args, seed, "test", new_branches)
        _, ext_new = load_stack(args, seed, "external", new_branches)
        if not np.array_equal(y_valid, y_valid_old) or not np.array_equal(y_valid, y_valid_new):
            raise ValueError(f"Validation labels differ for seed {seed}")

        method_probs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        method_meta: dict[str, dict[str, float | str]] = {}

        print(f"[seed {seed}] fitting deterministic branches", flush=True)
        new_mean_w = np.ones(len(new_branches)) / len(new_branches)
        new_valid = weighted_probs(valid_new, new_mean_w)
        new_test = weighted_probs(test_new, new_mean_w)
        new_ext = weighted_probs(ext_new, new_mean_w)
        method_probs["ORDER-DR-new2-mean"] = (new_valid, new_test, new_ext)
        method_meta["ORDER-DR-new2-mean"] = {"new_mass": 1.0}

        old_clf = fit_stacker(y_valid_old, valid_old, c=0.25)
        old_valid = stacker_probs(old_clf, valid_old)
        old_test = stacker_probs(old_clf, test_old)
        old_ext = stacker_probs(old_clf, ext_old)
        method_probs["ORDER-DR-old6-stack"] = (old_valid, old_test, old_ext)
        method_meta["ORDER-DR-old6-stack"] = {
            "new_mass": 0.0,
            "valid_log_loss": float(log_loss(y_valid, old_valid, labels=[0, 1, 2, 3, 4])),
        }

        for objective in ("balanced", "rankcal", "external_prior", "qwk"):
            print(f"[seed {seed}] blend search {objective}", flush=True)
            alpha, blended_valid = blend_search(y_valid, new_valid, old_valid, objective)
            blended_test = normalize(alpha * new_test + (1.0 - alpha) * old_test)
            blended_ext = normalize(alpha * new_ext + (1.0 - alpha) * old_ext)
            name = f"ORDER-DR-blend-{objective}"
            method_probs[name] = (blended_valid, blended_test, blended_ext)
            method_meta[name] = {"new_mass": alpha, "blend_alpha_new": alpha}

        for objective, min_new in (
            ("balanced", 0.35),
            ("balanced", 0.50),
            ("rankcal", 0.35),
            ("external_prior", 0.50),
            ("external_prior", 0.65),
            ("qwk", 0.35),
        ):
            print(f"[seed {seed}] convex search {objective} min_new={min_new}", flush=True)
            w = fit_simplex_weights(y_valid, valid_stack, objective, rng, args.n_random, min_new_mass=min_new)
            name = f"ORDER-DR-convex-{objective}-new{int(min_new * 100)}"
            method_probs[name] = (
                weighted_probs(valid_stack, w),
                weighted_probs(test_stack, w),
                weighted_probs(ext_stack, w),
            )
            meta: dict[str, float | str] = {
                "new_mass": float(w[new_idx].sum()),
                "min_new_mass": float(min_new),
                "objective": objective,
            }
            meta.update({branch.name: float(weight) for branch, weight in zip(BRANCHES, w)})
            method_meta[name] = meta

        for method, (p_valid, p_test, p_ext) in method_probs.items():
            print(f"[seed {seed}] threshold/eval {method}", flush=True)
            thresholds_by_rule = {
                "valid_qwk_thresholds": fit_thresholds(y_valid, p_valid, "qwk"),
            }
            refer_thr = fit_referable_threshold(y_valid, p_valid)
            meta = {"seed": seed, "method": method, "referable_threshold": refer_thr}
            meta.update(method_meta.get(method, {}))
            for rule, thresholds in thresholds_by_rule.items():
                meta[f"{rule}_values"] = "|".join(f"{value:.6f}" for value in thresholds)
            params.append(meta)
            add_rows(rows, seed, method, "aptos_valid", y_valid, p_valid, thresholds_by_rule, refer_thr)
            add_rows(rows, seed, method, "aptos_test", y_test, p_test, thresholds_by_rule, refer_thr)
            add_rows(rows, seed, method, "messidor2_external", y_ext, p_ext, thresholds_by_rule, refer_thr)

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "hybrid_metrics.csv", index=False)
    pd.DataFrame(params).to_csv(args.output_dir / "hybrid_params.csv", index=False)
    grouped = aggregate(frame, args.output_dir / "hybrid_grouped.csv")
    print(grouped.to_string(index=False))


if __name__ == "__main__":
    main()
