from __future__ import annotations

import argparse
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Candidate:
    name: str
    run: str
    external_dir: str
    external_suffix: str


CANDIDATES = [
    Candidate("resnet18_ce", "paper_resnet18_pretrained_seed20260617", "external_messidor2", "predictions.csv"),
    Candidate("efficientnet_b0_ce", "paper_efficientnet_b0_pretrained_seed20260617", "external_messidor2", "predictions.csv"),
    Candidate("resnet18_balanced_ce", "paper_resnet18_balanced_seed20260617", "external_messidor2", "predictions.csv"),
    Candidate("efficientnet_b0_balanced_ce", "paper_efficientnet_b0_balanced_seed20260617", "external_messidor2", "predictions.csv"),
    Candidate("lors_resnet18", "paper_lors_resnet18_balanced_seed20260617", "external_messidor2", "predictions.csv"),
    Candidate("lors_efficientnet_b0", "paper_lors_efficientnet_b0_balanced_seed20260617", "external_messidor2", "predictions.csv"),
    Candidate("efficientnet_b0_384", "paper_v2_efficientnet_b0_balanced_384_seed20260617", "order_dr_eval", "external_predictions.csv"),
    Candidate("lors_efficientnet_b0_384", "paper_v2_lors_efficientnet_b0_balanced_384_seed20260617", "order_dr_eval", "external_predictions.csv"),
    Candidate("cora_dr_standard", "paper_cora_dr_efficientnet_b0_standard_384_seed20260617", "cora_dr_eval", "external_predictions.csv"),
    Candidate("cora_dr_dg", "paper_cora_dr_efficientnet_b0_dg_384_seed20260617", "cora_dr_eval", "external_predictions.csv"),
    Candidate("order_dr_dg_convnext", "paper_dg_order_dr_dg_convnext_tiny_448_seed20260617", "order_dr_dg_eval", "external_predictions.csv"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path("experiment/results_dr"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiment/results_dr/cora_fusion_search"))
    parser.add_argument("--n-random", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20260619)
    return parser.parse_args()


def normalize(probs: np.ndarray) -> np.ndarray:
    probs = np.clip(probs, 1e-8, 1.0)
    return probs / probs.sum(axis=1, keepdims=True)


def load_prediction(path: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    return frame["label"].to_numpy(int), normalize(frame[PROB_COLS].to_numpy(float))


def prediction_path(root: Path, candidate: Candidate, split: str) -> Path:
    if split == "external":
        return root / candidate.external_dir / f"{candidate.run}_{candidate.external_suffix}"
    return root / candidate.run / f"{split}_predictions.csv"


def load_split(root: Path, split: str, candidates: list[Candidate]) -> tuple[np.ndarray, np.ndarray]:
    labels = None
    probs = []
    missing = []
    for candidate in candidates:
        path = prediction_path(root, candidate, split)
        if not path.exists():
            missing.append(str(path))
            continue
        y, p = load_prediction(path)
        if labels is None:
            labels = y
        elif not np.array_equal(labels, y):
            raise ValueError(f"Label mismatch in {split}: {path}")
        probs.append(p)
    if missing:
        raise FileNotFoundError("Missing prediction files:\n" + "\n".join(missing))
    if labels is None:
        raise RuntimeError(f"No predictions loaded for split={split}")
    return labels, np.stack(probs, axis=0)


def weighted_probs(stack: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return normalize(np.tensordot(weights, stack, axes=(0, 0)))


def severity_score(probs: np.ndarray) -> np.ndarray:
    return probs @ GRADES


def predict_with_thresholds(probs: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.digitize(severity_score(probs), thresholds).astype(int)


def metric_row(y: np.ndarray, probs: np.ndarray, pred: np.ndarray | None = None, refer_thr: float = 0.5) -> dict[str, float]:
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


def objective(y: np.ndarray, probs: np.ndarray, name: str) -> float:
    m = metric_row(y, probs)
    if name == "qwk":
        return m["qwk"]
    if name == "macro":
        return m["macro_f1"] + 0.45 * m["qwk"]
    if name == "rankcal":
        return m["referable_auroc"] + m["referable_auprc"] - 0.75 * m["referable_brier"]
    if name == "balanced":
        return (
            1.15 * m["qwk"]
            + 0.80 * m["macro_f1"]
            + 0.45 * m["accuracy"]
            + 0.65 * m["referable_auroc"]
            + 0.65 * m["referable_auprc"]
            - 0.85 * m["referable_brier"]
        )
    if name == "clinical":
        refer_prob = probs[:, 2:].sum(axis=1)
        refer_y = (y >= 2).astype(int)
        sens = ((refer_prob >= 0.45) & (refer_y == 1)).sum() / max(1, refer_y.sum())
        return m["qwk"] + 0.7 * m["macro_f1"] + 0.35 * sens + 0.55 * m["referable_auprc"]
    raise ValueError(name)


def fit_thresholds(y: np.ndarray, probs: np.ndarray) -> np.ndarray:
    scores = severity_score(probs)
    candidates = np.unique(np.quantile(scores, np.linspace(0.04, 0.96, 57)))
    candidates = candidates[(candidates > scores.min()) & (candidates < scores.max())]
    current = np.quantile(scores, [0.2, 0.4, 0.6, 0.8])
    best = cohen_kappa_score(y, predict_with_thresholds(probs, current), weights="quadratic")
    for _ in range(5):
        improved = False
        for idx in range(4):
            lower = current[idx - 1] if idx else -np.inf
            upper = current[idx + 1] if idx < 3 else np.inf
            local = current.copy()
            local_score = best
            for value in candidates[(candidates > lower) & (candidates < upper)]:
                trial = current.copy()
                trial[idx] = value
                score = cohen_kappa_score(y, predict_with_thresholds(probs, trial), weights="quadratic")
                if score > local_score:
                    local_score = score
                    local = trial
            if local_score > best + 1e-12:
                current = local
                best = local_score
                improved = True
        if not improved:
            break
    return current


def random_weights(rng: np.random.Generator, n_models: int, n_random: int) -> list[np.ndarray]:
    candidates = [np.ones(n_models) / n_models]
    candidates.extend(np.eye(n_models))
    # Mix sparse and dense ensembles so strong single branches are not diluted.
    for alpha in (0.15, 0.25, 0.5, 1.0, 2.0, 5.0):
        count = max(1, n_random // 6)
        candidates.extend(rng.dirichlet(np.full(n_models, alpha), size=count))
    return candidates


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    y_valid, valid_stack = load_split(args.results_root, "valid", CANDIDATES)
    y_test, test_stack = load_split(args.results_root, "test", CANDIDATES)
    y_external, external_stack = load_split(args.results_root, "external", CANDIDATES)

    rows = []
    weight_rows = []
    all_weights = random_weights(rng, len(CANDIDATES), args.n_random)
    methods: dict[str, np.ndarray] = {candidate.name: np.eye(len(CANDIDATES))[idx] for idx, candidate in enumerate(CANDIDATES)}
    for obj in ("qwk", "macro", "rankcal", "balanced", "clinical"):
        best_score = -np.inf
        best_w = all_weights[0]
        for w in all_weights:
            probs = weighted_probs(valid_stack, w)
            score = objective(y_valid, probs, obj)
            score -= 0.003 * float(np.sum((w - (np.ones(len(CANDIDATES)) / len(CANDIDATES))) ** 2))
            if score > best_score:
                best_score = score
                best_w = w
        methods[f"CORA-Fusion-{obj}"] = best_w / best_w.sum()

    for method, weights in methods.items():
        valid_probs = weighted_probs(valid_stack, weights)
        thresholds = fit_thresholds(y_valid, valid_probs)
        for split, y, stack in (
            ("aptos_valid", y_valid, valid_stack),
            ("aptos_test", y_test, test_stack),
            ("messidor2_external", y_external, external_stack),
        ):
            probs = weighted_probs(stack, weights)
            for rule, pred in (
                ("argmax_0p5", probs.argmax(axis=1)),
                ("valid_qwk_thresholds", predict_with_thresholds(probs, thresholds)),
            ):
                rows.append({"method": method, "split": split, "rule": rule, **metric_row(y, probs, pred=pred)})
        weight_rows.append(
            {
                "method": method,
                **{candidate.name: float(weights[idx]) for idx, candidate in enumerate(CANDIDATES)},
                "thresholds": " ".join(f"{x:.6f}" for x in thresholds),
            }
        )

    metrics = pd.DataFrame(rows)
    weights = pd.DataFrame(weight_rows)
    metrics.to_csv(args.output_dir / "fusion_metrics.csv", index=False)
    weights.to_csv(args.output_dir / "fusion_weights.csv", index=False)

    best_rows = []
    higher_is_better = {
        "qwk": True,
        "macro_f1": True,
        "accuracy": True,
        "referable_brier": False,
        "referable_sensitivity": True,
        "referable_specificity": True,
        "referable_auroc": True,
        "referable_auprc": True,
    }
    for (split, rule), group in metrics.groupby(["split", "rule"]):
        for metric, high in higher_is_better.items():
            idx = group[metric].idxmax() if high else group[metric].idxmin()
            row = group.loc[idx]
            best_rows.append(
                {
                    "split": split,
                    "rule": rule,
                    "metric": metric,
                    "best_method": row["method"],
                    "best_value": row[metric],
                }
            )
    pd.DataFrame(best_rows).to_csv(args.output_dir / "fusion_best_by_metric.csv", index=False)
    print(metrics[metrics["split"].eq("messidor2_external")].sort_values(["rule", "qwk"], ascending=[True, False]).to_string(index=False))


if __name__ == "__main__":
    main()
