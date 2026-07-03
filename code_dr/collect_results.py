from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def main() -> None:
    root = Path("experiment/results_dr")
    rows = []
    for summary_path in root.glob("paper_*/summary.json"):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        best = summary.get("best") or {}
        rows.append({
            "run": summary_path.parent.name,
            "model": summary.get("model"),
            "seed": summary.get("seed"),
            "pretrained": summary.get("pretrained"),
            "class_balanced": summary.get("class_balanced"),
            **best,
        })
    out = pd.DataFrame(rows)
    out.to_csv(root / "paper_results_summary.csv", index=False)
    if out.empty:
        print("no results")
        return
    sort_col = "test_qwk" if "test_qwk" in out.columns else "valid_qwk"
    print(out.sort_values(sort_col, ascending=False).to_string(index=False))

    group_cols = ["model", "class_balanced"]
    metric_cols = [c for c in ["test_qwk", "test_macro_f1", "test_referable_auroc", "test_referable_auprc", "test_accuracy"] if c in out.columns]
    if metric_cols:
        summary = out.groupby(group_cols, dropna=False)[metric_cols].agg(["mean", "std"]).reset_index()
        summary.to_csv(root / "paper_results_grouped.csv", index=False)
        print("\nGrouped mean/std:")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
