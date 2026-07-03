from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


SEEDS = [20260617, 20260618, 20260619]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export deterministic ORDER-DR split definitions.")
    parser.add_argument("--aptos-csv", type=Path, required=True, help="Path to APTOS train.csv.")
    parser.add_argument("--messidor-csv", type=Path, default=None, help="Optional Messidor-2 metadata/grade CSV.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for exported split CSV files.")
    return parser.parse_args()


def detect_columns(frame: pd.DataFrame) -> tuple[str, str]:
    label_col = "diagnosis" if "diagnosis" in frame.columns else "level"
    id_col = "id_code" if "id_code" in frame.columns else ("image" if "image" in frame.columns else frame.columns[0])
    if label_col not in frame.columns:
        raise ValueError("Could not detect a DR label column. Expected 'diagnosis' or 'level'.")
    return id_col, label_col


def export_aptos_splits(path: Path, output_dir: Path) -> None:
    frame = pd.read_csv(path)
    id_col, label_col = detect_columns(frame)
    rows = []
    for seed in SEEDS:
        train_df, holdout_df = train_test_split(
            frame,
            test_size=0.3,
            random_state=seed,
            stratify=frame[label_col] if frame[label_col].nunique() > 1 else None,
        )
        valid_df, test_df = train_test_split(
            holdout_df,
            test_size=0.5,
            random_state=seed,
            stratify=holdout_df[label_col] if holdout_df[label_col].nunique() > 1 else None,
        )
        for split_name, split_df in [("train", train_df), ("valid", valid_df), ("test", test_df)]:
            for _, row in split_df.iterrows():
                rows.append(
                    {
                        "seed": seed,
                        "dataset": "APTOS2019",
                        "split": split_name,
                        "id_code": row[id_col],
                        "diagnosis": int(row[label_col]),
                    }
                )
    pd.DataFrame(rows).to_csv(output_dir / "aptos_splits.csv", index=False)


def export_messidor(path: Path, output_dir: Path) -> None:
    frame = pd.read_csv(path)
    id_col, label_col = detect_columns(frame)
    if "adjudicated_gradable" in frame.columns:
        frame = frame[frame["adjudicated_gradable"].astype(int) == 1].copy()
    out = pd.DataFrame(
        {
            "dataset": "Messidor-2",
            "split": "external_validation",
            "id_code": frame[id_col],
            "diagnosis": frame[label_col].astype(int),
        }
    )
    out.to_csv(output_dir / "messidor2_external_validation.csv", index=False)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_aptos_splits(args.aptos_csv, args.output_dir)
    if args.messidor_csv is not None:
        export_messidor(args.messidor_csv, args.output_dir)


if __name__ == "__main__":
    main()

