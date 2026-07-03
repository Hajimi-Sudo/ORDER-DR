from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from dr_risk.data import FundusCsvDataset, build_transforms
from dr_risk.models import build_model
from train_dr import evaluate


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--model", default=None)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--image-dir", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model_name = args.model or ckpt["args"]["model"]
    _, valid_tf = build_transforms(args.image_size)
    frame = pd.read_csv(args.data_root / args.csv)
    label_col = "diagnosis" if "diagnosis" in frame.columns else "level"
    id_col = "id_code" if "id_code" in frame.columns else ("image" if "image" in frame.columns else frame.columns[0])
    ds = FundusCsvDataset(frame, args.data_root / args.image_dir, id_col, label_col, valid_tf)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, num_classes=5, pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    metrics, pred = evaluate(model, loader, device)
    pred.to_csv(args.output_dir / "predictions.csv", index=False)
    pd.DataFrame([metrics]).to_csv(args.output_dir / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
