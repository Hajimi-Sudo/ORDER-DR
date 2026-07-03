from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score, cohen_kappa_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from dr_risk.data import FundusCsvDataset, SyntheticFundusDataset, build_transforms
from dr_risk.models import build_model
from dr_risk.losses import ordinal_ce_loss, ordinal_distribution_referable_loss


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "train"], required=True)
    p.add_argument(
        "--model",
        default="resnet18",
        choices=[
            "resnet18",
            "efficientnet_b0",
            "convnext_tiny",
            "swin_t",
            "lors_resnet18",
            "lors_efficientnet_b0",
            "lors_convnext_tiny",
            "lors_swin_t",
            "cora_dr_efficientnet_b0",
            "cora_dr_convnext_tiny",
            "cora_dr_swin_t",
            "order_dr_dg_convnext_tiny",
            "order_dr_dg_swin_t",
        ],
    )
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--csv", default=None)
    p.add_argument("--image-dir", default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=20260617)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--class-balanced", action="store_true")
    p.add_argument("--augmentation", choices=["standard", "dg"], default="standard")
    p.add_argument("--max-samples", type=int, default=None)
    return p.parse_args()


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loaders(args: argparse.Namespace):
    train_tf, valid_tf = build_transforms(args.image_size, augmentation=args.augmentation)
    if args.mode == "smoke":
        train_ds = SyntheticFundusDataset(n=256, transform=train_tf, seed=args.seed)
        valid_ds = SyntheticFundusDataset(n=96, transform=valid_tf, seed=args.seed + 1)
        test_ds = SyntheticFundusDataset(n=96, transform=valid_tf, seed=args.seed + 2)
        class_weights = torch.ones(5, dtype=torch.float32)
    else:
        if args.data_root is None or args.csv is None or args.image_dir is None:
            raise SystemExit("--data-root, --csv, and --image-dir are required for train mode")
        csv_path = args.data_root / args.csv
        img_dir = args.data_root / args.image_dir
        full = pd.read_csv(csv_path)
        label_col = "diagnosis" if "diagnosis" in full.columns else "level"
        id_col = "id_code" if "id_code" in full.columns else ("image" if "image" in full.columns else full.columns[0])
        if args.max_samples:
            full = full.sample(n=min(args.max_samples, len(full)), random_state=args.seed)
        train_df, holdout_df = train_test_split(
            full,
            test_size=0.3,
            random_state=args.seed,
            stratify=full[label_col] if full[label_col].nunique() > 1 else None,
        )
        valid_df, test_df = train_test_split(
            holdout_df,
            test_size=0.5,
            random_state=args.seed,
            stratify=holdout_df[label_col] if holdout_df[label_col].nunique() > 1 else None,
        )
        train_ds = FundusCsvDataset(train_df, img_dir=img_dir, id_col=id_col, label_col=label_col, transform=train_tf)
        valid_ds = FundusCsvDataset(valid_df, img_dir=img_dir, id_col=id_col, label_col=label_col, transform=valid_tf)
        test_ds = FundusCsvDataset(test_df, img_dir=img_dir, id_col=id_col, label_col=label_col, transform=valid_tf)
        counts = train_df[label_col].value_counts().reindex(range(5), fill_value=0).astype(float)
        class_weights = torch.tensor((counts.sum() / counts.clip(lower=1.0)).values, dtype=torch.float32)
        class_weights = class_weights / class_weights.mean()
    sampler = None
    shuffle = True
    if args.class_balanced:
        if args.mode == "smoke":
            labels = np.array(train_ds.labels)
        else:
            labels = train_ds.frame[train_ds.label_col].to_numpy()
        label_counts = np.bincount(labels, minlength=5).astype(float)
        sample_weights = 1.0 / np.clip(label_counts[labels], a_min=1.0, a_max=None)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        shuffle = False
    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": True,
        "persistent_workers": args.num_workers > 0,
    }
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = 4
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=shuffle, sampler=sampler, **loader_kwargs)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    return train_loader, valid_loader, test_loader, class_weights


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(axis=1)
    refer_true = (y_true >= 2).astype(int)
    refer_prob = probs[:, 2:].sum(axis=1)
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true, pred, weights="quadratic")),
        "referable_prevalence": float(refer_true.mean()),
    }
    if len(np.unique(refer_true)) > 1:
        out["referable_auroc"] = float(roc_auc_score(refer_true, refer_prob))
        out["referable_auprc"] = float(average_precision_score(refer_true, refer_prob))
    else:
        out["referable_auroc"] = float("nan")
        out["referable_auprc"] = float("nan")
    return out


def prefix_metrics(metrics: dict, prefix: str) -> dict:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[dict, pd.DataFrame]:
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x)
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels.append(y.numpy())
    p = np.vstack(probs)
    y = np.concatenate(labels)
    metrics = compute_metrics(y, p)
    pred_df = pd.DataFrame(p, columns=[f"prob_grade_{i}" for i in range(p.shape[1])])
    pred_df["label"] = y
    pred_df["prediction"] = p.argmax(axis=1)
    return metrics, pred_df


def train_one(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, valid_loader, test_loader, class_weights = make_loaders(args)
    model = build_model(args.model, num_classes=5, pretrained=args.pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    scaler = GradScaler(enabled=device.type == "cuda")
    use_ordinal = args.model.startswith("lors_")
    use_cora_dr = args.model.startswith("cora_dr_")
    use_order_dr_dg = args.model.startswith("order_dr_dg_")
    ce_weight = class_weights.to(device) if args.class_balanced else None
    history = []
    best_qwk = -999.0
    best_metrics = None
    epochs_without_improvement = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=device.type == "cuda"):
                logits = model(x)
                if use_cora_dr or use_order_dr_dg:
                    loss = ordinal_distribution_referable_loss(logits, y, weight=ce_weight)
                elif use_ordinal:
                    loss = ordinal_ce_loss(logits, y, weight=ce_weight)
                else:
                    loss = nn.functional.cross_entropy(logits, y, weight=ce_weight)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        valid_metrics, valid_pred_df = evaluate(model, valid_loader, device)
        test_metrics, test_pred_df = evaluate(model, test_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "lr": float(opt.param_groups[0]["lr"]),
            "device": str(device),
            "pretrained": bool(args.pretrained),
            "class_balanced": bool(args.class_balanced),
            **prefix_metrics(valid_metrics, "valid"),
            **prefix_metrics(test_metrics, "test"),
        }
        history.append(row)
        if valid_metrics["qwk"] > best_qwk:
            best_qwk = valid_metrics["qwk"]
            best_metrics = row
            epochs_without_improvement = 0
            torch.save({"model": model.state_dict(), "args": vars(args), "metrics": row}, args.output_dir / "best.pt")
            valid_pred_df.to_csv(args.output_dir / "valid_predictions.csv", index=False)
            test_pred_df.to_csv(args.output_dir / "test_predictions.csv", index=False)
        else:
            epochs_without_improvement += 1
        pd.DataFrame(history).to_csv(args.output_dir / "metrics.csv", index=False)
        (args.output_dir / "summary.json").write_text(
            json.dumps(
                {
                    "best": best_metrics,
                    "model": args.model,
                    "mode": args.mode,
                    "seed": args.seed,
                    "pretrained": bool(args.pretrained),
                    "class_balanced": bool(args.class_balanced),
                    "augmentation": args.augmentation,
                    "cuda": torch.cuda.is_available(),
                    "selection_metric": "valid_qwk",
                    "report_metric": "test_qwk",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        scheduler.step()
        if args.mode != "smoke" and epochs_without_improvement >= args.patience:
            break


def main() -> None:
    args = parse_args()
    train_one(args)


if __name__ == "__main__":
    main()
