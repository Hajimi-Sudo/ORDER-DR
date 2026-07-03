from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from dr_risk.models import build_model


PROB_COLS = [f"prob_grade_{i}" for i in range(5)]
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--image-dir", required=True)
    p.add_argument("--external-dir", type=Path, default=Path("experiment/results_dr/external_messidor2"))
    p.add_argument("--results-root", type=Path, default=Path("experiment/results_dr"))
    p.add_argument("--output-dir", type=Path, default=Path("experiment/results_dr/gradcam"))
    p.add_argument("--seed", type=int, default=20260619)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--max-cases", type=int, default=6)
    return p.parse_args()


def ore_run_dirs(results_root: Path, seed: int) -> list[Path]:
    names = [
        f"paper_efficientnet_b0_balanced_seed{seed}",
        f"paper_efficientnet_b0_pretrained_seed{seed}",
        f"paper_lors_efficientnet_b0_balanced_seed{seed}",
        f"paper_lors_resnet18_balanced_seed{seed}",
        f"paper_resnet18_balanced_seed{seed}",
        f"paper_resnet18_pretrained_seed{seed}",
    ]
    return [results_root / name for name in names]


def load_image(path: Path, image_size: int) -> tuple[torch.Tensor, np.ndarray]:
    image = Image.open(path).convert("RGB")
    display = image.resize((image_size, image_size), Image.BILINEAR)
    to_tensor = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN.flatten().tolist(), std=IMAGENET_STD.flatten().tolist()),
    ])
    return to_tensor(image).unsqueeze(0), np.asarray(display).astype(np.float32) / 255.0


def target_layer(model: torch.nn.Module, model_name: str) -> torch.nn.Module:
    base = model_name.replace("lors_", "")
    if base == "resnet18":
        return model.layer4[-1]
    if base == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Unsupported model: {model_name}")


class GradCam:
    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model = model
        self.layer = layer
        self.activations = None
        self.gradients = None
        self._handles = [
            layer.register_forward_hook(self._forward_hook),
            layer.register_full_backward_hook(self._backward_hook),
        ]

    def _forward_hook(self, _module, _inp, out):
        self.activations = out.detach()

    def _backward_hook(self, _module, _grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, x: torch.Tensor, target: str = "referable") -> tuple[np.ndarray, np.ndarray]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if target == "referable":
            score = logits[:, 2:].sum()
        else:
            score = logits[:, int(target)].sum()
        score.backward()
        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam, torch.softmax(logits.detach(), dim=1)[0].cpu().numpy()

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()


def overlay_cam(rgb: np.ndarray, cam: np.ndarray) -> np.ndarray:
    cmap = plt.get_cmap("jet")
    heat = cmap(cam)[..., :3]
    overlay = 0.55 * rgb + 0.45 * heat
    return np.clip(overlay, 0.0, 1.0)


def select_cases(predictions: pd.DataFrame, max_cases: int) -> pd.DataFrame:
    frame = predictions.copy()
    frame["referable_prob"] = frame[[f"prob_grade_{i}" for i in range(2, 5)]].sum(axis=1)
    frame["referable_true"] = (frame["label"] >= 2).astype(int)
    frame["referable_pred"] = (frame["referable_prob"] >= 0.5).astype(int)
    candidates = []
    buckets = [
        ("true_negative_low_risk", frame[(frame.referable_true == 0) & (frame.referable_pred == 0)].sort_values("referable_prob", ascending=True)),
        ("true_positive_high_risk", frame[(frame.referable_true == 1) & (frame.referable_pred == 1)].sort_values("referable_prob", ascending=False)),
        ("false_negative", frame[(frame.referable_true == 1) & (frame.referable_pred == 0)].sort_values("referable_prob", ascending=False)),
        ("false_positive", frame[(frame.referable_true == 0) & (frame.referable_pred == 1)].sort_values("referable_prob", ascending=False)),
    ]
    for name, bucket in buckets:
        for _, row in bucket.head(2).iterrows():
            item = row.to_dict()
            item["case_type"] = name
            candidates.append(item)
            if len(candidates) >= max_cases:
                return pd.DataFrame(candidates)
    return pd.DataFrame(candidates)


def load_model(run_dir: Path, device: torch.device) -> tuple[torch.nn.Module, str]:
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    model_name = ckpt["args"]["model"]
    model = build_model(model_name, num_classes=5, pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, model_name


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pred_path = args.external_dir / f"ore_mean_all6_seed{args.seed}_predictions.csv"
    predictions = pd.read_csv(pred_path)
    cases = select_cases(predictions, args.max_cases)
    if cases.empty:
        raise SystemExit("No Grad-CAM cases selected")
    cases.to_csv(args.output_dir / "gradcam_selected_cases.csv", index=False)

    run_dirs = ore_run_dirs(args.results_root, args.seed)
    models = [load_model(run_dir, device) for run_dir in run_dirs]
    rows = []
    montage_items = []
    for idx, row in cases.reset_index(drop=True).iterrows():
        image_id = str(row["id_code"])
        image_path = args.data_root / args.image_dir / image_id
        x_cpu, rgb = load_image(image_path, args.image_size)
        cams = []
        probs = []
        for model, model_name in models:
            x = x_cpu.to(device)
            cam_runner = GradCam(model, target_layer(model, model_name))
            cam, prob = cam_runner(x, target="referable")
            cam_runner.close()
            cams.append(cam)
            probs.append(prob)
        mean_cam = np.mean(np.stack(cams, axis=0), axis=0)
        mean_cam = (mean_cam - mean_cam.min()) / (mean_cam.max() - mean_cam.min() + 1e-8)
        mean_prob = np.mean(np.stack(probs, axis=0), axis=0)
        overlay = overlay_cam(rgb, mean_cam)
        out_base = f"case{idx + 1}_{Path(image_id).stem}"
        Image.fromarray((rgb * 255).astype(np.uint8)).save(args.output_dir / f"{out_base}_image.png")
        Image.fromarray((overlay * 255).astype(np.uint8)).save(args.output_dir / f"{out_base}_gradcam.png")
        np.save(args.output_dir / f"{out_base}_cam.npy", mean_cam)
        rows.append({
            "case": idx + 1,
            "id_code": image_id,
            "case_type": row["case_type"],
            "true_grade": int(row["label"]),
            "argmax_prediction": int(row["prediction"]),
            "referable_prob": float(mean_prob[2:].sum()),
            "output_image": f"{out_base}_gradcam.png",
        })
        montage_items.append((rgb, overlay, rows[-1]))

    fig, axes = plt.subplots(len(montage_items), 2, figsize=(6, 3 * len(montage_items)), constrained_layout=True)
    if len(montage_items) == 1:
        axes = np.asarray([axes])
    for ax_row, (rgb, overlay, meta) in zip(axes, montage_items):
        title = f"{meta['case_type']} | true {meta['true_grade']} | p(ref) {meta['referable_prob']:.2f}"
        ax_row[0].imshow(rgb)
        ax_row[0].set_title("Original")
        ax_row[0].axis("off")
        ax_row[1].imshow(overlay)
        ax_row[1].set_title(title)
        ax_row[1].axis("off")
    fig.savefig(args.output_dir / "gradcam_montage.png", dpi=200)
    plt.close(fig)

    pd.DataFrame(rows).to_csv(args.output_dir / "gradcam_outputs.csv", index=False)
    summary = {
        "seed": args.seed,
        "device": str(device),
        "n_cases": len(rows),
        "output_dir": str(args.output_dir),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
