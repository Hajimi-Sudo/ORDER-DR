from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class RandomGamma:
    def __init__(self, gamma_range: tuple[float, float] = (0.82, 1.22), p: float = 0.5):
        self.gamma_range = gamma_range
        self.p = p

    def __call__(self, image: Image.Image) -> Image.Image:
        if np.random.random() > self.p:
            return image
        gamma = float(np.random.uniform(*self.gamma_range))
        arr = np.asarray(image).astype(np.float32) / 255.0
        arr = np.clip(arr ** gamma, 0.0, 1.0)
        return Image.fromarray((arr * 255.0).astype(np.uint8), "RGB")


def build_transforms(image_size: int, augmentation: str = "standard"):
    if augmentation == "dg":
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.82, 1.0), ratio=(0.95, 1.05)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(14),
            transforms.ColorJitter(brightness=0.22, contrast=0.24, saturation=0.16, hue=0.025),
            RandomGamma(),
            transforms.RandomAutocontrast(p=0.25),
            transforms.RandomAdjustSharpness(sharpness_factor=1.6, p=0.25),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        train_tf = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    valid_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, valid_tf


class FundusCsvDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, img_dir: Path, id_col: str, label_col: str, transform=None):
        self.frame = frame.reset_index(drop=True)
        self.img_dir = img_dir
        self.id_col = id_col
        self.label_col = label_col
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def _resolve_image(self, image_id: object) -> Path:
        text = str(image_id)
        candidates = [
            self.img_dir / text,
            self.img_dir / f"{text}.png",
            self.img_dir / f"{text}.jpg",
            self.img_dir / f"{text}.jpeg",
        ]
        for path in candidates:
            if path.exists():
                return path
        raise FileNotFoundError(f"Image not found for id={text} in {self.img_dir}")

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        path = self._resolve_image(row[self.id_col])
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, int(row[self.label_col])


class SyntheticFundusDataset(Dataset):
    def __init__(self, n: int, image_size: int = 256, transform=None, seed: int = 0):
        self.n = n
        self.image_size = image_size
        self.transform = transform
        rng = np.random.default_rng(seed)
        probs = np.array([0.48, 0.16, 0.22, 0.09, 0.05])
        self.labels = rng.choice(np.arange(5), size=n, p=probs)
        self.seeds = rng.integers(0, 10_000_000, size=n)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        label = int(self.labels[idx])
        image = self._make_image(label, int(self.seeds[idx]))
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)
        return image, torch.tensor(label, dtype=torch.long)

    def _make_image(self, label: int, seed: int) -> Image.Image:
        rng = np.random.default_rng(seed)
        size = self.image_size
        arr = np.zeros((size, size, 3), dtype=np.uint8)
        yy, xx = np.ogrid[:size, :size]
        cx, cy = size // 2 + rng.integers(-8, 9), size // 2 + rng.integers(-8, 9)
        radius = int(size * 0.43)
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
        base = np.array([120, 54, 35], dtype=np.uint8) + rng.integers(-12, 13, size=3)
        arr[mask] = base
        arr[~mask] = rng.integers(0, 8, size=3)
        image = Image.fromarray(arr, "RGB")
        draw = ImageDraw.Draw(image)
        optic_x = cx + int(radius * 0.35)
        optic_y = cy + rng.integers(-20, 21)
        draw.ellipse((optic_x - 14, optic_y - 14, optic_x + 14, optic_y + 14), fill=(220, 165, 105))
        lesion_count = [0, 3, 8, 16, 28][label]
        for _ in range(lesion_count):
            angle = rng.uniform(0, 2 * np.pi)
            r = radius * np.sqrt(rng.uniform(0.05, 0.95))
            x = int(cx + r * np.cos(angle))
            y = int(cy + r * np.sin(angle))
            color = (150 + 18 * label, 12, 12) if rng.random() < 0.7 else (235, 205, 120)
            rad = int(rng.integers(1, 2 + max(1, label)))
            draw.ellipse((x - rad, y - rad, x + rad, y + rad), fill=color)
        return image
