from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--csv", default="train.csv")
    p.add_argument("--image-dir", default="train_images")
    p.add_argument("--output-dir", default="train_images_224")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def resolve_image(img_dir: Path, image_id: object) -> Path:
    text = str(image_id)
    candidates = [
        img_dir / text,
        img_dir / f"{text}.png",
        img_dir / f"{text}.jpg",
        img_dir / f"{text}.jpeg",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Image not found for id={text} in {img_dir}")


def resize_one(task: tuple[str, str, int, bool]) -> str:
    src_text, dst_text, size, overwrite = task
    src = Path(src_text)
    dst = Path(dst_text)
    if dst.exists() and not overwrite:
        return "skipped"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as image:
        image = image.convert("RGB")
        image = image.resize((size, size), Image.Resampling.BILINEAR)
        image.save(dst, format="PNG", optimize=False)
    return "written"


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.data_root / args.csv)
    id_col = "id_code" if "id_code" in frame.columns else ("image" if "image" in frame.columns else frame.columns[0])
    src_dir = args.data_root / args.image_dir
    dst_dir = args.data_root / args.output_dir
    tasks = []
    for image_id in frame[id_col].tolist():
        src = resolve_image(src_dir, image_id)
        dst = dst_dir / f"{image_id}.png"
        tasks.append((str(src), str(dst), args.size, args.overwrite))

    counts = {"written": 0, "skipped": 0}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(resize_one, task) for task in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="cache resized images"):
            result = fut.result()
            counts[result] = counts.get(result, 0) + 1
    print(counts)
    print(f"cached_dir={dst_dir}")


if __name__ == "__main__":
    main()
