"""Clean, resize and split the raw Dogs-vs-Cats images into train/val/test.

Usage (from project root):
    python -m utils.prepare_dataset
    python -m utils.prepare_dataset --max-per-class 500   # small quick test
"""
import argparse
import random
import shutil
import sys
import warnings
from pathlib import Path

# Allow running as `python utils/prepare_dataset.py` as well.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image  # noqa: E402

from utils.config import (  # noqa: E402
    CLASS_NAMES, IMAGE_EXTENSIONS, RAW_DIR, SEED,
    TEST_DIR, TRAIN_DIR, TRAIN_RATIO, VAL_DIR, VAL_RATIO,
)
from utils.preprocessing import prepare_pil_image  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning, module="PIL")


def infer_label(path: Path):
    """Return 'cat', 'dog' or None, using the folder name or the file name."""
    parent = path.parent.name.lower()
    name = path.name.lower()
    if parent in ("cat", "cats") or name.startswith("cat."):
        return "cat"
    if parent in ("dog", "dogs") or name.startswith("dog."):
        return "dog"
    return None


def collect_images(raw_dir: Path) -> dict:
    images = {"cat": [], "dog": []}
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = infer_label(path)
        if label:
            images[label].append(path)
    return images


def split_list(items: list):
    n = len(items)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    return items[:n_train], items[n_train:n_train + n_val], items[n_train + n_val:]


def save_images(paths: list, out_dir: Path, label: str):
    """Verify, convert, resize and save images. Returns (saved, skipped)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = skipped = 0
    for path in paths:
        try:
            with Image.open(path) as img:
                img.load()  # forces full decode, raising on corrupt files
                processed = prepare_pil_image(img)
            processed.save(out_dir / f"{label}_{saved:05d}.jpg", "JPEG", quality=95)
            saved += 1
        except Exception:  # corrupt / unreadable file of any kind -> skip
            skipped += 1
    return saved, skipped


def main():
    parser = argparse.ArgumentParser(description="Prepare Dogs vs Cats dataset.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR,
                        help="Folder containing the downloaded images.")
    parser.add_argument("--max-per-class", type=int, default=None,
                        help="Optionally limit images per class (for quick tests).")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if not args.raw_dir.is_dir():
        print(f"[ERROR] Raw dataset folder not found: {args.raw_dir}\n"
              f"Create it and extract the downloaded images inside it.")
        sys.exit(1)

    images = collect_images(args.raw_dir)
    for cls in CLASS_NAMES:
        print(f"Found {len(images[cls])} '{cls}' images in {args.raw_dir}")
        if len(images[cls]) < 10:
            print("[ERROR] Too few images found. Check the dataset was extracted "
                  "into dataset/raw/ (see README).")
            sys.exit(1)

    # Derived folders are rebuilt each time to avoid mixing old and new splits.
    for directory in (TRAIN_DIR, VAL_DIR, TEST_DIR):
        if directory.exists():
            shutil.rmtree(directory)

    rng = random.Random(args.seed)
    totals = {"train": 0, "val": 0, "test": 0}
    skipped_total = 0

    for cls in CLASS_NAMES:
        paths = images[cls]
        rng.shuffle(paths)
        if args.max_per_class:
            paths = paths[:args.max_per_class]
        train_p, val_p, test_p = split_list(paths)
        for split_name, split_paths, base in (
            ("train", train_p, TRAIN_DIR), ("val", val_p, VAL_DIR), ("test", test_p, TEST_DIR)
        ):
            saved, skipped = save_images(split_paths, base / cls, cls)
            totals[split_name] += saved
            skipped_total += skipped
            print(f"  {cls:<4} {split_name:<5}: saved {saved}, skipped {skipped}")

    print("\nDone.")
    print(f"Train: {totals['train']} | Validation: {totals['val']} | Test: {totals['test']}")
    print(f"Corrupt/unreadable files skipped: {skipped_total}")


if __name__ == "__main__":
    main()
