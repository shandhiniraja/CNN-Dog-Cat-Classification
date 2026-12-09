"""Dataset validation, split inspection, and tf.data loaders."""
from pathlib import Path
from typing import Dict, Iterable, Optional

from utils.config import (
    BATCH_SIZE, CLASS_NAMES, IMAGE_EXTENSIONS, IMG_SIZE, SEED,
    TEST_DIR, TRAIN_DIR, VAL_DIR,
)

_SPLIT_DIRS = {"train": TRAIN_DIR, "val": VAL_DIR, "test": TEST_DIR}


def check_dataset(splits: Optional[Iterable[str]] = None) -> None:
    """Raise FileNotFoundError if any split/class folder is missing or empty."""
    splits = list(splits) if splits is not None else list(_SPLIT_DIRS)
    problems = []
    for split in splits:
        if split not in _SPLIT_DIRS:
            raise ValueError(f"Unknown dataset split: {split}")
        for cls in CLASS_NAMES:
            folder = _SPLIT_DIRS[split] / cls
            if not folder.is_dir() or not any(folder.iterdir()):
                problems.append(str(folder))
    if problems:
        raise FileNotFoundError(
            "Dataset folders missing or empty:\n  "
            + "\n  ".join(problems)
            + "\nRun:  python -m utils.prepare_dataset"
        )


def get_dataset_summary() -> Dict[str, Dict[str, int]]:
    """Return image counts per split and class without importing TensorFlow."""
    summary: Dict[str, Dict[str, int]] = {}
    for split, split_dir in _SPLIT_DIRS.items():
        counts = {}
        for cls in CLASS_NAMES:
            folder = split_dir / cls
            if folder.is_dir():
                counts[cls] = sum(
                    1
                    for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                )
            else:
                counts[cls] = 0
        counts["total"] = sum(counts.values())
        summary[split] = counts
    return summary


def load_split(directory: Path, batch_size: int = BATCH_SIZE, shuffle: bool = False):
    """Load one split as a batched tf.data.Dataset of (image, label).

    Images are resized to IMG_SIZE; labels are 0 (cat) / 1 (dog) floats.
    """
    import tensorflow as tf
    from tensorflow import keras

    dataset = keras.utils.image_dataset_from_directory(
        str(directory),
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        color_mode="rgb",
        batch_size=batch_size,
        image_size=IMG_SIZE,
        shuffle=shuffle,
        seed=SEED,
    )
    return dataset.prefetch(tf.data.AUTOTUNE)
