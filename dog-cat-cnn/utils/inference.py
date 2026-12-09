"""Model loading, image inference, and real evaluation artifact loaders."""
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any, Dict, Optional

import pandas as pd
from PIL import Image

from utils.config import (
    CLASSIFICATION_REPORT_CSV, DECISION_THRESHOLD, HIGH_CONFIDENCE_THRESHOLD,
    HISTORY_CSV, LOW_CONFIDENCE_THRESHOLD, MODEL_PATH, TEST_METRICS_JSON,
)
from utils.preprocessing import preprocess_image


def get_model_file_info(model_path: Path = MODEL_PATH) -> Dict[str, Any]:
    """Return file metadata for the saved Keras model artifact."""
    if not model_path.exists():
        return {
            "exists": False,
            "path": str(model_path),
            "size_mb": 0.0,
            "modified": "Not trained yet",
        }
    stat = model_path.stat()
    modified = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
    return {
        "exists": True,
        "path": str(model_path),
        "size_mb": round(stat.st_size / (1024 * 1024), 2),
        "modified": modified,
    }


def load_keras_model(model_path: Path = MODEL_PATH):
    """Load the saved Keras CNN model efficiently with lazy TensorFlow import."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. Run `python train.py` first."
        )

    from tensorflow import keras  # lazy import keeps UI startup fast & resilient

    model = keras.models.load_model(model_path, compile=False)
    conv_layers = sum(
        layer.__class__.__name__ == "Conv2D" for layer in getattr(model, "layers", [])
    )
    if conv_layers != 3:
        raise RuntimeError(
            f"Loaded model has {conv_layers} Conv2D layers; expected exactly 3."
        )
    return model


def predict_image(model: Any, image: Image.Image) -> Dict[str, Any]:
    """Run CNN inference on a PIL image and return probabilities and timing."""
    batch = preprocess_image(image)
    start = time.perf_counter()
    raw_pred = model.predict(batch, verbose=0)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    prob_dog = float(min(max(float(raw_pred[0][0]), 0.0), 1.0))
    prob_cat = 1.0 - prob_dog
    label = "Dog" if prob_dog >= DECISION_THRESHOLD else "Cat"
    confidence = max(prob_dog, prob_cat) * 100.0

    if confidence >= HIGH_CONFIDENCE_THRESHOLD:
        certainty = "High Confidence"
    elif confidence >= LOW_CONFIDENCE_THRESHOLD:
        certainty = "Moderate Confidence"
    else:
        certainty = "Low Confidence"

    return {
        "label": label,
        "confidence": confidence,
        "certainty": certainty,
        "prob_dog": prob_dog,
        "prob_cat": prob_cat,
        "inference_ms": round(elapsed_ms, 1),
    }


def load_training_history(history_csv: Path = HISTORY_CSV) -> Optional[pd.DataFrame]:
    """Load actual training history CSV if present and valid."""
    if not history_csv.exists():
        return None
    try:
        df = pd.read_csv(history_csv)
        required = {"accuracy", "val_accuracy", "loss", "val_loss"}
        if not required.issubset(df.columns) or df.empty:
            return None
        if "epoch" in df.columns:
            df = df.set_index("epoch")
        else:
            df.index = df.index + 1
            df.index.name = "epoch"
        return df
    except Exception:
        return None


def load_test_metrics(metrics_json: Path = TEST_METRICS_JSON) -> Optional[Dict[str, Any]]:
    """Load actual held-out test metrics JSON if present and valid."""
    if not metrics_json.exists():
        return None
    try:
        data = json.loads(metrics_json.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def load_classification_report(
    report_csv: Path = CLASSIFICATION_REPORT_CSV,
) -> Optional[pd.DataFrame]:
    """Load actual classification report CSV if present."""
    if not report_csv.exists():
        return None
    try:
        df = pd.read_csv(report_csv, index_col=0)
        return df if not df.empty else None
    except Exception:
        return None
