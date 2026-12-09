"""Evaluate the saved model on the held-out test set. Usage: python evaluate.py"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_recall_fscore_support,
)
from tensorflow import keras

from utils.config import (
    BATCH_SIZE, CLASS_LABELS, CLASSIFICATION_REPORT_CSV, CONFUSION_MATRIX_PLOT,
    DECISION_THRESHOLD, MODEL_PATH, MODELS_DIR, RESULTS_SUMMARY_MD,
    TEST_DIR, TEST_METRICS_JSON,
)
from utils.data_loader import check_dataset, load_split
from utils.visualization import plot_confusion_matrix


def write_summary_markdown(metrics: dict, report_dict: dict) -> None:
    """Create a ready-to-paste Markdown results table from real measurements."""
    lines = [
        "## Results (measured on the held-out test set)",
        "",
        f"- Test images: **{metrics['num_test_images']}**",
        f"- Test loss: **{metrics['test_loss']:.4f}**",
        f"- Test accuracy: **{metrics['test_accuracy'] * 100:.2f}%**",
        "",
        "| Class | Precision | Recall | F1-score | Support |",
        "|---|---|---|---|---|",
    ]
    for label in CLASS_LABELS:
        row = report_dict[label]
        lines.append(
            f"| {label} | {row['precision']:.4f} | {row['recall']:.4f} "
            f"| {row['f1-score']:.4f} | {int(row['support'])} |"
        )
    macro = report_dict["macro avg"]
    lines.append(
        f"| Macro avg | {macro['precision']:.4f} | {macro['recall']:.4f} "
        f"| {macro['f1-score']:.4f} | {int(macro['support'])} |"
    )
    RESULTS_SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    if not MODEL_PATH.exists():
        print(f"[ERROR] Trained model not found at {MODEL_PATH}. Run: python train.py")
        sys.exit(1)
    try:
        check_dataset(["test"])
    except FileNotFoundError as error:
        print(f"[ERROR] {error}")
        sys.exit(1)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        model = keras.models.load_model(MODEL_PATH, compile=False)
        model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    except Exception as error:
        print(f"[ERROR] Failed to load model from {MODEL_PATH}: {error}")
        sys.exit(1)

    # shuffle=False keeps order identical across iterations so labels align with predictions.
    test_ds = load_split(TEST_DIR, BATCH_SIZE, shuffle=False)
    y_true = np.concatenate([labels.numpy().ravel() for _, labels in test_ds]).astype(int)

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    y_prob = model.predict(test_ds, verbose=1).ravel()
    y_pred = (y_prob >= DECISION_THRESHOLD).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report_text = classification_report(
        y_true, y_pred, target_names=CLASS_LABELS, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, target_names=CLASS_LABELS, output_dict=True, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    print("\n=== Test Set Evaluation ===")
    print(f"Test images:   {len(y_true)}")
    print(f"Test loss:     {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Macro precision: {macro_p:.4f} | recall: {macro_r:.4f} | F1: {macro_f1:.4f}")
    print("\nConfusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(cm, index=CLASS_LABELS, columns=CLASS_LABELS))
    print("\nClassification report:")
    print(report_text)

    # Save artifacts
    fig = plot_confusion_matrix(cm, CLASS_LABELS, save_path=CONFUSION_MATRIX_PLOT, dark_mode=False)
    plt.close(fig)
    pd.DataFrame(report_dict).T.to_csv(CLASSIFICATION_REPORT_CSV)

    metrics = {
        "num_test_images": int(len(y_true)),
        "decision_threshold": float(DECISION_THRESHOLD),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "confusion_matrix": cm.tolist(),
        "per_class": {
            label: {k: float(v) for k, v in report_dict[label].items()}
            for label in CLASS_LABELS
        },
    }
    TEST_METRICS_JSON.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_summary_markdown(metrics, report_dict)

    print(f"\nSaved: {CONFUSION_MATRIX_PLOT}")
    print(f"Saved: {CLASSIFICATION_REPORT_CSV}")
    print(f"Saved: {TEST_METRICS_JSON}")
    print(f"Saved: {RESULTS_SUMMARY_MD}  (paste into README 'Results')")


if __name__ == "__main__":
    main()
