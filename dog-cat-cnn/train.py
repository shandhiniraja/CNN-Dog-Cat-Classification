"""Train the 3-layer CNN. Usage: python train.py [--epochs 25] [--batch-size 32]"""
import argparse
import random
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from model import build_model
from utils.config import (
    BATCH_SIZE, EPOCHS, HISTORY_CSV, HISTORY_PLOT, LEARNING_RATE,
    MODEL_PATH, MODELS_DIR, SEED, TRAIN_DIR, VAL_DIR,
)
from utils.data_loader import check_dataset, load_split
from utils.visualization import plot_training_history


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the Dog vs Cat 3-layer CNN.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Mini-batch size.")
    parser.add_argument(
        "--learning-rate", type=float, default=LEARNING_RATE, help="Adam learning rate."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        check_dataset(["train", "val"])
    except FileNotFoundError as error:
        print(f"[ERROR] {error}")
        sys.exit(1)

    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPUs available: {len(gpus)} (training on {'GPU' if gpus else 'CPU'})")

    train_ds = load_split(TRAIN_DIR, args.batch_size, shuffle=True)
    val_ds = load_split(VAL_DIR, args.batch_size, shuffle=False)

    model = build_model(learning_rate=args.learning_rate)
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    try:
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs,
            callbacks=callbacks,
            verbose=1,
        )
    except Exception as error:
        print(f"[ERROR] Training failed: {error}")
        sys.exit(1)

    # Save and plot training history
    history_df = pd.DataFrame(history.history)
    history_df.index = history_df.index + 1
    history_df.index.name = "epoch"
    history_df.to_csv(HISTORY_CSV)

    fig = plot_training_history(history_df, save_path=HISTORY_PLOT, dark_mode=False)
    plt.close(fig)

    print("\n=== Training finished ===")
    print(history_df[["accuracy", "val_accuracy", "loss", "val_loss"]].round(4).to_string())

    # Reload the best saved model and report its validation performance.
    try:
        best_model = keras.models.load_model(MODEL_PATH, compile=False)
        best_model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
        val_loss, val_acc = best_model.evaluate(val_ds, verbose=0)
        print(
            f"\nBest saved model -> validation loss: {val_loss:.4f}, "
            f"validation accuracy: {val_acc:.4f}"
        )
    except Exception as error:
        print(f"[WARNING] Could not reload best checkpoint for verification: {error}")

    print(f"Model saved to:        {MODEL_PATH}")
    print(f"History saved to:      {HISTORY_CSV}")
    print(f"Training curves saved: {HISTORY_PLOT}")
    print("\nNext step: python evaluate.py")


if __name__ == "__main__":
    main()
