"""Custom CNN with exactly three convolutional layers."""
from tensorflow import keras
from tensorflow.keras import layers

from utils.config import DROPOUT_RATE, INPUT_SHAPE, LEARNING_RATE
from utils.model_spec import get_architecture_dataframe


def build_model(
    input_shape=INPUT_SHAPE,
    learning_rate: float = LEARNING_RATE,
    dropout_rate: float = DROPOUT_RATE,
) -> keras.Model:
    """Build and compile the Dog-vs-Cat CNN with exactly three Conv2D layers.

    Data augmentation layers are active only during training; Keras
    automatically disables them for predict() and evaluate().
    """
    model = keras.Sequential(
        [
            keras.Input(shape=input_shape),

            # --- Data augmentation (training only) ---
            layers.RandomFlip("horizontal", name="aug_flip"),
            layers.RandomRotation(0.08, name="aug_rotation"),   # about +/-29 degrees
            layers.RandomZoom(0.15, name="aug_zoom"),

            # --- Normalization: pixels 0-255 -> 0-1 ---
            layers.Rescaling(1.0 / 255, name="normalization"),

            # --- Convolutional block 1 ---
            layers.Conv2D(32, (3, 3), activation="relu", name="conv1"),
            layers.MaxPooling2D((2, 2), name="pool1"),

            # --- Convolutional block 2 ---
            layers.Conv2D(64, (3, 3), activation="relu", name="conv2"),
            layers.MaxPooling2D((2, 2), name="pool2"),

            # --- Convolutional block 3 ---
            layers.Conv2D(128, (3, 3), activation="relu", name="conv3"),
            layers.MaxPooling2D((2, 2), name="pool3"),

            # --- Classifier head ---
            layers.Flatten(name="flatten"),
            layers.Dense(128, activation="relu", name="dense_fc"),
            layers.Dropout(dropout_rate, name="dropout"),
            layers.Dense(1, activation="sigmoid", name="output"),
        ],
        name="dog_cat_cnn_3conv",
    )

    n_conv = sum(isinstance(layer, layers.Conv2D) for layer in model.layers)
    if n_conv != 3:  # safety check for the project requirement
        raise RuntimeError(f"Expected exactly 3 Conv2D layers, found {n_conv}.")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_model_summary_text(model: keras.Model) -> str:
    """Capture Keras model.summary() output as a plain-text string."""
    lines = []
    model.summary(print_fn=lambda line, **kwargs: lines.append(line))
    return "\n".join(lines)


__all__ = ["build_model", "get_architecture_dataframe", "get_model_summary_text"]


if __name__ == "__main__":
    build_model().summary()
