"""Single source of truth for the 3-layer CNN architecture specification.

Kept free of TensorFlow imports so UI and documentation modules can render
architecture details quickly even before TensorFlow is initialized.
"""
import pandas as pd

ARCHITECTURE_SPEC = [
    {
        "layer": "Input",
        "type": "InputLayer",
        "output_shape": "150 x 150 x 3",
        "spatial_size": 150,
        "channels": 3,
        "params": 0,
        "role": "RGB Image Input",
    },
    {
        "layer": "Augmentation (Flip / Rotation / Zoom)",
        "type": "Preprocessing",
        "output_shape": "150 x 150 x 3",
        "spatial_size": 150,
        "channels": 3,
        "params": 0,
        "role": "Training only",
    },
    {
        "layer": "Rescaling (1 / 255)",
        "type": "Normalization",
        "output_shape": "150 x 150 x 3",
        "spatial_size": 150,
        "channels": 3,
        "params": 0,
        "role": "Scales pixels [0, 255] -> [0, 1]",
    },
    {
        "layer": "Conv2D (32 filters, 3x3, ReLU)",
        "type": "Conv Layer 1",
        "output_shape": "148 x 148 x 32",
        "spatial_size": 148,
        "channels": 32,
        "params": 896,
        "role": "Edges, gradients & color contrasts",
    },
    {
        "layer": "MaxPooling2D (2x2)",
        "type": "Pool Layer 1",
        "output_shape": "74 x 74 x 32",
        "spatial_size": 74,
        "channels": 32,
        "params": 0,
        "role": "2x spatial downsampling",
    },
    {
        "layer": "Conv2D (64 filters, 3x3, ReLU)",
        "type": "Conv Layer 2",
        "output_shape": "72 x 72 x 64",
        "spatial_size": 72,
        "channels": 64,
        "params": 18_496,
        "role": "Fur textures, whiskers & local motifs",
    },
    {
        "layer": "MaxPooling2D (2x2)",
        "type": "Pool Layer 2",
        "output_shape": "36 x 36 x 64",
        "spatial_size": 36,
        "channels": 64,
        "params": 0,
        "role": "2x spatial downsampling",
    },
    {
        "layer": "Conv2D (128 filters, 3x3, ReLU)",
        "type": "Conv Layer 3",
        "output_shape": "34 x 34 x 128",
        "spatial_size": 34,
        "channels": 128,
        "params": 73_856,
        "role": "Semantic parts: snouts, ears & eyes",
    },
    {
        "layer": "MaxPooling2D (2x2)",
        "type": "Pool Layer 3",
        "output_shape": "17 x 17 x 128",
        "spatial_size": 17,
        "channels": 128,
        "params": 0,
        "role": "2x spatial downsampling",
    },
    {
        "layer": "Flatten",
        "type": "Reshape",
        "output_shape": "36,992",
        "spatial_size": None,
        "channels": None,
        "params": 0,
        "role": "3D feature volume -> 1D vector",
    },
    {
        "layer": "Dense (128 units, ReLU)",
        "type": "Fully Connected",
        "output_shape": "128",
        "spatial_size": None,
        "channels": None,
        "params": 4_735_104,
        "role": "High-level feature combination",
    },
    {
        "layer": "Dropout (0.5)",
        "type": "Regularization",
        "output_shape": "128",
        "spatial_size": None,
        "channels": None,
        "params": 0,
        "role": "Prevents overfitting during training",
    },
    {
        "layer": "Dense (1 unit, Sigmoid)",
        "type": "Output",
        "output_shape": "1",
        "spatial_size": None,
        "channels": None,
        "params": 129,
        "role": "Outputs P(Dog) in [0, 1]",
    },
]

TOTAL_PARAMETERS = sum(item["params"] for item in ARCHITECTURE_SPEC)
CONV_PARAMETERS = sum(
    item["params"] for item in ARCHITECTURE_SPEC if item["type"].startswith("Conv Layer")
)
HEAD_PARAMETERS = TOTAL_PARAMETERS - CONV_PARAMETERS


def get_architecture_dataframe() -> pd.DataFrame:
    """Return a clean DataFrame describing every layer of the 3-Conv CNN."""
    rows = [
        (item["layer"], item["type"], item["output_shape"], item["role"], item["params"])
        for item in ARCHITECTURE_SPEC
    ]
    return pd.DataFrame(
        rows,
        columns=["Layer", "Stage", "Output Shape", "Role", "Parameters"],
    )
