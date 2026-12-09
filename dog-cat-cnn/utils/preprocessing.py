"""Image preprocessing and validation shared by dataset preparation and inference."""
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from utils.config import IMG_HEIGHT, IMG_WIDTH


def to_rgb(image: Image.Image) -> Image.Image:
    """Convert any PIL image to RGB (transparency is composited on white)."""
    if image.mode == "RGB":
        return image
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def prepare_pil_image(image: Image.Image) -> Image.Image:
    """Fix EXIF orientation, convert to RGB, and resize to model input dimensions."""
    try:
        image = ImageOps.exif_transpose(image)
    except Exception:
        # Proceed safely if the file contains malformed EXIF metadata.
        pass

    image = to_rgb(image)
    target_size = (IMG_WIDTH, IMG_HEIGHT)
    if image.size != target_size:
        image = image.resize(target_size, Image.Resampling.BILINEAR)
    return image


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Return a contiguous float32 batch of shape (1, H, W, 3) with raw 0-255 values.

    Pixel normalization (1/255) is performed inside the model's Rescaling layer.
    """
    prepared = prepare_pil_image(image)
    array = np.asarray(prepared, dtype=np.float32)
    return np.ascontiguousarray(np.expand_dims(array, axis=0))


def load_and_validate_image(uploaded_file: Any) -> Tuple[Image.Image, Dict[str, Any]]:
    """Open, fully decode, and validate an uploaded image file.

    Returns (decoded_rgb_ready_image, metadata_dict) or raises ValueError with a
    user-friendly message if the file is empty, corrupted, or unreadable.
    """
    if uploaded_file is None:
        raise ValueError("No file was provided.")

    file_size = getattr(uploaded_file, "size", None)
    if file_size is not None and file_size == 0:
        raise ValueError("The uploaded file is empty (0 bytes).")

    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    try:
        with Image.open(uploaded_file) as img:
            img.load()  # forces full decode to catch truncated/corrupt files
            if img.width <= 0 or img.height <= 0:
                raise ValueError("Image has invalid dimensions.")
            metadata = {
                "name": getattr(uploaded_file, "name", "uploaded_image"),
                "width": int(img.width),
                "height": int(img.height),
                "format": (img.format or "Unknown").upper(),
                "mode": img.mode,
                "size_kb": round((file_size or 0) / 1024.0, 2),
            }
            decoded = img.copy()
    except Image.DecompressionBombError as exc:
        raise ValueError("Image resolution exceeds safe processing limits.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(
            "Unable to decode this file as a valid JPG or PNG image. "
            "Please verify the file is not corrupted."
        ) from exc

    return decoded, metadata
