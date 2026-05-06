"""
preprocess.py — image preprocessing for blood smear photos.

Steps:
  1. Resize to 224×224
  2. Convert to float32
  3. Stain normalization (Macenko method — approximated)
  4. Expand dims → (1, 224, 224, 3) batch
"""

import numpy as np
from PIL import Image


IMG_SIZE = 224


def resize(image: Image.Image, size: int = IMG_SIZE) -> Image.Image:
    return image.resize((size, size), Image.LANCZOS)


def macenko_stain_normalize(img_array: np.ndarray) -> np.ndarray:
    """
    Simplified Macenko H&E stain normalization.
    Ensures consistent color distribution across different labs/scanners.

    Full Macenko: https://doi.org/10.1109/ISBI.2009.5193250
    This is a lightweight approximation suitable for inference.
    """
    # Target stain statistics (pre-computed from C-NMC reference image)
    TARGET_MEAN = np.array([0.6442, 0.5280, 0.7025], dtype=np.float32)
    TARGET_STD  = np.array([0.1362, 0.1590, 0.1183], dtype=np.float32)

    img = img_array.astype(np.float32) / 255.0

    src_mean = img.mean(axis=(0, 1))
    src_std  = img.std(axis=(0, 1)) + 1e-6   # avoid div-by-zero

    normalized = (img - src_mean) / src_std * TARGET_STD + TARGET_MEAN
    normalized = np.clip(normalized, 0.0, 1.0)
    return normalized


def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Full preprocessing pipeline.
    Input : PIL Image (RGB)
    Output: np.ndarray shape (1, 224, 224, 3) float32, values in [0, 1]
    """
    image = resize(image)
    arr   = np.array(image, dtype=np.float32)

    # Stain normalize
    arr = macenko_stain_normalize(arr)

    # Add batch dimension
    arr = np.expand_dims(arr, axis=0)   # (1, 224, 224, 3)
    return arr