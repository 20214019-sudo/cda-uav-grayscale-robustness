import cv2
import numpy as np
from PIL import Image


def grayscale_transform(img):
    """Convert an RGB/BGR image to a 3-channel grayscale image."""
    if isinstance(img, np.ndarray):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if isinstance(img, Image.Image):
        return img.convert("L").convert("RGB")
    return img


def deuteranopia_transform(img):
    """Apply a deuteranopia-inspired channel distortion."""
    if isinstance(img, np.ndarray):
        img_float = img.astype(np.float32) / 255.0
        transform_matrix = np.array(
            [
                [0.625, 0.375, 0.0],
                [0.7, 0.3, 0.0],
                [0.0, 0.3, 0.7],
            ],
            dtype=np.float32,
        )
        transformed = np.dot(img_float.reshape(-1, 3), transform_matrix.T)
        transformed = np.clip(transformed, 0, 1)
        return (transformed.reshape(img.shape) * 255).astype(np.uint8)
    if isinstance(img, Image.Image):
        img_array = np.array(img)
        transformed = deuteranopia_transform(img_array)
        return Image.fromarray(transformed)
    return img


def cda_augmentation(img, p_gray=0.10, p_deut=0.20, rng=None):
    """
    Apply Color Domain Augmentation (CDA).

    Default probabilities follow the paper setting:
    - p_gray = 0.10
    - p_deut = 0.20
    - original RGB probability = 0.70
    """
    random_value = np.random.random() if rng is None else rng.random()

    if random_value < p_gray:
        return grayscale_transform(img)
    if random_value < p_gray + p_deut:
        return deuteranopia_transform(img)
    return img
