import numpy as np
import cv2
from PIL import Image

def grayscale_transform(img):
    """Convert image to grayscale"""
    if isinstance(img, np.ndarray):
        # Convert BGR to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Convert back to 3-channel
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif isinstance(img, Image.Image):
        return img.convert('L').convert('RGB')
    else:
        return img

def deuteranopia_transform(img):
    """Simulate deuteranopia (green-blindness) color vision deficiency"""
    if isinstance(img, np.ndarray):
        img_float = img.astype(np.float32) / 255.0
        # Deuteranopia transformation matrix
        # Based on color blindness simulation research
        transform_matrix = np.array([
            [0.625, 0.375, 0.0],
            [0.7, 0.3, 0.0],
            [0.0, 0.3, 0.7]
        ])
        transformed = np.dot(img_float.reshape(-1, 3), transform_matrix.T)
        transformed = np.clip(transformed, 0, 1)
        return (transformed.reshape(img.shape) * 255).astype(np.uint8)
    elif isinstance(img, Image.Image):
        img_array = np.array(img)
        transformed = deuteranopia_transform(img_array)
        return Image.fromarray(transformed)
    else:
        return img

def cda_augmentation(img):
    """Color Domain Augmentation with increased strength"""
    rand_val = np.random.random()

    if rand_val < 0.20:  # p_g = 0.20 (increased from 0.10) - grayscale
        return grayscale_transform(img)
    elif rand_val < 0.50:  # p_d = 0.30 (increased from 0.20) - deuteranopia
        return deuteranopia_transform(img)
    else:  # 1 - p_g - p_d = 0.50 (decreased from 0.70) - original
        return img