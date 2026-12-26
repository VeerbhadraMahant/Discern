"""Classical restorers on OpenCV BGR uint8 images. No weights, CPU only."""

import cv2
import numpy as np


def low_light_enhancement(img: np.ndarray) -> np.ndarray:
    """CLAHE on lightness, then a gamma lift."""
    lightness, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    lightness = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lightness)
    out = cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2BGR)

    inv_gamma = 1.0 / 1.6
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
    lifted: np.ndarray = cv2.LUT(out, table)
    return lifted


def dehaze(img: np.ndarray) -> np.ndarray:
    """Simplified dark-channel-prior dehazing."""
    dark = _dark_channel(img)
    atmosphere = _atmospheric_light(img, dark)
    transmission = _transmission(img, atmosphere)
    return _recover(img, atmosphere, transmission)


def denoise(img: np.ndarray) -> np.ndarray:
    """Non-local means."""
    out: np.ndarray = cv2.fastNlMeansDenoisingColored(img, None, 7, 7, 7, 21)
    return out


def _dark_channel(img: np.ndarray, patch: int = 15) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    out: np.ndarray = cv2.erode(np.min(img, axis=2), kernel)
    return out


def _atmospheric_light(img: np.ndarray, dark: np.ndarray) -> np.ndarray:
    flat_dark = dark.flatten()
    n_pixels = max(int(flat_dark.size * 0.001), 1)
    idx = np.argsort(flat_dark)[-n_pixels:]
    out: np.ndarray = np.max(img.reshape(-1, 3)[idx], axis=0).astype(np.float64)
    return out


def _transmission(img: np.ndarray, atmosphere: np.ndarray, omega: float = 0.85) -> np.ndarray:
    normalized = img.astype(np.float64) / np.clip(atmosphere, 1, 255)
    out: np.ndarray = 1 - omega * _dark_channel((normalized * 255).astype(np.uint8)) / 255.0
    return out


def _recover(
    img: np.ndarray, atmosphere: np.ndarray, transmission: np.ndarray, t_min: float = 0.1
) -> np.ndarray:
    t = np.clip(transmission, t_min, 1.0)[:, :, np.newaxis]
    result = (img.astype(np.float64) - atmosphere) / t + atmosphere
    out: np.ndarray = np.clip(result, 0, 255).astype(np.uint8)
    return out
