"""Local RGB cues in the nominal course wrist-camera view."""

import cv2
import numpy as np


def pad_surface(rgb, reference=None):
    h, w = rgb.shape[:2]
    patch = rgb[int(0.53 * h) : int(0.80 * h) : 2, int(0.53 * w) : int(0.78 * w) : 2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    yellow = (
        (hsv[:, :, 0] >= 5)
        & (hsv[:, :, 0] <= 47)
        & (hsv[:, :, 1] > 42)
        & (hsv[:, :, 2] > 45)
    )
    pixels = patch.astype(np.float32)
    chroma = pixels / np.maximum(1, pixels.sum(axis=2, keepdims=True))
    if reference is None:
        if yellow.mean() < 0.45:
            return None
        return np.median(chroma[yellow], axis=0)
    return float(np.mean(yellow & (np.linalg.norm(chroma - reference, axis=2) < 0.10)))


def red_edges(rgb):
    # At the final planned FK pose, visible red lines confirm the zone nearby.
    # A partial outline by itself cannot determine whether the brick is inside.
    image = rgb[::4, ::4].astype(np.int16)
    r, g, b = image.transpose(2, 0, 1)
    red = ((r - g > 28) & (r - b > 28) & (np.abs(g - b) < 45)).astype(np.uint8)
    lines = cv2.HoughLinesP(red, 1, np.pi / 90, 15, minLineLength=18, maxLineGap=4)
    if lines is None:
        return False
    segments = lines[:, 0, :]
    directions = np.arctan2(
        segments[:, 3] - segments[:, 1], segments[:, 2] - segments[:, 0]
    )
    return bool(np.max(np.abs(np.sin(directions[:, None] - directions))) > 0.5)
