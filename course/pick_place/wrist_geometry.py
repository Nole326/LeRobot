"""Local wrist measurements with the nominal course hand-eye calibration."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROT = Rotation.from_quat([-0.912179, -0.0451242, 0.0486914, -0.404379]).as_matrix()
FOCAL = 640 * 36.5 / 36.83


def correction(rgb, arm_pose, xy, stage):
    R, pad = arm_pose
    eye = pad + R @ (np.array([-0.001, 0.1, -0.04]) - np.array([0.0095, 0, -0.094]))
    optical = R @ ROT
    height = 0.030 if stage == "approach" else -0.009

    def project(world):
        ray = (world - eye) @ optical
        return 320 + FOCAL * ray[:, :2] / ray[:, 2, None]

    def intersect(uv):
        ray = np.r_[(uv - 320) / FOCAL, 1] @ optical.T
        if abs(ray[2]) < 0.25:
            return None
        depth = (height - eye[2]) / ray[2]
        return (eye + depth * ray)[:2] if depth > 0.01 else None

    size = 0.0317 if stage == "approach" else 0.10
    center = np.r_[xy, height]
    corners = center + size * 0.5 * np.array(
        [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]
    )
    if np.min(((corners - eye) @ optical)[:, 2]) < 0.012:
        return None
    predicted = project(corners)
    if predicted.min() < 3 or predicted.max() > 636:
        return None
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    mask = (
        (hsv[:, :, 0] >= 7)
        & (hsv[:, :, 0] <= 45)
        & (hsv[:, :, 1] > 50)
        & (np.minimum(r, g) - b > 18)
        if stage == "approach"
        else (r - g > 12) & (r - b > 12) & (abs(g - b) < 30)
    )
    contours = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    offsets = []
    for contour in contours:
        if cv2.contourArea(contour) < 80:
            continue
        poly = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)[
            :, 0
        ]
        if (
            len(poly) != 4
            or not cv2.isContourConvex(poly)
            or poly.min() < 2
            or poly.max() > 637
        ):
            continue
        points = [intersect(v) for v in poly]
        if any(v is None for v in points):
            continue
        points = np.array(points)
        lengths = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
        delta = points.mean(axis=0) - xy
        if np.all(abs(lengths / size - 1) < 0.17) and np.linalg.norm(delta) < 0.014:
            offsets.append(delta)
    if (
        not offsets
        or np.max(np.linalg.norm(np.array(offsets) - offsets[0], axis=1)) > 0.004
    ):
        return None
    delta = np.mean(offsets, axis=0)
    return delta * min(0.45, 0.004 / max(1e-9, np.linalg.norm(delta)))
