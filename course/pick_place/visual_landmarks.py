"""Identify the visible robot base and use it to disambiguate the three red-frame slots."""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

SLOTS = np.array([[-0.0581, -0.1597], [0.0, -0.17], [0.0581, -0.1597]])
SQUARE = np.array([[-0.05, -0.05], [0.05, -0.05], [0.05, 0.05], [-0.05, 0.05]])


def base_landmark(yellow, detector, size):
    contours = cv2.findContours(
        yellow.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0]
    if not contours:
        return None
    points = max(contours, key=cv2.contourArea)[:, 0, :]
    if np.ptp(points[:, 1]) < size[1] * 0.15:
        return None
    # At the observation pose the base is the low end of the robot silhouette.
    bottom = points[points[:, 1] >= points[:, 1].max() - 0.012 * size[1]]
    return detector.intersect(np.median(bottom, axis=0), -0.008, size)[:2]


def square_fit(points):
    hull = cv2.convexHull(points.astype(np.float32))
    for fraction in (0.015, 0.022, 0.03, 0.04, 0.06):
        poly = cv2.approxPolyDP(hull, fraction * cv2.arcLength(hull, True), True)[
            :, 0, :
        ]
        if len(poly) == 4:
            break
    else:
        return None
    center = poly.mean(axis=0)
    rows, cols = linear_sum_assignment(
        np.linalg.norm(poly[:, None, :] - center - SQUARE, axis=2)
    )
    observed = poly[rows] - center
    transform = np.linalg.lstsq(observed, SQUARE[cols], rcond=None)[0]
    # Bound the metric correction to small perspective and camera tilt errors.
    u, s, vt = np.linalg.svd(transform)
    if np.any(s < 0.7) or np.any(s > 1.35) or np.linalg.det(transform) < 0:
        return None
    return center, u @ np.diag(np.clip(s, 0.86, 1.16)) @ vt


def anchor(cube, zone, outline, base, reference_base, correct_axis=False):
    if zone is None or base is None:
        return cube, zone
    square = square_fit(outline)
    center, A = square if square is not None else (zone, np.eye(2))
    guess = reference_base + (center - base) @ A
    d = np.linalg.norm(SLOTS - guess, axis=1)
    i = np.argmin(d)
    if d[i] > 0.043 or np.partition(d, 1)[1] - d[i] < 0.004:
        return cube, zone
    if cube is not None:
        cube[:2] = SLOTS[i] + (cube[:2] - center) @ A
        if correct_axis:
            direction = np.array([np.cos(cube[2]), np.sin(cube[2])]) @ A
            cube[2] = np.arctan2(direction[1], direction[0])
    return cube, SLOTS[i]
