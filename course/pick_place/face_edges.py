"""Measure square-brick side directions from line segments inside its RGB silhouette."""

import cv2
import numpy as np


def side_direction(rgb, contour, detector, initial):
    h, w = rgb.shape[:2]
    x, y, bw, bh = cv2.boundingRect(contour)
    x0, y0 = max(0, x - 3), max(0, y - 3)
    roi = rgb[y0 : min(h, y + bh + 3), x0 : min(w, x + bw + 3)]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    mask = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(mask, [contour - np.array([x0, y0], dtype=np.int32)], -1, 255, -1)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return initial
    center = np.array([x + bw / 2, y + bh / 2])
    world = detector.intersect(center, 0.01, [w, h])
    top = (world + [0, 0, 0.03] - detector.eye) @ detector.rotation
    c = detector.camera
    top_uv = np.array(
        [c["cx"] - c["fx"] * top[0] / top[2], c["cy"] + c["fy"] * top[1] / top[2]]
    ) * [w / c["width"], h / c["height"]]
    gravity = top_uv - center
    angles = []
    weights = []
    for line in lines[:, 0, :]:
        a, b = line.reshape(2, 2)
        mid = np.rint((a + b) / 2).astype(int)
        if mask[mid[1], mid[0]] == 0:
            continue
        v = b - a
        length = np.linalg.norm(v)
        if length < max(5, 0.24 * bw) or abs(
            v @ gravity
        ) > 0.96 * length * np.linalg.norm(gravity):
            continue
        endpoints = detector.intersect(np.array([a, b]) + [x0, y0], 0.01, [w, h])
        dx, dy = (endpoints[1] - endpoints[0])[:2]
        angles.append(np.arctan2(dy, dx))
        weights.append(length**1.5)
    if len(angles) < 2:
        return initial
    mean = np.average(np.exp(4j * np.asarray(angles)), weights=weights)
    if abs(mean) < 0.72:
        return initial
    delta = np.angle(mean * np.exp(-4j * initial)) / 4
    return initial + 0.8 * delta
