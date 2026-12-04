"""Fit the surveyed 10 cm frame in the rectified tabletop, allowing partial occlusion."""

import cv2
import numpy as np


def frame_candidates(rgb, mask, detector):
    h, w = mask.shape
    # 2 mm/pixel on the nominal table plane. The search margin covers mount DR.
    xs = -0.22 + 0.002 * np.arange(221)
    ys = -0.34 + 0.002 * np.arange(171)
    X, Y = np.meshgrid(xs, ys)
    world = np.stack((X, Y, np.full_like(X, -0.009)), axis=-1)
    rays = (world - detector.eye) @ detector.rotation
    c = detector.camera
    uv = np.stack(
        (
            (c["cx"] - c["fx"] * rays[:, :, 0] / rays[:, :, 2]) * w / c["width"],
            (c["cy"] + c["fy"] * rays[:, :, 1] / rays[:, :, 2]) * h / c["height"],
        ),
        axis=-1,
    ).astype(np.float32)
    # A thin red line must be redder than the local surface; this excludes filled objects.
    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    excess = r - np.maximum(g, b)
    contrast = excess - cv2.GaussianBlur(excess, (0, 0), 4)
    line = (mask & (contrast > 2)).astype(np.uint8)
    top = cv2.remap(line, uv, None, cv2.INTER_NEAREST)
    dist = cv2.distanceTransform(1 - top, cv2.DIST_L2, 3)
    hits = (dist <= 2).astype(np.float32)
    best = None
    for width in (44, 50, 56):
        for height in (44, 50, 56):
            for angle in (-0.12, 0, 0.12):
                R = np.array(
                    [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
                )
                corners = (
                    np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
                    * [width / 2, height / 2]
                ) @ R.T
                sides = []
                for a, b in zip(corners, np.roll(corners, -1, axis=0)):
                    kernel = np.zeros((67, 67), np.float32)
                    p, q = np.rint(
                        [33 + 0.94 * a + 0.06 * b, 33 + 0.06 * a + 0.94 * b]
                    ).astype(int)
                    cv2.line(kernel, tuple(p), tuple(q), 1, 1)
                    sides.append(
                        cv2.filter2D(
                            hits,
                            -1,
                            kernel / kernel.sum(),
                            borderType=cv2.BORDER_CONSTANT,
                        )
                    )
                evidence = np.stack(sides)
                mean = evidence.mean(axis=0)
                weakest = evidence.min(axis=0)
                interior = cv2.blur(top.astype(np.float32), (width - 12, height - 12))
                score = (
                    mean
                    + 0.35 * weakest
                    - 0.6 * interior
                    - 0.01 * (abs(width - 50) + abs(height - 50)) / 6
                )
                score[
                    (abs(X) > 0.15)
                    | (abs(Y + 0.165) > 0.087)
                    | (weakest < 0.26)
                    | (mean < 0.66)
                ] = -10
                iy, ix = np.unravel_index(score.argmax(), score.shape)
                value = float(score[iy, ix])
                if value > 0 and (best is None or value > best[0]):
                    center = np.array([xs[ix], ys[iy]])
                    best = (
                        value,
                        center,
                        center + corners * 0.002,
                        evidence[:, iy, ix].tolist(),
                    )
    return best
