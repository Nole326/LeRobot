"""Front-camera measurements in robot-base coordinates; no simulator dependencies."""

import cv2
import numpy as np
from wrist_geometry import optical_rotation


class FrontCV:
    def __init__(self, camera, wrist):
        self.wrist = wrist
        self.frame_audit = {}
        self.camera = camera
        self.eye = np.array(camera["position_m"])
        self.rotation = optical_rotation(
            camera["quaternion_wxyz"], camera["convention"]
        ) @ np.diag([1, -1, -1])

    def intersect(self, pixels, z, size):
        c = self.camera
        uv = np.asarray(pixels) * np.array([c["width"], c["height"]]) / size
        rays = (
            np.stack(
                [
                    (uv[..., 0] - c["cx"]) / c["fx"],
                    -(uv[..., 1] - c["cy"]) / c["fy"],
                    -np.ones(uv.shape[:-1]),
                ],
                axis=-1,
            )
            @ self.rotation.T
        )
        return self.eye + rays * ((z - self.eye[2]) / rays[..., 2])[..., None]

    def locate(self, rgb):
        self.last_box = None
        # Estimate illumination chromaticity from bright, unclipped neutral
        # surfaces. The target and robot are deliberately excluded by chroma.
        samples = rgb[::5, ::5].reshape(-1, 3).astype(np.float32)
        low, high = samples.min(axis=1), samples.max(axis=1)
        neutral = samples[(low > 65) & (high < 249) & (high - low < 0.20 * high)]
        if len(neutral) > 80:
            ratios = neutral / neutral.mean(axis=1, keepdims=True)
            gains = np.clip(np.median(ratios, axis=0), 0.85, 1.15)
            rgb = np.clip(rgb / gains, 0, 255).astype(np.uint8)
        h, w = rgb.shape[:2]
        r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
        hue, sat, val = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).transpose(2, 0, 1)
        yellow = (
            (hue >= 7)
            & (hue <= 45)
            & (sat > 51)
            & (val > 40)
            & (np.minimum(r, g) - b > 15)
        )
        red = (r - g > 5) & (r - b > 5) & (abs(g - b) < np.maximum(16, 0.10 * r))

        def contours(mask):
            return cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]

        candidates = []
        for contour in contours(yellow):
            x, y, bw, bh = cv2.boundingRect(contour)
            if not (0.019 * w < bw < 0.11 * w and 0.025 * h < bh < 0.13 * h):
                continue
            # Fit upright square prism silhouette to all observed boundary points.
            from scipy.optimize import least_squares

            pts = contour[:, 0, :].astype(float)
            xy = self.intersect(pts.mean(axis=0), 0.011, [w, h])[:2]
            if abs(xy[0]) > 0.32 or not -0.35 < xy[1] < 0.015:
                continue
            from scipy.spatial.distance import cdist

            square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.01585

            def error(params):
                a = params[2]
                rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
                corners = square @ rot + params[:2]
                xyz = np.vstack(
                    [np.column_stack([corners, np.full(4, z)]) for z in (-0.01, 0.030)]
                )
                cam = (xyz - self.eye) @ self.rotation
                c = self.camera
                pix = np.column_stack(
                    [
                        c["cx"] - c["fx"] * cam[:, 0] / cam[:, 2],
                        c["cy"] + c["fy"] * cam[:, 1] / cam[:, 2],
                    ]
                ) * [w / c["width"], h / c["height"]]
                hull = cv2.convexHull(
                    pix.astype(np.float32), returnPoints=False
                ).ravel()
                p = pix[hull]
                v = np.roll(p, -1, axis=0) - p
                d = pts[:, None, :] - p
                t = np.clip((d * v).sum(axis=2) / (v * v).sum(axis=1), 0, 1)
                return np.r_[
                    np.linalg.norm(d - t[:, :, None] * v, axis=2).min(axis=1),
                    cdist(pix, pts).min(axis=1)[hull].mean(),
                ]

            fits = [
                least_squares(
                    error, [*xy, a], diff_step=0.001, max_nfev=24, loss="soft_l1"
                )
                for a in (0.22, 0.98)
            ]
            best = min(fits, key=lambda f: np.mean(abs(f.fun)))
            from face_edges import side_direction

            best.x[2] = side_direction(rgb, contour, self, best.x[2])
            candidates.append((np.mean(abs(best.fun)), best.x, (x, y, bw, bh)))
        zones = []
        for ct in contours(
            cv2.morphologyEx(
                red.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
            )
        ):
            pts = self.intersect(ct[:, 0, :], -0.009, [w, h])[:, :2]
            span = np.ptp(pts, axis=0)
            if np.all((span > 0.065) & (span < 0.142)):
                zones.append(
                    (np.linalg.norm(span - 0.1), (pts.max(0) + pts.min(0)) / 2, pts)
                )
        cube = min(candidates, key=lambda item: item[0])[1] if candidates else None
        if candidates:
            self.last_box = min(candidates, key=lambda item: item[0])[2]
        zone = min(zones, key=lambda item: item[0])[1] if zones else None
        from red_square import frame_candidates
        from visual_landmarks import SLOTS, anchor, base_landmark

        legacy = zone.tolist() if zone is not None else None
        best = frame_candidates(rgb, red, self)
        self.frame_audit = dict(
            legacy_extent_center=legacy, extent_centers=[v[1].tolist() for v in zones]
        )
        if best is None:
            return cube, None
        score, center, corners, sides = best
        self.frame_audit.update(
            side_support=sides, raw_center=center.tolist(), corners=corners.tolist()
        )
        # Keep measured corner precision when the previous connected contour
        # belongs to this validated frame; discard distant look-alike blobs.
        same = [v for v in zones if np.linalg.norm(v[1] - center) < 0.014]
        outline = (
            min(same, key=lambda v: np.linalg.norm(v[1] - center))[2]
            if same
            else corners
        )
        base = base_landmark(yellow, self, [w, h])
        cube, registered = anchor(
            cube, center, outline, base, np.array([0.015, 0.041]), True
        )
        if registered is center and base is not None:
            delta = np.array([0.015, 0.041]) - base
            distances = np.linalg.norm(SLOTS - (center + delta), axis=1)
            if (
                distances.min() < 0.045
                and np.partition(distances, 1)[1] - distances.min() > 0.005
            ):
                registered = SLOTS[distances.argmin()]
                if cube is not None:
                    cube[:2] += registered - center
        if registered is center:
            return cube, None
        return cube, registered

    def table_target_visible(self, rgb, pad, initial_pad):
        """Look for a separate brick-sized yellow component left on the table."""
        if self.last_box is None or pad[2] - initial_pad[2] < 0.026:
            return False
        x, y, w, h = self.last_box
        center = np.array([x + w / 2, y + h / 2])
        c = self.camera

        def uv(p):
            v = (p - self.eye) @ self.rotation
            return np.array(
                [c["cx"] - c["fx"] * v[0] / v[2], c["cy"] + c["fy"] * v[1] / v[2]]
            ) * [rgb.shape[1] / c["width"], rgb.shape[0] / c["height"]]

        held = center + uv(pad) - uv(initial_pad)
        if np.linalg.norm(held - center) < 0.65 * h:
            return False
        radius = int(2.1 * max(w, h))
        x0, y0 = max(0, int(center[0]) - radius), max(0, int(center[1]) - radius)
        roi = rgb[y0 : int(center[1]) + radius, x0 : int(center[0]) + radius]
        hue, sat, val = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV).transpose(2, 0, 1)
        binary = ((hue >= 7) & (hue <= 45) & (sat > 51) & (val > 40)).astype(np.uint8)
        for contour in cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]:
            u, v, bw, bh = cv2.boundingRect(contour)
            xy = np.array([x0 + u + bw / 2, y0 + v + bh / 2])
            if (
                0.7 * w < bw < 1.35 * w
                and 0.7 * h < bh < 1.35 * h
                and cv2.contourArea(contour) > 0.42 * bw * bh
                and np.linalg.norm(xy - center) < 0.72 * max(w, h)
                and np.linalg.norm(xy - held) > 0.9 * h
            ):
                return True
        return False
