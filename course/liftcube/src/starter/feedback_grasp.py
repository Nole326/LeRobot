"""Front RGB and measured joint positions for low-contrast targets and loaded closure."""

import numpy as np
from scipy import ndimage
from starter.pad_guided import PadGuided, fit_solid
from starter.scripted_liftcube import GraspStall, pixel_to_base


def dark_outline(image, c, old):
    """Combine local HSV value contrast with the RGB wood-colour test."""
    rgb = image[:, :, :3].astype(np.float32)
    r, g, b = rgb.transpose(2, 0, 1)
    value = rgb.max(2)
    sat = (value - rgb.min(2)) / np.maximum(value, 1)
    wood = (r > g + 5) & (g > b + 7) & (r > 110) & (r - b < 95)
    wood[: len(r) // 2] = False
    background = ndimage.grey_closing(value, size=(29, 29))
    mask = (background - value > 42) & (value < 166) & (sat < 0.90)
    labels, _ = ndimage.label(ndimage.binary_closing(mask))
    best = None
    for k, region in enumerate(ndimage.find_objects(labels), 1):
        if region is None:
            continue
        y, x = region
        if not (4 <= y.stop - y.start <= 35 and 4 <= x.stop - x.start <= 35):
            continue
        local = labels[region] == k
        if local.sum() < 20 or local.mean() < 0.42:
            continue
        yy, xx = np.nonzero(local)
        uv = [x.start + xx.mean(), y.start + yy.mean()]
        xy = pixel_to_base(uv, c)[:2]
        lo, hi = c["workspace"]
        if np.any(xy < lo[:2]) or np.any(xy > hi[:2]) or np.linalg.norm(xy) < 0.105:
            continue
        area = labels == k
        ring = ndimage.binary_dilation(area, iterations=3) & ~area
        surround = wood[ring].mean()
        contrast = np.median(value[ring]) - np.median(value[area])
        if surround < 0.58 or contrast < 42:
            continue
        score = surround * contrast * np.sqrt(local.sum())
        if best is None or score > best[0]:
            best = (score, area)
    if best is None:
        return old
    found = ndimage.binary_fill_holes(best[1])
    # Keep a well-supported silhouette, especially for patterned objects.
    overlap = np.sum(old & found)
    if (
        old.any()
        and overlap / min(old.sum(), found.sum()) > 0.72
        and old.sum() >= 0.86 * found.sum()
    ):
        return old
    if old.any() and overlap == 0:
        oldring = ndimage.binary_dilation(old, iterations=3) & ~old
        old_color = np.median(rgb[old], axis=0)
        ring_color = np.median(rgb[oldring], axis=0)
        if (
            np.linalg.norm(
                (old_color - old_color.mean()) - (ring_color - ring_color.mean())
            )
            > 38
        ):
            return old
        if np.median(value[oldring]) - np.median(value[old]) > 42:
            return old
    return found


class FeedbackGrasp(PadGuided):
    def reset(self):
        super().reset()
        self.near_ticks = 0
        self.load_ticks = 0
        self.jaw_last = None
        self.selected_color = None
        self.center = None
        self.fit_widths = None
        self.fit_yaw = None
        self.correction = np.zeros(2)
        self.last_failed_center = None
        self.measured = None

    def _plan_from_image(self, image, pixel, q):
        _, center, self.fit_yaw, _, self.fit_widths = fit_solid(
            image[:, :, 0] > 0, self.c, dimensions=True
        )
        self.center = center.copy()
        point = super()._plan_from_image(image, pixel, q)
        if (
            self.last_failed_center is None
            or np.linalg.norm(center[:2] - self.last_failed_center) > 0.015
        ):
            self.correction[:] = 0
            return point
        if np.linalg.norm(self.correction) > 0.001:
            shifted = point.copy()
            shifted[:2] += self.correction
            try:
                hover = self._solve(
                    np.r_[shifted[:2], self.approach_z],
                    self.hover_motor,
                    self.c["open_motor"],
                    self.c["grasp_rotation"],
                )
                self._solve(
                    np.r_[shifted[:2], self.c["grasp_z"]],
                    hover,
                    self.c["open_motor"],
                    self.c["grasp_rotation"],
                )
            except (GraspStall, ValueError):
                return point
            self.hover_motor = hover
            return shifted
        return point

    def _pad_alignment(self, q):
        pose = self._pose(q)
        rot = pose[:3, :3]
        local = rot.T @ (self.center - pose[:3, 3]) + self.kin.tcp
        gap = 0.0035 + 0.00137 * q[5]
        fixed = -0.0079
        # Fit and jaw geometry share the gripper frame. Positive depth places
        # the centre behind the tips, nearer the working face of each pad.
        clearance = min(local[0] - fixed, fixed + gap - local[0])
        shift = (local[0] - fixed - gap * 0.5) * rot[:2, 0] + local[1] * rot[:2, 1]
        return clearance, local[2] + 0.106, shift

    def _retry(self, reason, loaded=False):
        if (
            self.phase in ("descend", "close")
            and self.center is not None
            and self.measured is not None
        ):
            _, _, shift = self._pad_alignment(self.measured)
            self.correction += shift * np.minimum(
                1.0, 0.005 / max(1e-8, np.linalg.norm(shift))
            )
            self.correction *= min(
                1.0, 0.009 / max(1e-8, np.linalg.norm(self.correction))
            )
            self.last_failed_center = self.center[:2].copy()
        return super()._retry(reason, loaded)

    def _transition(self, phase):
        super()._transition(phase)
        self.near_ticks = self.load_ticks = 0
        self.jaw_last = None
        if phase == "localize":
            self.appearance = None

    def act(self, observation, deterministic=False):
        before = self.phase
        self.measured = np.asarray(observation.proprio[:6])
        self.selected_color = None
        result = super().act(observation, deterministic)
        if (
            before in ("open", "localize")
            and self.phase == "hover"
            and self.selected_color is not None
        ):
            self.appearance = self.selected_color
        return result

    def _step(self, image, q):
        if self.phase in ("open", "localize"):
            mask = dark_outline(self.front_rgb, self.c, image[:, :, 0] > 0)
            image = np.zeros_like(image)
            image[mask, 0] = 255
            if mask.any():
                self.selected_color = np.median(self.front_rgb[mask], axis=0)
        before = self.phase
        goal = super()._step(image, q)
        if before == "descend" and self.phase == "close" and self.center is not None:
            clearance, depth, _ = self._pad_alignment(q)
            if clearance <= 0 or depth <= 0:
                self.phase = "descend"
                raise GraspStall(
                    "Fitted object is outside the open pad faces at descent endpoint"
                )
        return goal

    def _lost_after_lift(self, image, q):
        if self.appearance is not None and np.max(self.appearance) < 166:
            mask = dark_outline(self.front_rgb, self.c, image[:, :, 0] > 0)
            if (
                mask.any()
                and np.linalg.norm(
                    np.median(self.front_rgb[mask], axis=0) - self.appearance
                )
                < 70
            ):
                image = np.zeros_like(image)
                image[mask, 0] = 255
        return super()._lost_after_lift(image, q)

    def _at_pick(self, q, blocked_descent=False):
        pose = self._pose(q)
        delta = self.target - pose[:3, 3]
        axis = np.sum(pose[:3, 0] * self.c["grasp_rotation"][:, 0])
        # Allow gravity sag and slight floor contact within the fitted object footprint.
        upper = 0.012 if blocked_descent else 0.003
        if (
            np.linalg.norm(delta[:2]) > 0.008
            or not -upper <= delta[2] <= 0.005
            or axis < 0.975
        ):
            return False
        if self.center is None:
            return False
        clearance, depth, _ = self._pad_alignment(q)
        if self.phase == "descend" and (clearance < 0.005 or depth < 0.005):
            return False
        if blocked_descent and self.fit_widths is not None:
            cs, sn = np.cos(self.fit_yaw), np.sin(self.fit_yaw)
            axes = np.array([[cs, sn], [-sn, cs]])
            half_width = np.abs(axes @ pose[:2, 0]) @ self.fit_widths
            if clearance < half_width - 0.002:
                return False
        if self.pixel is None:
            return False
        if self.tracked is not None:
            y, x = np.nonzero(self.tracked)
            if np.linalg.norm(np.array([x.mean(), y.mean()]) - self.pixel) > 10:
                return False
        return True

    def _watch_grasp(self, image, q):
        if self.phase == "descend":
            self.near_ticks = self.near_ticks + 1 if self._at_pick(q) else 0
            if self.near_ticks >= 4 and self._jaw_ready(q):
                self.last[:5] = q[:5]
                self.bias.fill(0.0)
                self._transition("close")
                return
        if self.phase == "close" and not self.jaw_blocked:
            jaw = float(q[5])
            gap = jaw - self.sent[5]
            resisting = (
                self.jaw_last is not None
                and abs(jaw - self.jaw_last) < 0.22
                and gap >= 1.2
                and self.c["close_motor"] + 3 < jaw < self.c["open_motor"] - 4
            )
            self.load_ticks = self.load_ticks + 1 if resisting else 0
            self.jaw_last = jaw
            if self.load_ticks >= 3 and self._at_pick(q):
                self.jaw_blocked = True
                self.grasp_motor = max(self.c["close_motor"], jaw - 2.5)
                self._begin_lift()
                return
        try:
            return super()._watch_grasp(image, q)
        except GraspStall as exc:
            if (
                self.phase != "descend"
                or "stopped progressing" not in str(exc)
                or not self._at_pick(q, True)
            ):
                raise
            self.last[:5] = q[:5]
            self.bias.fill(0.0)
            self._transition("close")
