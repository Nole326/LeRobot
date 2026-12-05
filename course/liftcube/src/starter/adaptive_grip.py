"""Proprioceptive lift preload, updated once per physics step (60 Hz)."""

from math import radians


class AdaptiveLiftGrip:
    def __init__(self):
        self.reset()

    def reset(self):
        self.closing_error = None
        self.last_angle = None
        self.motion = 0.0

    def target(self, phase, angle, requested, lower, upper):
        """All angles are radians. The caller owns one instance per controller."""
        if phase == "close":
            error = max(0.0, angle - requested)
            if self.closing_error is None:
                self.closing_error = error
            else:
                self.closing_error += 0.25 * (error - self.closing_error)
            self.last_angle = None
            self.motion = 0.0
            return requested
        if phase != "lift":
            self.reset()
            return requested

        if self.closing_error is None:
            self.closing_error = max(0.0, angle - requested)
        if self.last_angle is not None:
            self.motion += 0.25 * (abs(angle - self.last_angle) - self.motion)
        self.last_angle = angle

        # A stable grasp retains part of the closing demand observed at contact.
        # Movement in either direction temporarily increases the tracking margin.
        steady = min(radians(1.5), max(radians(0.65), 0.65 * self.closing_error))
        margin = min(radians(2.0), steady + 4.0 * self.motion)
        return max(lower, min(upper, angle - margin))
